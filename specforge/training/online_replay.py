"""Reconstruct the consumed prompt set at an online optimizer checkpoint.

Rank inboxes preserve actual dispatch order, even when parallel captures finish
in a different order from the shuffled prompt plan. Only the unfinished prompt
epoch needs an explicit set of indices; all preceding epochs were consumed.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ReplayPrefix:
    step: int
    indices: set[int]

    def serialize(self) -> dict:
        return {"step": self.step, "indices": sorted(self.indices)}


def prompt_source_identity(cfg) -> dict:
    # Legacy schedules only recorded cardinality, seed and topology. New attempts
    # also bind positional task IDs to the input file and preprocessing settings.
    source = Path(cfg.data.prompts_path or cfg.data.train_data_path)
    identity = cfg.data.model_dump(
        include={
            "chat_template",
            "max_length",
            "minimum_loss_tokens",
            "is_preformatted",
            "train_only_last_turn",
            "max_prompts",
            "cache_key",
        }
    )
    identity["path"] = str(source.resolve())
    if source.is_file():
        stat = source.stat()
        identity.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return identity


def _check_inbox_window(
    stream, *, count, epoch, indices, run_id, strategy, db, single_epoch
):
    """Consume this rank's prefix in bounded SQLite membership queries."""
    for offset in range(0, count, 512):
        sample_ids = []
        for _ in range(min(512, count - offset)):
            line = stream.readline()
            if not line:
                raise ValueError(f"short rank inbox before checkpoint: {stream.name}")
            ref = json.loads(line)
            task = ref["source_task_id"]
            match = re.fullmatch(r"epoch(\d{4,})-prompt(\d{12,})", task or "")
            if single_epoch:
                index = ref.get("metadata", {}).get("prompt_index")
                if type(index) is not int:
                    raise ValueError(
                        "single-epoch inbox has no recoverable prompt_index"
                    )
            elif match and int(match[1]) == epoch:
                index = int(match[2])
            else:
                raise ValueError(f"unexpected replay epoch or prompt ID: {task}")
            if (
                not task
                or ref["run_id"] != run_id
                or ref["strategy"] != strategy
                or ref["sample_id"] != f"{run_id}:{task}"
            ):
                raise ValueError(
                    f"unexpected replay sample identity in {stream.name}: {task}"
                )
            if index in indices:
                raise ValueError(f"duplicate replay prompt in rank inboxes: {task}")
            indices.add(index)
            sample_ids.append(ref["sample_id"])
        placeholders = ",".join("?" for _ in sample_ids)
        confirmed = db.execute(
            f"SELECT count(*) FROM acked WHERE sample_id IN ({placeholders})",
            sample_ids,
        ).fetchone()[0]
        if confirmed != len(sample_ids):
            raise ValueError(
                f"unacknowledged sample in checkpoint prefix: {stream.name}"
            )


def read_replay_prefix(source_dir, checkpoint, *, schedule, run_id, strategy):
    """Read the source attempt without claiming it, touching features, or rolling it back."""
    import torch

    from specforge.training.checkpoint import STATE_FILE, CheckpointManager
    from specforge.training.schedule import shuffled_prompt_indices

    root = Path(source_dir)
    saved = json.loads((root / "refs.jsonl.schedule.json").read_text())
    if any(saved.get(k) != v for k, v in schedule.items() if k != "prompt_source"):
        raise ValueError(
            "source prompt schedule differs from the current dataset/seed/topology"
        )
    if "prompt_source" in saved and saved["prompt_source"] != schedule.get(
        "prompt_source"
    ):
        raise ValueError("source prompt dataset or preprocessing changed")

    directory = Path(CheckpointManager.resolve_resume_dir(checkpoint))
    state = torch.load(
        directory / STATE_FILE, mmap=True, map_location="cpu", weights_only=False
    )
    step = state["global_step"]
    world = schedule["dp_size"]
    quantum = schedule["global_batch_size"]
    per_epoch = schedule["prompts_per_epoch"]
    horizon = schedule["total_steps"]
    expected = {
        "run_id": run_id,
        "strategy": strategy,
        "world_size": world,
        "batch_size": schedule["batch_size"],
        "accumulation_steps": schedule["accumulation_steps"],
    }
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "checkpoint lineage or optimizer batch differs from the source attempt"
        )
    if (
        "online_attempt_id" in state
        and state["online_attempt_id"]
        != (root / "refs.jsonl.producer_claim").read_text().strip()
    ):
        raise ValueError("checkpoint was saved by a different online attempt")
    if (
        not 0 <= step < horizon
        or state["epoch_samples"] != step * quantum // world
        or state.get("epoch_batch") != step * schedule["accumulation_steps"]
    ):
        raise ValueError("checkpoint has no resumable online optimizer boundary")
    for rank in range(world):
        if not (directory / f"training_state_rank{rank}.pt").is_file():
            raise ValueError(
                f"missing optimizer/RNG shard for rank {rank} in {directory}"
            )

    # A subsequent replay can start from this attempt alone. Its local inboxes
    # begin immediately AFTER the prefix inherited from its parent.
    base = saved.get("replay_prefix", {"step": 0, "indices": []})
    pos = base["step"] * quantum
    limit = step * quantum
    indices = set(base["indices"])
    if (
        not 0 <= pos <= limit
        or len(indices) != len(base["indices"])
        or len(indices) != pos % per_epoch
    ):
        raise ValueError(
            "invalid inherited replay prefix or checkpoint predates this attempt"
        )

    inbox_dir = Path(saved.get("inbox_dir", root / "inboxes"))
    history_start = inbox_dir / "replay_start_step"
    if history_start.is_file() and int(history_start.read_text()) != base["step"]:
        raise ValueError(
            "source rank inboxes were reset by a retained-consumer restart"
        )
    database = Path(saved.get("consumer_database", root / "consumer.sqlite"))
    # A closed WAL database can be read without creating WAL/SHM sidecars.
    uri = database.resolve().as_uri() + "?mode=ro"
    if not Path(f"{database}-wal").exists():
        uri += "&immutable=1"
    with ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        db.execute("BEGIN")
        marker = dict(db.execute("SELECT k, v FROM marker"))
        if pos < limit and (
            json.loads(marker.get("global_step", "0")) < step
            or json.loads(marker.get("optimizer_durable", "false")) is not True
        ):
            raise ValueError(
                f"source ledger has not durably committed checkpoint step {step}"
            )
        inboxes = [
            stack.enter_context((inbox_dir / f"inbox-rank{r}.jsonl").open())
            for r in range(world)
        ]
        while pos < limit:
            epoch, used = divmod(pos, per_epoch)
            count = min(limit - pos, per_epoch - used)
            for stream in inboxes:
                _check_inbox_window(
                    stream,
                    count=count // world,
                    epoch=epoch,
                    indices=indices,
                    run_id=run_id,
                    strategy=strategy,
                    db=db,
                    single_epoch=schedule["prompt_epochs"] == 1,
                )
            pos += count
            if pos % per_epoch == 0:
                kept = shuffled_prompt_indices(
                    schedule["num_prompts"], epoch, schedule["prompt_seed"]
                )[:per_epoch]
                if indices != set(kept):
                    raise ValueError(
                        f"rank inboxes do not cover the retained prompts in epoch {epoch}"
                    )
                indices.clear()
    if indices:
        epoch = pos // per_epoch
        kept = shuffled_prompt_indices(
            schedule["num_prompts"], epoch, schedule["prompt_seed"]
        )[:per_epoch]
        if not indices.issubset(kept):
            raise ValueError(
                f"rank inbox contains prompts outside the retained epoch {epoch}"
            )
    return ReplayPrefix(step, indices)
