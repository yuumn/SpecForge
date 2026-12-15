"""Cold replay at an optimizer boundary against a fresh feature store and ledger."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from specforge.algorithms.common.providers import (
    MODEL_PROVENANCE_CONTRACT_KEY,
    StepRuntimeConfig,
)
from specforge.distributed import Topology
from specforge.launch import build_disagg_online_consumer
from specforge.optimizer import BF16Optimizer
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from specforge.runtime.data_plane.streaming_ref_channel import StreamingRefChannel
from specforge.training.online_replay import read_replay_prefix
from specforge.training.provenance import MODEL_SOURCE_IDENTITY_FORMAT
from tests.test_runtime._fixtures import reference_runtime
from tests.test_runtime.test_checkpoint_resume import (
    _fake_seam,
    _no_fsdp_wrap,
    _spec,
    _x_collate,
)
from tests.test_runtime.test_disagg_online_shared_plane import ALGORITHM
from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore


class TestOnlineReplay(unittest.TestCase):
    def test_replay_optimizer_rng_and_data_against_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if not dist.is_initialized():
                dist.init_process_group(
                    "gloo",
                    store=dist.FileStore(str(root / "pg"), 1),
                    rank=0,
                    world_size=1,
                )
                self.addCleanup(dist.destroy_process_group)

            # Simulate out-of-order completion. Step 1 trained on row 3; row 0
            # was acknowledged later and must be recaptured even though it is
            # earlier in dataset order.
            order = [3, 0, 2, 1]
            schedule = dict(
                global_batch_size=1,
                dp_size=1,
                batch_size=1,
                accumulation_steps=1,
                prompts_per_epoch=4,
                num_prompts=4,
                prompt_epochs=2,
                prompt_seed=42,
                total_steps=8,
                version=1,
            )

            def run(directory, rows, checkpoint=None, prefix=None):
                directory.mkdir()
                claim = directory.name
                (directory / "refs.jsonl.producer_claim").write_text(claim)
                saved_schedule = dict(schedule)
                if prefix:
                    saved_schedule["replay_prefix"] = prefix.serialize()
                (directory / "refs.jsonl.schedule.json").write_text(
                    json.dumps(saved_schedule)
                )
                transport = _FakeMooncakeStore()
                features = MooncakeFeatureStore(
                    store=transport, store_id="run", retain_on_release=True
                )
                channel = StreamingRefChannel(str(directory / "refs.jsonl"))
                Composite, _ = _fake_seam()
                model = Composite()
                with (
                    _no_fsdp_wrap(),
                    patch(
                        "specforge.training.program.program_spec", return_value=_spec()
                    ),
                ):
                    trainer = build_disagg_online_consumer(
                        algorithm=ALGORITHM,
                        feature_store=features,
                        channel=channel,
                        draft_model=model,
                        optimizer_factory=lambda m: BF16Optimizer(
                            m, lr=0.05, max_grad_norm=1.0, warmup_ratio=0, total_steps=8
                        ),
                        runtime=reference_runtime(),
                        run_id="run",
                        output_dir=str(directory / "out"),
                        total_steps=8,
                        max_steps=3,
                        save_interval=1,
                        save_each_epoch=False,
                        prompts_per_epoch=4,
                        consumer_dispatch="round_robin",
                        metadata_db_path=str(directory / "consumer.sqlite"),
                        inbox_dir=str(directory / "inboxes"),
                        collate_fn=_x_collate,
                        topology=Topology(),
                        idle_timeout_s=5,
                        strategy_kwargs=StepRuntimeConfig(
                            options={},
                            resume_contract={
                                MODEL_PROVENANCE_CONTRACT_KEY: (
                                    (
                                        "source_identity_format",
                                        MODEL_SOURCE_IDENTITY_FORMAT,
                                    ),
                                )
                            },
                            allowed_missing_checkpoint_keys=frozenset(),
                        ),
                        resume_from=checkpoint,
                        replay_step=prefix.step if prefix else None,
                        attempt_id=claim,
                        async_ack=False,
                    )
                if prefix:
                    self.assertEqual(trainer.global_step, prefix.step)
                    shard = torch.load(
                        Path(checkpoint) / "training_state_rank0.pt", weights_only=False
                    )
                    self.assertTrue(
                        torch.equal(torch.get_rng_state(), shard["rng"]["torch"])
                    )
                for index in rows:
                    task = f"epoch0000-prompt{index:012d}"
                    ref = features.put(
                        {"x": torch.tensor([[float(index + 1)]])},
                        sample_id=f"run:{task}",
                        metadata={
                            "source_task_id": task,
                            "run_id": "run",
                            "strategy": "eagle3",
                            "num_tokens": 1,
                        },
                    )
                    channel.publish(ref)
                channel.close()
                self.assertEqual(trainer.fit(), 3)
                return model.draft_model.w.detach().clone()

            original = root / "original"
            expected = run(original, order)
            checkpoint = original / "out/run-step1"
            args = dict(schedule=schedule, run_id="run", strategy="eagle3")
            prefix = read_replay_prefix(original, checkpoint, **args)
            self.assertEqual(prefix.indices, {3})
            branch = root / "replay"
            actual = run(
                branch,
                [i for i in order if i not in prefix.indices],
                str(checkpoint),
                prefix,
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            # A replay can itself be replayed; its local inbox starts at step 2.
            next_checkpoint = branch / "out/run-step2"
            self.assertEqual(
                read_replay_prefix(branch, next_checkpoint, **args).indices, {3, 0}
            )
            with self.assertRaisesRegex(ValueError, "different online attempt"):
                read_replay_prefix(original, next_checkpoint, **args)
            with sqlite3.connect(branch / "consumer.sqlite") as db:
                db.execute(
                    "delete from acked where sample_id=?",
                    ("run:epoch0000-prompt000000000000",),
                )
            with self.assertRaisesRegex(ValueError, "unacknowledged"):
                read_replay_prefix(branch, next_checkpoint, **args)
