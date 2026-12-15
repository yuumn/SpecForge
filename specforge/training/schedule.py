"""Training-step horizon shared by optimizer and strategy schedules."""

from __future__ import annotations

import random
from typing import Optional


def shuffled_prompt_indices(count: int, epoch: int, seed: int) -> list[int]:
    indices = list(range(count))
    random.Random(int(seed) + int(epoch)).shuffle(indices)
    return indices


def samples_per_epoch(num_samples: int, global_batch_size: int) -> int:
    """Number of samples in complete optimizer batches from a single epoch."""
    if global_batch_size < 1:
        raise ValueError(f"global_batch_size must be positive, got {global_batch_size}")
    kept = num_samples // global_batch_size * global_batch_size
    if kept < 1:
        raise ValueError(
            f"one epoch produces no optimizer step: samples={num_samples}, "
            f"global_batch_size={global_batch_size}"
        )
    return kept


def resolve_total_steps(
    *,
    total_steps: Optional[int],
    max_steps: Optional[int],
    num_samples: Optional[int],
    batch_size: int,
    accumulation_steps: int,
    num_epochs: int,
) -> int:
    """Resolve one optimizer-step horizon from explicit limits or finite data."""
    if total_steps is not None:
        return total_steps
    if max_steps is not None:
        return max_steps
    if num_samples is None:
        raise ValueError(
            "a streaming training run requires training.total_steps or "
            "training.max_steps so optimizer and loss schedules share a horizon"
        )
    if num_epochs < 1:
        raise ValueError(
            f"training data produces no optimizer step: num_epochs={num_epochs}"
        )

    samples_per_step = batch_size * accumulation_steps
    kept = samples_per_epoch(num_samples, samples_per_step)
    return (kept // samples_per_step) * num_epochs


def resolve_online_total_steps(
    *,
    num_prompts: int,
    prompt_epochs: int,
    dp_size: int,
    batch_size: int,
    accumulation_steps: int,
) -> int:
    """Resolve the optimizer horizon for one finite online prompt plan.

    Each epoch supplies a whole number of global optimizer windows.
    """
    values = {
        "num_prompts": num_prompts,
        "prompt_epochs": prompt_epochs,
        "dp_size": dp_size,
        "batch_size": batch_size,
        "accumulation_steps": accumulation_steps,
    }
    invalid = {name: value for name, value in values.items() if int(value) < 1}
    if invalid:
        raise ValueError(
            "online schedule inputs must be positive integers, got " f"{invalid}"
        )

    global_optimizer_quantum = int(dp_size) * int(batch_size) * int(accumulation_steps)
    kept = samples_per_epoch(int(num_prompts), global_optimizer_quantum)
    return (kept // global_optimizer_quantum) * int(prompt_epochs)


def validate_fixed_accumulation_plan(
    *,
    num_samples: int,
    batch_size: int,
    accumulation_steps: int,
    num_epochs: int,
    max_steps: Optional[int],
) -> None:
    """Reject a known partial accumulation before model/optimizer assembly.

    Public offline builders trim before sharding. Direct callers supplying
    their own rank-local ref plan must also end each epoch on a full window,
    unless training stops before reaching the first partial window.
    """
    samples_per_epoch(num_samples, batch_size * accumulation_steps)
    micro_batches = int(num_samples) // int(batch_size)
    complete_steps, remainder = divmod(micro_batches, int(accumulation_steps))
    stops_before_remainder = max_steps is not None and int(max_steps) <= complete_steps
    if remainder and not stops_before_remainder:
        raise ValueError(
            "fixed training plan ends with incomplete gradient accumulation: "
            f"each of {num_epochs} epoch(s) supplies {micro_batches} micro-batches "
            f"with accumulation_steps={accumulation_steps} "
            f"(remainder={remainder}); adjust batch/accumulation or set "
            f"max_steps <= {complete_steps}"
        )


__all__ = [
    "resolve_online_total_steps",
    "resolve_total_steps",
    "samples_per_epoch",
    "shuffled_prompt_indices",
    "validate_fixed_accumulation_plan",
]
