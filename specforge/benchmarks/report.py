# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Result records, the console summary, and the JSON report."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from functools import cached_property
from typing import Any, Dict, List, Optional


@dataclass
class SpecDetails:
    """Stream completed requests and count accepted prefixes for one task."""

    path: str
    context: dict[str, Any]
    counts: list[int] = field(default_factory=list)

    def write(self, **record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**self.context, **record}, allow_nan=False) + "\n")

    def request(
        self, sample, turn, rounds, verify_count, output_ids, *, prefill_top_tokens=None
    ):
        if len(rounds) != (verify_count or 0):
            raise RuntimeError(
                "Missing or incomplete spec_trace. Use the bundled SGLang with SGLANG_SPEC_TRACE=1."
            )
        offset = 1  # Prefill emits the first token before verification starts.
        for row in rounds:
            width = len(row["token_ids"])
            accepted = row["accepted_length"]
            if not self.counts:
                self.counts = [0] * (width + 1)
            if width + 1 != len(self.counts) or not 0 <= accepted <= width:
                raise ValueError("Expected fixed-width speculative verification")
            # EOS or the length limit can truncate the last verification round.
            emitted = output_ids[offset : offset + accepted]
            if offset >= len(output_ids) or emitted != row["token_ids"][: len(emitted)]:
                raise ValueError("spec_trace does not match output_ids")
            offset += accepted
            key = "bonus_token_id" if accepted == width else "replacement_token_id"
            row[key] = output_ids[offset] if offset < len(output_ids) else None
            offset += 1
            for i in range(accepted + 1):
                self.counts[i] += 1
        self.write(
            type="request",
            sample=sample,
            turn=turn,
            rounds=rounds,
            prefill_token_id=output_ids[0] if output_ids else None,
            prefill_top_tokens=prefill_top_tokens,
            output_ids=output_ids,
        )

    def summary(self):
        c = self.counts  # c[i] counts rounds that accepted at least i proposals.
        self.write(
            type="summary",
            verify_count=c[0] if c else 0,
            acceptance_rate=[n / c[0] for n in c[1:]],
            conditional_acceptance_rate=[
                n / prev if prev else None for prev, n in zip(c, c[1:])
            ],
        )


@dataclass
class TaskMetrics:
    """Aggregate measurements for one task under one server configuration."""

    num_samples: int
    #: Requests in the timed phase; exceeds ``num_samples`` for multi-turn tasks.
    num_requests: int
    output_tokens: int
    latency_seconds: float
    throughput_tokens_per_second: float
    #: Request-level (macro) mean acceptance length: ``mean_i(tau_i)`` across
    #: requests with acceptance stats; ``None`` without speculation.
    accept_length_macro: Optional[float] = None
    #: Step-level (micro) mean acceptance length: ``sum_i(L_i) / sum_i(R_i)``
    #: across requests with ``spec_verify_count > 0``; ``None`` without speculation.
    accept_length_micro: Optional[float] = None
    spec_verify_count: Optional[int] = None
    num_requests_with_acceptance_stats: int = 0
    #: Fraction of scored samples that were correct; ``None`` for unscored tasks.
    accuracy: Optional[float] = None
    num_scored: int = 0
    #: Samples that failed due to an HTTP/request error and were excluded from scoring.
    num_failed: int = 0


@dataclass
class RunRecord:
    """One row of the report: which config, which task, what was measured."""

    #: ``None`` when measuring a running server whose configuration is unknown.
    config: Optional[Dict[str, Any]]
    task: Dict[str, Any]
    metrics: TaskMetrics

    @property
    def config_label(self) -> str:
        return self.config["label"] if self.config else "server"


@dataclass
class BenchmarkReport:
    model: str
    draft_model: Optional[str]
    sampling: Dict[str, Any]
    concurrency: int
    created_at: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z")
    )
    runs: List[RunRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @cached_property
    def _stamp(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S")

    def stem(self, output_dir: str, name: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.join(output_dir, f"{name}_{self._stamp}")

    def write(self, output_dir: str, name: str) -> str:
        path = self.stem(output_dir, name) + ".json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        return path


_COLUMNS = (
    ("config", "<", 18),
    ("task", "<", 14),
    ("samples", ">", 7),
    ("failed", ">", 6),
    ("tokens", ">", 9),
    ("tok/s", ">", 9),
    ("accept_macro", ">", 12),
    ("accept_micro", ">", 12),
    ("accuracy", ">", 9),
)


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_summary(report: BenchmarkReport) -> str:
    """Render the runs as a fixed-width table."""
    header = "  ".join(f"{name:{align}{width}}" for name, align, width in _COLUMNS)
    rule = "-" * len(header)
    lines = [header, rule]
    for run in report.runs:
        metrics = run.metrics
        values = (
            run.config_label,
            run.task["name"],
            metrics.num_samples,
            metrics.num_failed,
            metrics.output_tokens,
            _fmt(metrics.throughput_tokens_per_second, 1),
            _fmt(metrics.accept_length_macro, 3),
            _fmt(metrics.accept_length_micro, 3),
            (
                _fmt(metrics.accuracy * 100, 1) + "%"
                if metrics.accuracy is not None
                else "-"
            ),
        )
        lines.append(
            "  ".join(
                f"{str(value):{align}{width}}"
                for value, (_, align, width) in zip(values, _COLUMNS)
            )
        )
    return "\n".join(lines)


__all__ = [
    "BenchmarkReport",
    "RunRecord",
    "SpecDetails",
    "TaskMetrics",
    "format_summary",
]
