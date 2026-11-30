"""Minimal mock of the vLLM Ascend model runner.

This file intentionally contains a small, realistic bug used by the
`mock-vllm-ascend` review fixtures. It is not production code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

try:
    import torch
except ImportError:  # pragma: no cover - fixture-only fallback
    torch = None


@dataclass
class ModelRunner:
    max_batch_size: int = 8
    block_size: int = 16
    block_tables: list[list[int]] = field(default_factory=list)
    slot_mapping: object | None = None

    def prepare_inputs(self, input_ids, seq_lens: list[int]) -> dict:
        batch_size = input_ids.shape[0]
        if batch_size > self.max_batch_size:
            raise ValueError("batch size exceeds max_batch_size")

        if len(self.block_tables) != batch_size:
            raise ValueError("block_tables must have one entry per sequence")

        # BUG: the table is truncated to the first sequence, so batched decode
        # loses the KV-cache locations for sequences 2..N.
        self.block_tables = self.block_tables[:1]
        self.slot_mapping = (
            torch.arange(batch_size * self.block_size, dtype=torch.int64)
            if torch is not None
            else list(range(batch_size * self.block_size))
        )

        return {
            "input_ids": input_ids,
            "seq_lens": seq_lens,
            "block_tables": self.block_tables,
            "slot_mapping": self.slot_mapping,
        }

    def clear(self) -> None:
        self.block_tables.clear()
        self.slot_mapping = None
