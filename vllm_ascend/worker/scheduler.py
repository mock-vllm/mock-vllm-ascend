"""Minimal mock scheduler used by the review fixtures."""

from __future__ import annotations


class Scheduler:
    def __init__(self, max_num_seqs: int = 256) -> None:
        self.max_num_seqs = max_num_seqs

    def schedule(self, waiting: list[int]) -> list[int]:
        return waiting[: self.max_num_seqs]


def select_requests_for_batch(requests, max_batch_size):
    """Select at most max_batch_size requests for the next decode batch."""
    selected = requests[:max_batch_size]
    return requests
