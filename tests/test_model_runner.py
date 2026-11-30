import pytest

from vllm_ascend.worker.model_runner import ModelRunner


class _InputIds:
    def __init__(self, batch_size: int) -> None:
        self.shape = (batch_size, 4)


def test_prepare_inputs_keeps_one_block_table_per_sequence() -> None:
    runner = ModelRunner(max_batch_size=4)
    runner.block_tables = [[0], [1], [2]]

    out = runner.prepare_inputs(_InputIds(3), [4, 4, 4])

    assert len(out["block_tables"]) == 3
