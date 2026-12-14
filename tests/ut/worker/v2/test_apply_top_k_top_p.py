# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""apply_top_k_top_p behavior through the triton override table entry and pyramid routing.

Moved from tests/ut/test_triton_kernel_overrides.py: these cases target
``vllm_ascend.worker.v2.sample.apply_top_k_top_p``, not the override table
itself (covered there by signature/registration contract tests).
"""

from __future__ import annotations

from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

import vllm_ascend.worker.v2.sample.apply_top_k_top_p as topk_topp_impl_module
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.topk_topp_pyramid import can_use_topk_topp_pyramid
from vllm_ascend.triton_kernel_overrides import TRITON_KERNEL_OVERRIDES

# The sampler never passes ``mask_value``, but the registered name sits
# on upstream's defining module, so any caller following upstream's
# documented signature reaches this impl. The tests below follow the
# wrapper's control flow top to bottom, one test per branch.
_TOPK_TOPP_KEY = "vllm.v1.sample.ops.topk_topp_triton.apply_top_k_top_p_triton"


def _disable_npu_top_k_top_p(monkeypatch):
    """Route the default branch to the reference implementation on CPU."""
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", False)


def test_topk_topp_custom_mask_value_no_topk_no_topp_returns_logits(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, float("-inf"), 2.0]])
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits.clone(), None, None, mask_value=-100.0)
    # No top-k/top-p means no masked positions; legitimate -inf entries
    # must survive the fill-value rewrite.
    assert out.tolist() == [[4.0, 1.0, float("-inf"), 2.0]]


@pytest.mark.parametrize("style", ["positional", "keyword"])
def test_topk_topp_custom_mask_value_fills_masked_positions(style, monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, 3.0, 2.0]])
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    if style == "positional":
        out = impl(logits.clone(), k, None, -100.0)
    else:
        out = impl(logits.clone(), k, None, mask_value=-100.0)
    # Top-2 keeps 4.0 and 3.0; the masked positions carry the fill value.
    assert out.tolist() == [[4.0, -100.0, 3.0, -100.0]]


def test_topk_topp_custom_mask_value_kept_vs_masked_input_neginf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    # Row 0: k covers the whole row, so the input -inf survives top-k
    # and must stay -inf -- the fill value is only for positions the
    # filter masks. Row 1: no input -inf; the masked positions take the
    # fill value. Row 2: k=3 keeps 4.0, 3.0, and 1.0, so the filter
    # masks the input -inf -- it takes the fill value like upstream's
    # Triton kernel, which never checks what a masked position held.
    logits = torch.tensor(
        [
            [4.0, 1.0, float("-inf"), 3.0],
            [4.0, 1.0, 3.0, 2.0],
            [4.0, 1.0, float("-inf"), 3.0],
        ]
    )
    k = torch.tensor([4, 2, 3], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits.clone(), k, None, mask_value=-100.0)
    assert out.tolist() == [
        [4.0, 1.0, float("-inf"), 3.0],
        [4.0, -100.0, 3.0, -100.0],
        [4.0, 1.0, -100.0, 3.0],
    ]


def test_topk_topp_custom_mask_value_top_p_masks_input_neginf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    # Top-p alone: the sentinel standing in for the input -inf carries
    # zero probability, so the filter masks it like any other tail
    # token and it takes the fill value; only the top logit survives.
    logits = torch.tensor([[4.0, 1.0, float("-inf"), 3.0]])
    p = torch.tensor([0.5], dtype=torch.float32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits.clone(), None, p, mask_value=-100.0)
    assert out.tolist() == [[4.0, -100.0, -100.0, -100.0]]


def test_topk_topp_default_mask_value_forwards_to_npu_operator(monkeypatch):
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    fake_op = MagicMock(return_value=torch.zeros(1, 4))
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_op)
    logits = torch.zeros(1, 4)
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits, k, None, has_topp_only_rows=False)
    fake_op.assert_called_once_with(logits, k=k, p=None)
    assert out is fake_op.return_value
    # The pre-existing no-masking early exit still bypasses the operator.
    same = impl(logits, None, None)
    fake_op.assert_called_once()
    assert same is logits


def test_topk_topp_default_mask_value_masks_with_neg_inf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    # The sampler's own calling style: keyword ``has_topp_only_rows`` only.
    logits = torch.tensor([[4.0, 1.0, 3.0, 2.0]])
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits.clone(), k, None, has_topp_only_rows=False)
    assert out.tolist() == [[4.0, float("-inf"), 3.0, float("-inf")]]


@pytest.mark.parametrize(
    "device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P, None]
)
def test_top_k_top_p_capability_dispatch(device_type, monkeypatch):
    """Import-time selection picks the NPU backend for every real profile.

    Loaded through an isolated module copy so the implementation already
    imported by other tests in this process is not changed.
    """
    import importlib
    import importlib.util
    from types import SimpleNamespace

    from vllm_ascend.device.hardware_profile import get_hardware_profile

    shared = importlib.import_module("vllm_ascend.worker.v2.sample.apply_top_k_top_p")
    spec = importlib.util.spec_from_file_location("_top_k_top_p_dispatch_test", shared.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    profile = (
        get_hardware_profile(device_type) if device_type is not None else SimpleNamespace(supports=lambda _: False)
    )
    with patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile", return_value=profile):
        spec.loader.exec_module(module)

    # The public entry wraps the two backends to honor the upstream ``mask_value``
    # contract, so it is never identical to either backend object. Verify the
    # routing instead: swap both backends for recording doubles and observe
    # which one a plain, default-mask_value call reaches, matching how
    # production samplers invoke the entry positionally.
    fake_npu = Mock()
    fake_pytorch = Mock()
    monkeypatch.setattr(module, "_apply_top_k_top_p_npu", fake_npu)
    monkeypatch.setattr(module, "_apply_top_k_top_p_pytorch", fake_pytorch)

    module.apply_top_k_top_p(torch.zeros(2, 8), torch.tensor([4, 4]), None)

    if device_type is None:
        fake_pytorch.assert_called_once()
        fake_npu.assert_not_called()
    else:
        fake_npu.assert_called_once()
        fake_pytorch.assert_not_called()


def test_can_use_topk_topp_pyramid_rejects_cpu_small_vocab_and_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not can_use_topk_topp_pyramid(torch.zeros((2, 248320), dtype=torch.float32))
    assert not can_use_topk_topp_pyramid(torch.zeros((2, 16), dtype=torch.float32))

    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    monkeypatch.setattr(pyramid_mod.envs, "VLLM_BATCH_INVARIANT", True)
    fake_npu = MagicMock(device=MagicMock(type="npu"), ndim=2, dtype=torch.float32, shape=(2, 248320))
    fake_npu.stride.return_value = 1
    assert not can_use_topk_topp_pyramid(fake_npu)


@pytest.mark.parametrize("mask_value", [float("-inf"), -100.0])
def test_apply_top_k_top_p_routes_eligible_npu_logits_to_triton_pyramid(
    monkeypatch: pytest.MonkeyPatch,
    mask_value: float,
) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TRITON", True)
    monkeypatch.setattr(topk_topp_impl_module, "can_use_topk_topp_pyramid", lambda x, k=None, p=None: True)
    sentinel_out = torch.zeros((2, 8))
    fake_triton = MagicMock(return_value=sentinel_out)
    fake_aclnn = MagicMock()
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_triton_ascend", fake_triton)
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_aclnn)

    logits = torch.zeros((2, 8), dtype=torch.float32)
    k = torch.tensor([2, 4], dtype=torch.int32)
    p = torch.tensor([0.9, 0.95], dtype=torch.float32)

    out = topk_topp_impl_module.apply_top_k_top_p(logits, k, p, mask_value=mask_value)
    assert out is sentinel_out
    fake_triton.assert_called_once()
    called_logits = fake_triton.call_args.args[0]
    if mask_value == float("-inf"):
        assert called_logits is logits
    else:
        assert called_logits is not logits
        torch.testing.assert_close(called_logits, logits)
    assert fake_triton.call_args.kwargs == {"k": k, "p": p, "mask_value": mask_value}
    fake_aclnn.assert_not_called()


def test_apply_top_k_top_p_falls_back_to_aclnn_and_casts_int64_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TRITON", True)
    monkeypatch.setattr(topk_topp_impl_module, "can_use_topk_topp_pyramid", lambda x, k=None, p=None: False)
    fake_aclnn = MagicMock(side_effect=lambda x, k=None, p=None: x)
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_aclnn)

    logits = torch.zeros((2, 8), dtype=torch.float32)
    k64 = torch.tensor([2, 4], dtype=torch.int64)
    topk_topp_impl_module.apply_top_k_top_p(logits, k64, None)

    fake_aclnn.assert_called_once()
    called_k = fake_aclnn.call_args.kwargs["k"]
    assert called_k.dtype == torch.int32
    assert called_k.tolist() == [2, 4]


def test_apply_top_k_top_p_noop_when_k_and_p_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    fake_triton = MagicMock()
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_triton_ascend", fake_triton)
    logits = torch.tensor([[1.0, float("-inf"), 2.0]])
    assert topk_topp_impl_module.apply_top_k_top_p(logits, None, None, mask_value=-100.0) is logits
    fake_triton.assert_not_called()


def test_topk_topp_pyramid_fallback_tie_quota_and_inclusive_topk_cpu() -> None:
    """Execute the production pyramid Triton kernels on CPU via TRITON_INTERPRET=1.

    Runs in an isolated child process because ``tests/ut/conftest.py`` replaces
    ``triton.runtime`` with a MagicMock on CPU hosts. Verifies that radix
    fallback applies an exact ascending-index quota to tokens tied at the top-p
    cutoff (4,096 equal finite logits with k=None, p=0.5 keeps 2,048 tokens)
    while preserving the inclusive tie rule for top-k-only rows.
    """
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")

    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    repo_root = str(Path(pyramid_mod.__file__).resolve().parents[4])
    script = """
import torch
from unittest.mock import patch
from vllm.triton_utils import HAS_TRITON
if not HAS_TRITON:
    raise SystemExit(77)
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
import vllm_ascend.ops.triton.sample.topk_topp_pyramid as mod

with patch.object(mod, "init_device_properties_triton"), patch.object(mod, "get_vectorcore_num", return_value=4):
    # 1. Exact top-p-only equal-logit fallback: 4,096 equal logits, k=None, p=0.5 -> 2,048 kept.
    equal_logits = torch.full((1, 4096), 1.5, dtype=torch.float32)
    p_half = torch.tensor([0.5], dtype=torch.float32)
    got_equal = mod.apply_top_k_top_p_triton_ascend(equal_logits.clone(), k=None, p=p_half)
    ref_equal = apply_top_k_top_p_pytorch(equal_logits.clone(), k=None, p=p_half)
    assert int(torch.isfinite(got_equal).sum().item()) == int(torch.isfinite(ref_equal).sum().item()) == 2048
    assert torch.isfinite(got_equal[0, :2048]).all()
    assert torch.isneginf(got_equal[0, 2048:]).all()

    # 2. Mixed fallback batch:
    #    Row 0: top-k-only (p=1.0) preserves inclusive tie rule -> all 4,096 kept.
    #    Row 1: 1,000 tokens at 1.0 + 3,096 tokens at 0.0, p=0.5 -> all 1,000 + first 189 kept.
    #    Row 2: combined k=200, p=0.5 on 4,096 equal logits -> 2,048 kept.
    mixed = torch.full((3, 4096), 0.0, dtype=torch.float32)
    mixed[0, :] = 2.0
    mixed[1, :1000] = 1.0
    mixed[2, :] = 1.0
    k_mixed = torch.tensor([200, 4096, 200], dtype=torch.int32)
    p_mixed = torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32)
    got_mixed = mod.apply_top_k_top_p_triton_ascend(mixed.clone(), k=k_mixed, p=p_mixed)
    ref_mixed = apply_top_k_top_p_pytorch(mixed.clone(), k=k_mixed, p=p_mixed)

    for row_idx in range(3):
        got_mask = torch.isfinite(got_mixed[row_idx])
        ref_mask = torch.isfinite(ref_mixed[row_idx])
        assert got_mask.sum().item() == ref_mask.sum().item()
        assert torch.equal(got_mixed[row_idx][got_mask].sort().values, ref_mixed[row_idx][ref_mask].sort().values)
    assert torch.isfinite(got_mixed[0]).all()
    assert torch.isfinite(got_mixed[1, :1189]).all() and torch.isneginf(got_mixed[1, 1189:]).all()
    assert torch.isfinite(got_mixed[2, :2048]).all() and torch.isneginf(got_mixed[2, 2048:]).all()
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    if proc.returncode == 77:
        pytest.skip("Triton interpreter backend unavailable in this CPU environment")
    assert proc.returncode == 0, f"TRITON_INTERPRET verification failed:\n{proc.stdout}\n{proc.stderr}"


def test_topk_topp_pyramid_workspace_pool_reuse_and_capture_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eager workspace reuse, stream separation, and graph-capture bypass."""
    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    pool = pyramid_mod._PyramidWorkspacePool
    pool.clear()
    dev = torch.device("cpu")
    orig_empty = torch.empty
    alloc_count = 0

    def counting_empty(*args, **kwargs):
        nonlocal alloc_count
        alloc_count += 1
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(pyramid_mod.torch, "empty", counting_empty)
    monkeypatch.setattr(pyramid_mod, "_is_stream_capturing", lambda _d: False)
    stream_id = 101
    monkeypatch.setattr(pyramid_mod, "_current_stream_id", lambda _d: stream_id)

    try:
        ws1 = pool.acquire(dev, rows=4, groups=128, supergroups=8)
        assert alloc_count == 1
        for buf in ws1:
            assert buf.is_contiguous()
            assert (buf.data_ptr() - ws1.level1.data_ptr()) % pyramid_mod._WORKSPACE_ALIGN_BYTES == 0

        # Smaller or equal request on the same stream reuses the exact cached slab with zero allocations.
        ws2 = pool.acquire(dev, rows=2, groups=128, supergroups=8)
        assert alloc_count == 1
        assert ws2.level1.data_ptr() == ws1.level1.data_ptr()
        assert ws2.level1.shape == (2, 128)
        assert ws2.fallback_eq_last_idx.shape == (2,)

        # Distinct stream gets an isolated slab.
        stream_id = 202
        ws_other_stream = pool.acquire(dev, rows=4, groups=128, supergroups=8)
        assert alloc_count == 2
        assert ws_other_stream.level1.data_ptr() != ws1.level1.data_ptr()

        # Stream capture allocates a fresh private slab without aliasing or mutating the eager cache.
        stream_id = 101
        cached_before = pool._slabs[(dev, 101)]
        monkeypatch.setattr(pyramid_mod, "_is_stream_capturing", lambda _d: True)
        ws_cap = pool.acquire(dev, rows=8, groups=128, supergroups=8)
        assert alloc_count == 3
        assert ws_cap.level1.data_ptr() != cached_before.data_ptr()
        assert pool._slabs[(dev, 101)] is cached_before
    finally:
        pool.clear()
