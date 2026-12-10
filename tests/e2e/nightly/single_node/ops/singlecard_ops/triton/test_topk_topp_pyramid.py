# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU golden, NPUGraph, and zero-recompilation tests for topk_topp_pyramid."""

from __future__ import annotations

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.topk_topp_pyramid import (
    _apply_mask_scatter_kernel,
    _fallback_radix_kernel,
    _pyramid_stats_kernel,
    _PyramidWorkspacePool,
    _select_fast_kernel,
    apply_top_k_top_p_triton_ascend,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _ref_with_mask_value(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    if k is None and p is None:
        return logits.clone()
    if mask_value == float("-inf"):
        return apply_top_k_top_p_pytorch(logits.clone(), k=k, p=p)
    input_neginf = torch.isneginf(logits)
    sentinel = torch.finfo(logits.dtype).min
    sanitized = torch.where(input_neginf, sentinel, logits)
    out = apply_top_k_top_p_pytorch(sanitized, k=k, p=p)
    masked = torch.isneginf(out)
    out = torch.where(masked, mask_value, out)
    return torch.where(input_neginf & ~masked, float("-inf"), out)


def _kernel_cache_count(kernel) -> int:
    return sum(len(d) for d in getattr(kernel, "device_caches", {}).values())


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("rows", "vocab", "dtype", "scale", "k_val", "p_val", "mask_value"),
    [
        (8, 248320, torch.float32, 1.0, 20, 0.95, float("-inf")),
        (8, 248320, torch.float32, 4.0, None, 0.95, float("-inf")),
        (4, 248320, torch.float32, 1.0, 20, 0.95, -100.0),
        (4, 32000, torch.float32, 1.0, 200, 0.95, float("-inf")),
        (4, 151936, torch.float32, 1.0, 50, None, float("-inf")),
    ],
)
def test_topk_topp_pyramid_matches_reference_bit_exact(
    rows: int,
    vocab: int,
    dtype: torch.dtype,
    scale: float,
    k_val: int | None,
    p_val: float | None,
    mask_value: float,
) -> None:
    init_device_properties_triton()
    dev = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(42)
    logits = (torch.randn((rows, vocab), generator=gen, dtype=dtype) * scale).to(dev)
    k = None if k_val is None else torch.full((rows,), k_val, dtype=torch.int32, device=dev)
    p = None if p_val is None else torch.full((rows,), p_val, dtype=torch.float32, device=dev)

    got = apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=p, mask_value=mask_value)
    ref = _ref_with_mask_value(logits, k=k, p=p, mask_value=mask_value)
    torch.npu.synchronize()
    assert torch.equal(got, ref)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_bf16_ties_and_wide_radix_nucleus() -> None:
    """Verify BF16 equal-value tie stability and wide flat-distribution radix fallback."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(42)

    # BF16 at V=248,320 can produce identical BF16 logits right on the top-p boundary;
    # the kept multiset and per-row kept count must match reference identically.
    logits_bf16 = torch.randn((4, 248320), generator=gen, dtype=torch.bfloat16).to(dev)
    k = torch.full((4,), 20, dtype=torch.int32, device=dev)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    got_bf16 = apply_top_k_top_p_triton_ascend(logits_bf16.clone(), k=k, p=p)
    ref_bf16 = _ref_with_mask_value(logits_bf16, k=k, p=p)
    torch.npu.synchronize()
    for r in range(4):
        got_vals = got_bf16[r][torch.isfinite(got_bf16[r])].sort().values
        ref_vals = ref_bf16[r][torch.isfinite(ref_bf16[r])].sort().values
        assert torch.equal(got_vals, ref_vals)

    # Wide flat N(0, 1) top-p-only distribution (~184K kept tokens) triggers radix fallback;
    # kept probability mass matches within FP32 accumulation tolerance.
    logits_flat = torch.randn((4, 248320), generator=gen, dtype=torch.float32).to(dev)
    got_flat = apply_top_k_top_p_triton_ascend(logits_flat.clone(), k=None, p=p)
    ref_flat = _ref_with_mask_value(logits_flat, k=None, p=p)
    torch.npu.synchronize()
    probs = torch.softmax(logits_flat, dim=-1)
    got_mass = torch.where(torch.isfinite(got_flat), probs, 0.0).sum(dim=-1)
    ref_mass = torch.where(torch.isfinite(ref_flat), probs, 0.0).sum(dim=-1)
    torch.testing.assert_close(got_mass, ref_mass, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_ties_kept_neginf_and_mixed_rows() -> None:
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 4096
    logits = torch.full((5, vocab), -10.0, dtype=torch.float32, device=dev)
    # Row 0: k covers full row with legitimate -inf kept intact
    logits[0, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    # Row 1: boundary tie at k=3
    logits[1, :5] = torch.tensor([5.0, 4.0, 3.0, 3.0, 1.0], device=dev)
    # Row 2: input -inf masked when k=3
    logits[2, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    # Row 3: all -inf
    logits[3, :] = float("-inf")
    # Row 4: fewer than k finite values (cutoff == -inf keeps all ties)
    logits[4, :] = float("-inf")
    logits[4, 0] = 4.0

    k = torch.tensor([vocab, 3, 3, 2, 2], dtype=torch.int32, device=dev)
    got = apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=None, mask_value=-100.0)
    ref = _ref_with_mask_value(logits, k=k, p=None, mask_value=-100.0)
    torch.npu.synchronize()
    assert torch.equal(got, ref)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_fallback_tie_quota_and_topk_inclusive_ties() -> None:
    """Verify exact top-p tie quota on radix fallback and inclusive ties for top-k-only rows."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 4096

    # 4,096 equal finite logits with k=None, p=0.5 hits radix fallback and must keep 2,048 tokens.
    equal_logits = torch.full((1, vocab), 1.5, dtype=torch.float32, device=dev)
    p_half = torch.tensor([0.5], dtype=torch.float32, device=dev)
    got_p = apply_top_k_top_p_triton_ascend(equal_logits.clone(), k=None, p=p_half)
    ref_p = _ref_with_mask_value(equal_logits, k=None, p=p_half)
    torch.npu.synchronize()
    assert int(torch.isfinite(got_p).sum().item()) == int(torch.isfinite(ref_p).sum().item()) == 2048
    assert torch.isfinite(got_p[0, :2048]).all() and torch.isneginf(got_p[0, 2048:]).all()

    # Top-k-only fallback rows preserve the inclusive tie rule (all 4,096 kept).
    k_200 = torch.tensor([200], dtype=torch.int32, device=dev)
    got_k = apply_top_k_top_p_triton_ascend(equal_logits.clone(), k=k_200, p=None)
    ref_k = _ref_with_mask_value(equal_logits, k=k_200, p=None)
    torch.npu.synchronize()
    assert torch.equal(got_k, ref_k)

    # Mixed batch: p=1.0 top-k-only (4,096 kept), partial tie boundary (1,189 kept), k=200 + p=0.5 (2,048 kept).
    mixed = torch.full((3, vocab), 0.0, dtype=torch.float32, device=dev)
    mixed[0, :] = 2.0
    mixed[1, :1000] = 1.0
    mixed[2, :] = 1.0
    k_mixed = torch.tensor([200, vocab, 200], dtype=torch.int32, device=dev)
    p_mixed = torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32, device=dev)
    got_m = apply_top_k_top_p_triton_ascend(mixed.clone(), k=k_mixed, p=p_mixed)
    ref_m = _ref_with_mask_value(mixed, k=k_mixed, p=p_mixed)
    torch.npu.synchronize()
    for r in range(3):
        got_vals = got_m[r][torch.isfinite(got_m[r])].sort().values
        ref_vals = ref_m[r][torch.isfinite(ref_m[r])].sort().values
        assert torch.equal(got_vals, ref_vals)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_npugraph_and_zero_serving_recompiles() -> None:
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 248320
    # Warmup one batch size
    x = torch.randn((4, vocab), dtype=torch.float32, device=dev)
    k = torch.full((4,), 20, dtype=torch.int32, device=dev)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p)
    torch.npu.synchronize()

    kernels = (_pyramid_stats_kernel, _select_fast_kernel, _fallback_radix_kernel, _apply_mask_scatter_kernel)
    before = [_kernel_cache_count(kn) for kn in kernels]

    for bs in (1, 2, 8, 16, 32):
        xb = torch.randn((bs, vocab), dtype=torch.float32, device=dev)
        kb = torch.full((bs,), 20, dtype=torch.int32, device=dev)
        pb = torch.full((bs,), 0.95, dtype=torch.float32, device=dev)
        apply_top_k_top_p_triton_ascend(xb.clone(), k=kb, p=pb)
    torch.npu.synchronize()

    after = [_kernel_cache_count(kn) for kn in kernels]
    assert after == before

    # Steady-state smaller batch reuses the cached eager slab with zero reallocation.
    stream_key = (dev, int(torch.npu.current_stream(dev).npu_stream))
    slab_before = _PyramidWorkspacePool._slabs[stream_key]
    apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p)
    assert _PyramidWorkspacePool._slabs[stream_key] is slab_before

    # NPUGraph capture uses its own isolated pool; growing the eager slab afterward must not affect replay.
    buf = x.clone()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        apply_top_k_top_p_triton_ascend(buf, k=k, p=p)
    assert _PyramidWorkspacePool._slabs[stream_key] is slab_before

    x_big = torch.randn((64, vocab), dtype=torch.float32, device=dev)
    apply_top_k_top_p_triton_ascend(
        x_big,
        k=torch.full((64,), 20, dtype=torch.int32, device=dev),
        p=torch.full((64,), 0.95, dtype=torch.float32, device=dev),
    )

    buf.copy_(x)
    g.replay()
    torch.npu.synchronize()
    ref = _ref_with_mask_value(x, k=k, p=p)
    assert torch.equal(buf, ref)
