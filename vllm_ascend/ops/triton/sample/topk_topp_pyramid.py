# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend NPU fused exact top-k / top-p Triton operator (zero-sort 3-level pyramid).

Avoids full-vocabulary sorting and cooperative grid barriers via a non-cooperative
multi-launch 1D-DMA pipeline safe for NPUGraph/ACLGraph capture (zero CPU sync):
1. Pyramid + stats (grid=(B, splits)): 1D contiguous streaming pass computing
   level-1 (32-elem) and level-2 (512-elem) group maxima (485 supergroups at
   V=248,320 -> fits in 512-elem UB vector), zeroing per-group 32-bit popped
   bitmasks, and online FP32 softmax stats for top-p-only rows.
2. Fast exact lazy-pop selection (grid=(B,)): keeps 512-elem level-2 maxima
   resident in UB and pops exact global maxima lazily with dynamic scf.for
   (zero tl.sort), handling combined top-k + top-p and early-exit top-p-only rows.
3. Exact radix/binary-search fallback (grid=(B,)): 1-cycle no-op when all rows
   resolve in fast tier; resolves k > TIER_K or flat wide-nucleus rows on device
   without CPU sync, including exact ascending-index tie quotas for top-p rows
   while preserving inclusive ties for top-k-only rows.
4. Write-only mask fill + scatter (grid=(B, splits)): for fast-tier rows, fills
   mask_value write-only (zero HBM reads of logits) and scatters the <= TIER_K
   kept (index, value) pairs within each split's disjoint [lo, hi) range; for
   fallback rows, applies the exact (tau, eq_last_idx) predicate.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import vllm.envs as envs
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_STREAM_BLOCK = 4096
_FALLBACK_BLOCK_LOG2 = 10
_FALLBACK_BLOCK = 1 << _FALLBACK_BLOCK_LOG2
_MAX_SPLITS = 32
_TIER_K = 128
_LEVEL1_GROUP = 32
_LEVEL2_GROUP = 512
_MIN_VOCAB_SUPPORTED = 4096
_MAX_VOCAB_SUPPORTED = 1048576  # Up to 2048 supergroups (8 KB UB)
_WORKSPACE_ALIGN_BYTES = 256
_MAX_CACHED_STREAMS = 8


class _PyramidWorkspace(NamedTuple):
    level1: torch.Tensor
    level1_mask: torch.Tensor
    level2: torch.Tensor
    stats_max: torch.Tensor
    stats_sum: torch.Tensor
    state: torch.Tensor
    kept_idx: torch.Tensor
    kept_val: torch.Tensor
    fallback_tau: torch.Tensor
    fallback_eq_last_idx: torch.Tensor


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(is_capturing()) if callable(is_capturing) else False


def _current_stream_id(device: torch.device) -> int:
    if device.type != "npu":
        return 0
    npu = getattr(torch, "npu", None)
    if npu is None:
        return 0
    current_stream = getattr(npu, "current_stream", None)
    if not callable(current_stream):
        return 0
    stream = current_stream(device)
    return int(getattr(stream, "npu_stream", 0))


class _PyramidWorkspacePool:
    """Stream-scoped high-water single-slab scratch pool (NPUGraph-safe).

    Packs all scratch tensors into one 256-byte-aligned 1D ``uint8`` slab per
    ``(device, stream_id)`` so steady-state eager decoding performs zero
    per-step allocations while every sliced view stays contiguous and
    256-byte aligned (preserving Triton pointer-alignment specialization).

    Graph-capture safety invariant:
    - During ``torch.npu.is_current_stream_capturing()``, the pool is bypassed
      and a single fresh packed slab is allocated directly from the capturing
      graph's private pool. Captured graphs therefore never alias mutable eager
      slabs (preventing use-after-free if the eager slab later grows) and never
      leak graph-pool memory into eager execution.
    - Keying eager slabs by ``(device, stream_id)`` prevents cross-stream races.
    """

    _slabs: dict[tuple[torch.device, int], torch.Tensor] = {}

    @classmethod
    def acquire(
        cls,
        device: torch.device,
        rows: int,
        groups: int,
        supergroups: int,
    ) -> _PyramidWorkspace:
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
            ((rows, groups), torch.float32),
            ((rows, groups), torch.int32),
            ((rows, supergroups), torch.float32),
            ((rows, _MAX_SPLITS), torch.float32),
            ((rows, _MAX_SPLITS), torch.float32),
            ((rows,), torch.int32),
            ((rows, _TIER_K), torch.int32),
            ((rows, _TIER_K), torch.float32),
            ((rows,), torch.float32),
            ((rows,), torch.int32),
        )
        total_bytes = 0
        layout: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
        for shape, dtype in specs:
            nbytes = math.prod(shape) * dtype.itemsize
            layout.append((total_bytes, nbytes, shape, dtype))
            total_bytes += ((nbytes + _WORKSPACE_ALIGN_BYTES - 1) // _WORKSPACE_ALIGN_BYTES) * _WORKSPACE_ALIGN_BYTES

        if _is_stream_capturing(device):
            slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        else:
            key = (device, _current_stream_id(device))
            slab = cls._slabs.get(key)
            if slab is None or slab.shape[0] < total_bytes:
                cls._slabs.pop(key, None)
                del slab
                if len(cls._slabs) >= _MAX_CACHED_STREAMS:
                    cls._slabs.pop(next(iter(cls._slabs)))
                slab = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
                cls._slabs[key] = slab

        views = [slab[offset : offset + nbytes].view(dtype).reshape(shape) for offset, nbytes, shape, dtype in layout]
        return _PyramidWorkspace(
            views[0],
            views[1],
            views[2],
            views[3],
            views[4],
            views[5],
            views[6],
            views[7],
            views[8],
            views[9],
        )

    @classmethod
    def clear(cls) -> None:
        cls._slabs.clear()


def can_use_topk_topp_pyramid(
    logits: torch.Tensor,
    k: torch.Tensor | None = None,
    p: torch.Tensor | None = None,
) -> bool:
    """Return True if logits/k/p are eligible for the Ascend 3-level pyramid kernel."""
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.TRITON_TOPK_TOPP_PYRAMID):
        return False
    if not (
        logits.device.type == "npu"
        and logits.ndim == 2
        and logits.stride(-1) == 1
        and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and _MIN_VOCAB_SUPPORTED <= logits.shape[-1] <= _MAX_VOCAB_SUPPORTED
    ):
        return False
    rows = logits.shape[0]
    if k is not None and not (
        k.ndim == 1
        and k.shape[0] == rows
        and k.device == logits.device
        and k.is_contiguous()
        and k.dtype in (torch.int32, torch.int64)
    ):
        return False
    return p is None or (
        p.ndim == 1
        and p.shape[0] == rows
        and p.device == logits.device
        and p.is_contiguous()
        and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


def _compute_splits(rows: int, vocab: int) -> tuple[int, int]:
    init_device_properties_triton()
    num_cores = max(1, get_vectorcore_num())
    max_useful = max(1, triton.cdiv(vocab, _STREAM_BLOCK))
    splits = min(_MAX_SPLITS, max_useful, max(1, triton.cdiv(num_cores, max(1, rows))))
    chunk = triton.cdiv(triton.cdiv(vocab, splits), _STREAM_BLOCK) * _STREAM_BLOCK
    return splits, chunk


@triton.jit
def _f32_to_ordered_i64(x):
    """Map finite/inf FP32 to monotonically increasing int64 in [0, 0xFFFFFFFF]; map NaN to -inf."""
    x_clean = tl.where(x == x, x, -float("inf"))
    x_norm = tl.where(x_clean == 0.0, 0.0, x_clean)
    bits = x_norm.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    return tl.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits + 0x80000000)


@triton.jit
def _ordered_i64_to_f32(ord_val):
    bits = tl.where(ord_val >= 0x80000000, ord_val - 0x80000000, 0xFFFFFFFF - ord_val)
    return bits.to(tl.int32).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["stride", "vocab", "chunk", "groups", "supergroups", "splits"])
def _pyramid_stats_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    level1_ptr,
    level1_mask_ptr,
    level2_ptr,
    stats_max_ptr,
    stats_sum_ptr,
    stride,
    vocab,
    chunk,
    groups,
    supergroups,
    splits,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0
    if (k >= vocab) & (p >= 1.0):
        return

    row_ptr = logits_ptr + row * stride
    l1_row = level1_ptr + row * groups
    l1m_row = level1_mask_ptr + row * groups
    l2_row = level2_ptr + row * supergroups

    need_sum = (p < 1.0) & (k >= vocab)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, vocab)
    offs = tl.arange(0, BLOCK)
    g1_offs = tl.arange(0, BLOCK // 32)
    g2_offs = tl.arange(0, BLOCK // 512)
    zero_i32 = tl.zeros([BLOCK // 32], dtype=tl.int32)

    s_max = -float("inf")
    s_sum = 0.0
    for start in range(lo, hi, BLOCK):
        idx = start + offs
        x = tl.load(row_ptr + idx, mask=idx < vocab, other=-float("inf")).to(tl.float32)
        g1 = tl.max(tl.reshape(x, [BLOCK // 32, 32]), axis=1)
        g1_idx = start // 32 + g1_offs
        g1_mask = g1_idx < groups
        tl.store(l1_row + g1_idx, g1, mask=g1_mask)
        tl.store(l1m_row + g1_idx, zero_i32, mask=g1_mask)

        g2 = tl.max(tl.reshape(g1, [BLOCK // 512, 16]), axis=1)
        g2_idx = start // 512 + g2_offs
        tl.store(l2_row + g2_idx, g2, mask=g2_idx < supergroups)

        if need_sum:
            blk_max = tl.max(g2, axis=0)
            new_max = tl.maximum(s_max, blk_max)
            safe_new = tl.where(new_max == -float("inf"), 0.0, new_max)
            rescale = tl.where(s_max == -float("inf"), 0.0, tl.exp(s_max - safe_new))
            blk_exp = tl.where(x == -float("inf"), 0.0, tl.exp(x - safe_new))
            s_sum = s_sum * rescale + tl.sum(blk_exp, axis=0)
            s_max = new_max

    if need_sum:
        st_idx = row * MAX_SPLITS + split
        tl.store(stats_max_ptr + st_idx, s_max)
        tl.store(stats_sum_ptr + st_idx, s_sum)


@triton.jit(do_not_specialize=["stride", "vocab", "groups", "supergroups", "splits"])
def _select_fast_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    level1_ptr,
    level1_mask_ptr,
    level2_ptr,
    stats_max_ptr,
    stats_sum_ptr,
    state_ptr,
    kept_idx_ptr,
    kept_val_ptr,
    stride,
    vocab,
    groups,
    supergroups,
    splits,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    SUPERGROUPS_P2: tl.constexpr,
    TIER_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0

    if (k >= vocab) & (p >= 1.0):
        tl.store(state_ptr + row, -1)
        return

    k = tl.where(k < 1, 1, k)
    top_k_active = k < vocab
    if top_k_active & (k > TIER_K):
        tl.store(state_ptr + row, -2)
        return

    row_ptr = logits_ptr + row * stride
    l1_row = level1_ptr + row * groups
    l1m_row = level1_mask_ptr + row * groups
    l2_row = level2_ptr + row * supergroups
    kidx_row = kept_idx_ptr + row * TIER_K
    kval_row = kept_val_ptr + row * TIER_K

    # Load 512-elem level-2 supergroup maxima once into UB registers.
    sg_offs = tl.arange(0, SUPERGROUPS_P2)
    l2 = tl.load(l2_row + sg_offs, mask=sg_offs < supergroups, other=-float("inf"))
    offs16 = tl.arange(0, 16)
    offs32 = tl.arange(0, 32)

    top_p_only = (not top_k_active) & (p < 1.0)
    row_max = -float("inf")
    row_sum = 0.0
    if top_p_only:
        sp_offs = tl.arange(0, MAX_SPLITS)
        sp_mask = sp_offs < splits
        sm = tl.load(stats_max_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=-float("inf"))
        ss = tl.load(stats_sum_ptr + row * MAX_SPLITS + sp_offs, mask=sp_mask, other=0.0)
        row_max = tl.max(sm, axis=0)
        safe_rm = tl.where(row_max == -float("inf"), 0.0, row_max)
        row_sum = tl.sum(tl.where(sm == -float("inf"), 0.0, ss * tl.exp(sm - safe_rm)), axis=0)

    # Dynamic scf.for upper bound avoids BiShengIR scf.while tensor-iter crash and skips unused iters.
    loop_limit = tl.where(top_k_active, tl.minimum(k + 8, TIER_K), TIER_K)
    n_kept = 0
    done = 0
    last_val = float("inf")
    running_mass = 0.0
    target_mass = p * row_sum
    safe_rm_loop = tl.where(row_max == -float("inf"), 0.0, row_max)
    neg_inf_32 = tl.full([32], -float("inf"), dtype=tl.float32)

    for _ in range(0, loop_limit):
        if done == 0:
            sg_max = tl.max(l2, axis=0)
            if sg_max == -float("inf"):
                done = 2
            else:
                sg = tl.argmax(l2, axis=0)
                l1_base = sg * 16
                l1_idx = l1_base + offs16
                l1_16 = tl.load(l1_row + l1_idx, mask=l1_idx < groups, other=-float("inf"))
                g_local = tl.argmax(l1_16, axis=0)
                g = l1_base + g_local

                used = tl.load(l1m_row + g)
                raw_base = g * 32
                raw_idx = raw_base + offs32
                raw_32 = tl.load(row_ptr + raw_idx, mask=raw_idx < vocab, other=-float("inf")).to(tl.float32)
                avail_mask = ((used >> offs32) & 1) == 0
                raw_avail = tl.where(avail_mask, raw_32, neg_inf_32)

                t_local = tl.argmax(raw_avail, axis=0)
                tok_val = tl.max(raw_avail, axis=0)
                tok_idx = raw_base + t_local

                if top_k_active & (n_kept >= k) & (tok_val < last_val):
                    done = 1
                else:
                    tl.store(kidx_row + n_kept, tok_idx.to(tl.int32))
                    tl.store(kval_row + n_kept, tok_val)
                    last_val = tok_val
                    n_kept += 1

                    new_used = used | (1 << t_local)
                    tl.store(l1m_row + g, new_used)
                    raw_after = tl.where(offs32 == t_local, -float("inf"), raw_avail)
                    new_g_max = tl.max(raw_after, axis=0)
                    tl.store(l1_row + g, new_g_max)
                    l1_after = tl.where(offs16 == g_local, new_g_max, l1_16)
                    new_sg_max = tl.max(l1_after, axis=0)
                    l2 = tl.where(sg_offs == sg, new_sg_max, l2)

                    if top_p_only:
                        running_mass += tl.exp(tok_val - safe_rm_loop)
                        if (running_mass >= target_mass) | (p <= 0.0):
                            done = 1
                    elif top_k_active & (n_kept >= k):
                        if tl.max(l2, axis=0) < last_val:
                            done = 1

    if (done == 2) & ((top_k_active & (n_kept < k) & (p >= 1.0)) | (n_kept == 0)):
        tl.store(state_ptr + row, -1)
        return

    if top_p_only:
        if done == 0:
            tl.store(state_ptr + row, -2)
            return
        tl.store(state_ptr + row, n_kept)
        return

    if (done == 0) & (tl.max(l2, axis=0) == last_val):
        tl.store(state_ptr + row, -2)
        return

    if p < 1.0:
        slots = tl.arange(0, TIER_K)
        valid = slots < n_kept
        vals = tl.load(kval_row + slots, mask=valid, other=-float("inf"))
        max_v = tl.max(vals, axis=0)
        safe_mv = tl.where(max_v == -float("inf"), 0.0, max_v)
        exps = tl.where(valid, tl.exp(vals - safe_mv), 0.0)
        sum_e = tl.sum(exps, axis=0)
        probs = exps / tl.where(sum_e > 0.0, sum_e, 1.0)
        desc_excl = tl.cumsum(probs, axis=0) - probs
        keep = (slots == 0) | (valid & (desc_excl < p))
        n_kept = tl.sum(keep.to(tl.int32), axis=0)

    tl.store(state_ptr + row, n_kept)


@triton.jit(do_not_specialize=["stride", "vocab"])
def _fallback_radix_kernel(
    logits_ptr,
    k_ptr,
    p_ptr,
    state_ptr,
    fallback_tau_ptr,
    fallback_eq_last_idx_ptr,
    stride,
    vocab,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_LOG2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(state_ptr + row) != -2:
        return

    vocab_i32 = tl.full((), 0, dtype=tl.int32) + vocab
    k = tl.load(k_ptr + row).to(tl.int32) if HAS_K else vocab_i32
    p = tl.load(p_ptr + row).to(tl.float32) if HAS_P else 1.0
    k = tl.where(k < 1, 1, k)

    row_ptr = logits_ptr + row * stride
    offs = tl.arange(0, BLOCK)

    row_max = -float("inf")
    for start in range(0, vocab, BLOCK):
        idx = start + offs
        x = tl.load(row_ptr + idx, mask=idx < vocab, other=-float("inf")).to(tl.float32)
        x = tl.where(x == x, x, -float("inf"))
        row_max = tl.maximum(row_max, tl.max(x, axis=0))

    if row_max == -float("inf"):
        tl.store(fallback_tau_ptr + row, -float("inf"))
        tl.store(fallback_eq_last_idx_ptr + row, vocab_i32)
        return

    ord_k = tl.zeros((), dtype=tl.int64)
    if k < vocab_i32:
        lo = tl.zeros((), dtype=tl.int64)
        hi = tl.full((), 0xFFFFFFFF, dtype=tl.int64)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            cnt = 0
            for start in range(0, vocab, BLOCK):
                idx = start + offs
                mask = idx < vocab
                x = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
                ox = _f32_to_ordered_i64(x)
                cnt += tl.sum((mask & (ox >= mid)).to(tl.int32), axis=0)
            lo = tl.where(cnt >= k, mid, lo)
            hi = tl.where(cnt >= k, hi, mid - 1)
        ord_k = lo

    tau_k = _ordered_i64_to_f32(ord_k) if k < vocab_i32 else -float("inf")

    # Top-k-only rows preserve the inclusive tie rule (eq_last_idx = vocab_i32).
    tau_final = tau_k
    eq_last_idx = vocab_i32
    if p < 1.0:
        sum_exp = 0.0
        for start in range(0, vocab, BLOCK):
            idx = start + offs
            mask = idx < vocab
            x = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
            keep_k = mask & (x >= tau_k) & (x > -float("inf"))
            sum_exp += tl.sum(tl.where(keep_k, tl.exp(x - row_max), 0.0), axis=0)

        target_mass = p * sum_exp
        lo = ord_k
        hi = _f32_to_ordered_i64(row_max)
        for _ in range(32):
            mid = (lo + hi + 1) >> 1
            mass_ge = 0.0
            for start in range(0, vocab, BLOCK):
                idx = start + offs
                mask = idx < vocab
                x = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
                ox = _f32_to_ordered_i64(x)
                in_set = mask & (ox >= mid) & (x > -float("inf"))
                mass_ge += tl.sum(tl.where(in_set, tl.exp(x - row_max), 0.0), axis=0)
            lo = tl.where(mass_ge >= target_mass, mid, lo)
            hi = tl.where(mass_ge >= target_mass, hi, mid - 1)
        tau_final = _ordered_i64_to_f32(lo)

        # Compute exact quota for tokens tied at tau_final so top-p rows match
        # the sort-and-cumulative-mass cutoff in deterministic ascending index order.
        gt_count = tl.zeros((), dtype=tl.int32)
        gt_mass = 0.0
        eq_count = tl.zeros((), dtype=tl.int32)
        for start in range(0, vocab, BLOCK):
            idx = start + offs
            mask = idx < vocab
            x = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
            is_gt = mask & (x > tau_final) & (x > -float("inf"))
            is_eq = mask & (x == tau_final) & (x > -float("inf"))
            gt_count += tl.sum(is_gt.to(tl.int32), axis=0)
            gt_mass += tl.sum(tl.where(is_gt, tl.exp(x - row_max), 0.0), axis=0)
            eq_count += tl.sum(is_eq.to(tl.int32), axis=0)

        tau_weight = tl.where(tau_final > -float("inf"), tl.exp(tau_final - row_max), 0.0)
        rem_mass = target_mass - gt_mass
        safe_tw = tl.where(tau_weight > 0.0, tau_weight, 1.0)
        raw_ratio = tl.where((tau_weight > 0.0) & (rem_mass > 0.0), rem_mass / safe_tw, 0.0)
        clamped_ratio = tl.minimum(raw_ratio, eq_count.to(tl.float32))
        q_floor = clamped_ratio.to(tl.int32)
        eq_keep_quota = q_floor + (q_floor.to(tl.float32) < clamped_ratio).to(tl.int32)
        min_keep = tl.where(gt_count == 0, 1, 0)
        eq_keep_quota = tl.minimum(tl.maximum(eq_keep_quota, min_keep), eq_count)

        if eq_keep_quota <= 0:
            eq_last_idx = tl.full((), -1, dtype=tl.int32)
        elif eq_keep_quota < eq_count:
            # Locate the eq_keep_quota-th occurrence of x == tau_final in ascending
            # index order (matching _select_fast_kernel) without tl.cumsum or atomics.
            seen_eq = tl.zeros((), dtype=tl.int32)
            found_idx = tl.full((), -1, dtype=tl.int32)
            for start in range(0, vocab, BLOCK):
                if found_idx < 0:
                    idx = start + offs
                    mask = idx < vocab
                    x = tl.load(row_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
                    is_eq = mask & (x == tau_final) & (x > -float("inf"))
                    blk_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                    if seen_eq + blk_eq >= eq_keep_quota:
                        need_in_blk = eq_keep_quota - seen_eq
                        b_lo = tl.zeros((), dtype=tl.int32)
                        b_hi = tl.full((), BLOCK - 1, dtype=tl.int32)
                        for _ in range(BLOCK_LOG2):
                            b_mid = (b_lo + b_hi) >> 1
                            cnt_le = tl.sum((is_eq & (offs <= b_mid)).to(tl.int32), axis=0)
                            b_hi = tl.where(cnt_le >= need_in_blk, b_mid, b_hi)
                            b_lo = tl.where(cnt_le >= need_in_blk, b_lo, b_mid + 1)
                        found_idx = (start + b_lo).to(tl.int32)
                    seen_eq += blk_eq
            eq_last_idx = found_idx

    tl.store(fallback_tau_ptr + row, tau_final)
    tl.store(fallback_eq_last_idx_ptr + row, eq_last_idx)


@triton.jit(do_not_specialize=["stride", "vocab", "chunk"])
def _apply_mask_scatter_kernel(
    logits_ptr,
    state_ptr,
    kept_idx_ptr,
    kept_val_ptr,
    fallback_tau_ptr,
    fallback_eq_last_idx_ptr,
    stride,
    vocab,
    chunk,
    mask_value,
    TIER_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    st = tl.load(state_ptr + row)
    if st == -1:
        return

    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, vocab)
    row_ptr = logits_ptr + row * stride
    offs = tl.arange(0, BLOCK)
    mv_vec = tl.full([BLOCK], mask_value, dtype=tl.float32).to(logits_ptr.dtype.element_ty)

    if st >= 0:
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            tl.store(row_ptr + idx, mv_vec, mask=idx < hi)

        slots = tl.arange(0, TIER_K)
        kidx_row = kept_idx_ptr + row * TIER_K
        kval_row = kept_val_ptr + row * TIER_K
        # Use other=0 (never -1) so row_ptr + idx_k never forms an OOB pointer on row 0.
        idx_k = tl.load(kidx_row + slots, mask=slots < st, other=0)
        val_k = tl.load(kval_row + slots, mask=slots < st, other=mask_value).to(logits_ptr.dtype.element_ty)
        in_split = (slots < st) & (idx_k >= lo) & (idx_k < hi)
        tl.store(row_ptr + idx_k, val_k, mask=in_split)
    else:
        tau = tl.load(fallback_tau_ptr + row)
        eq_last_idx = tl.load(fallback_eq_last_idx_ptr + row)
        for start in range(lo, hi, BLOCK):
            idx = start + offs
            m = idx < hi
            x = tl.load(row_ptr + idx, mask=m, other=-float("inf"))
            xf = x.to(tl.float32)
            keep = (xf == xf) & ((xf > tau) | ((xf == tau) & (idx <= eq_last_idx)))
            out = tl.where(keep, x, mv_vec)
            tl.store(row_ptr + idx, out, mask=m)


def apply_top_k_top_p_triton_ascend(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    """In-place exact top-k and/or top-p masking on Ascend NPU via zero-sort pyramid Triton."""
    if k is None and p is None:
        return logits
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, V], got shape {tuple(logits.shape)}")
    rows, vocab = logits.shape
    if rows == 0 or vocab == 0:
        return logits
    if not logits.is_contiguous() and logits.stride(1) != 1:
        logits = logits.contiguous()

    device = logits.device
    splits, chunk = _compute_splits(rows, vocab)
    groups = triton.cdiv(vocab, _LEVEL1_GROUP)
    supergroups = triton.cdiv(vocab, _LEVEL2_GROUP)
    # 512 covers vocab up to 262,144 (Qwen4 248,320, Qwen3 151,936, DeepSeek 129,280) with one variant.
    supergroups_p2 = max(512, triton.next_power_of_2(supergroups))

    ws = _PyramidWorkspacePool.acquire(device, rows, groups, supergroups)

    # Reuse already-allocated matching-dtype buffers as unused pointers when k/p is None
    # to avoid extra allocations and keep JIT pointer signatures invariant.
    k_arg = ws.state if k is None else k
    p_arg = ws.fallback_tau if p is None else p
    has_k = k is not None
    has_p = p is not None

    _pyramid_stats_kernel[(rows, splits)](
        logits,
        k_arg,
        p_arg,
        ws.level1,
        ws.level1_mask,
        ws.level2,
        ws.stats_max,
        ws.stats_sum,
        logits.stride(0),
        vocab,
        chunk,
        groups,
        supergroups,
        splits,
        HAS_K=has_k,
        HAS_P=has_p,
        MAX_SPLITS=_MAX_SPLITS,
        BLOCK=_STREAM_BLOCK,
    )
    _select_fast_kernel[(rows,)](
        logits,
        k_arg,
        p_arg,
        ws.level1,
        ws.level1_mask,
        ws.level2,
        ws.stats_max,
        ws.stats_sum,
        ws.state,
        ws.kept_idx,
        ws.kept_val,
        logits.stride(0),
        vocab,
        groups,
        supergroups,
        splits,
        HAS_K=has_k,
        HAS_P=has_p,
        MAX_SPLITS=_MAX_SPLITS,
        SUPERGROUPS_P2=supergroups_p2,
        TIER_K=_TIER_K,
    )
    _fallback_radix_kernel[(rows,)](
        logits,
        k_arg,
        p_arg,
        ws.state,
        ws.fallback_tau,
        ws.fallback_eq_last_idx,
        logits.stride(0),
        vocab,
        HAS_K=has_k,
        HAS_P=has_p,
        BLOCK=_FALLBACK_BLOCK,
        BLOCK_LOG2=_FALLBACK_BLOCK_LOG2,
    )
    _apply_mask_scatter_kernel[(rows, splits)](
        logits,
        ws.state,
        ws.kept_idx,
        ws.kept_val,
        ws.fallback_tau,
        ws.fallback_eq_last_idx,
        logits.stride(0),
        vocab,
        chunk,
        float(mask_value),
        TIER_K=_TIER_K,
        BLOCK=_STREAM_BLOCK,
    )
    return logits
