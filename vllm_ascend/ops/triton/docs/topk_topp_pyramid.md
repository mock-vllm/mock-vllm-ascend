# topk_topp_pyramid

## Description

- **Function**: In-place exact top-k and/or top-p (nucleus) logit masking on Ascend NPU for large-vocabulary decoding (`V = 4,096..1,048,576`, including `V = 248,320` Qwen4, `V = 151,936` Qwen3, and `V = 129,280` DeepSeek vocabularies) with native arbitrary `mask_value` support and zero host synchronization.
- **Formula**:
  For each row $b \in [0, B)$ with effective $k_b = \max(1, k[b])$ (or $V$ when `k is None`) and $p_b = p[b]$ (or $1.0$ when `p is None`):
  1. **Top-k**: keep every token whose logit is $\ge$ the $k_b$-th largest value in row $b$ (ties at the boundary are kept identically to `apply_top_k_top_p_pytorch`).
  2. **Top-p**: compute FP32 softmax probabilities over the tokens surviving top-k, sort descending, and keep the smallest prefix whose exclusive cumulative probability is $< p_b$ (always keeping at least the top-1 token).
  3. **Masking**: replace every filtered-out position with `mask_value` while leaving every kept position untouched (preserving legitimate kept `-inf` logits).
- **Algorithm flow** (non-cooperative 4-launch 1D-DMA pipeline, safe for ACLGraph/NPUGraph capture):
  1. `_pyramid_stats_kernel` (`grid=(B, splits)`): streams contiguous 1D `BLOCK=4096` slices across all AIV cores to build a 2-level max pyramid (`level1` per 32 tokens, `level2` per 512 tokens), zeros per-group 32-bit popped bitmasks, and accumulates online FP32 softmax `(max, sum)` for top-p-only rows.
  2. `_select_fast_kernel` (`grid=(B,)`): loads the `level2` supergroup maxima once into UB registers (`SUPERGROUPS_P2=512` covers up to `V=262,144` in 2 KiB) and lazily pops exact global maxima using a dynamic-bound `scf.for` loop without any `tl.sort`. Rows with `k <= 128` (and top-p-only rows whose nucleus resolves within 128 tokens) complete entirely in this fast tier.
  3. `_fallback_radix_kernel` (`grid=(B,)`): immediate 1-cycle no-op for rows resolved in fast tier; resolves `k > 128` or flat wide-nucleus top-p rows on-device via exact 32-step IEEE-754 order-preserving `int64` binary search without CPU sync. For top-p fallback rows, computes the exact tie quota at `fallback_tau` and locates the deterministic ascending-index boundary `fallback_eq_last_idx` (matching `_select_fast_kernel` and `apply_top_k_top_p_pytorch`); for top-k-only rows, sets `fallback_eq_last_idx = vocab` to preserve the inclusive tie rule.
  4. `_apply_mask_scatter_kernel` (`grid=(B, splits)`): for fast-tier rows, fills `mask_value` write-only across disjoint split ranges `[lo, hi)` (zero HBM reads of `logits`) and scatters the `<= 128` kept `(index, value)` pairs back; for fallback rows, masks against the exact device predicate `(x > fallback_tau) | ((x == fallback_tau) & (idx <= fallback_eq_last_idx))`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input/Output | 2D logit tensor `[B, V]` modified in place with `mask_value` at filtered positions. | `float32`, `bfloat16`, `float16` | `ND` (unit inner stride) |
| `k` | Input | Optional 1D per-row top-k tensor `[B]`, or `None` to disable top-k. Values `>= V` disable top-k on that row; values `< 1` clamp to `1`. | `int32`, `int64`, or `None` | `ND` |
| `p` | Input | Optional 1D per-row top-p tensor `[B]`, or `None` to disable top-p. Values `>= 1.0` disable top-p on that row. | `float32`, `bfloat16`, `float16`, or `None` | `ND` |
| `mask_value` | Attribute | Scalar fill value written to filtered-out positions (default `-inf`). | `float` | Scalar |

## Constraints

- `logits` must be a 2D NPU tensor with `logits.dtype in (float32, bfloat16, float16)` and `4096 <= V <= 1048576` (smaller vocabularies or unsupported devices/dtypes transparently fall back via `vllm_ascend.worker.v2.sample.apply_top_k_top_p`).
- Inner stride `logits.stride(1)` must be `1` (the wrapper materializes a contiguous copy if `stride(1) != 1`).
- Runtime arguments `stride`, `vocab`, `chunk`, `groups`, `supergroups`, and `splits` are marked `do_not_specialize`, and `SUPERGROUPS_P2` is floored at `512` (`V <= 262,144`), ensuring zero serving-time Triton recompilations across dynamic batch sizes `B`.
- Fully compatible with ACLGraph / NPUGraph capture and replay (zero `.item()`, zero host-device sync). In eager execution, scratch buffers are packed into one 256-byte-aligned 1D `uint8` high-water slab cached per `(device, stream_id)` for zero per-step steady-state allocations; during `torch.npu.is_current_stream_capturing()`, caching is bypassed so each captured graph allocates an isolated packed slab from its own capture pool.

## Origin and Differences

- **Origin**: Developed from scratch for Ascend NPU as a drop-in backend for `vllm_ascend.worker.v2.sample.apply_top_k_top_p` (overriding upstream `vllm.v1.sample.ops.topk_topp_triton.apply_top_k_top_p_triton`).
- **Differences**:
    - Upstream `vllm/v1/sample/ops/topk_topp_triton.py` relies on cooperative grid barriers, `tl.float64`, and histogram primitives that are unsupported or inefficient on Ascend NPU; this operator uses a non-cooperative 4-launch 1D-DMA pyramid with zero `tl.sort`.
    - Unlike `torch_npu.npu_top_k_top_p` (`aclnnApplyTopKTopP`), this operator avoids full-vocabulary sorting on large vocabularies (`V = 248,320`), natively supports custom `mask_value != -inf` without falling back to PyTorch full-vocab sorting, and accepts both `int32` and `int64` `k` tensors.

## Test Cases

> [!NOTE]
> **Test Case Instructions**
>
> - Single-operator accuracy test cases are placed under `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_topk_topp_pyramid.py`.
> - CPU dispatch and fallback boundary tests are placed under `tests/ut/worker/v2/test_apply_top_k_top_p.py`.
> - Uses production large-vocabulary shapes (`V = 248,320`, `V = 151,936`, `V = 32,000`, `V = 4,096`, `B = 1..64`, `k = 20 / 50 / 200`, `p = 0.5 / 0.95`, mixed rows, equal-logit top-p fallback tie quotas, top-k-only inclusive ties, `mask_value != -inf`, and all-`-inf` rows) with bit-exact / kept-multiset comparison against `apply_top_k_top_p_pytorch`, workspace reuse / capture isolation, and NPUGraph + zero serving recompilation checks.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_topk_topp_pyramid.py
pytest -sv tests/ut/worker/v2/test_apply_top_k_top_p.py
```
