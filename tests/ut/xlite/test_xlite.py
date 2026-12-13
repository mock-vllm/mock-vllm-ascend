# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA adapter sparse-C8 contract checks (masks, packed-cache split, cache tuples).

The real sources import `torch_npu`/`xlite._C`, which CPU CI cannot load, so the
methods under test are AST-extracted and executed against stubs.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend" / "xlite" / "xlite.py"

_INDEXER_CACHE_TAG = ".indexer."
_DUMMY_TENSOR = torch.empty(0, dtype=torch.bfloat16)


def _as_cache_tuple(cache):
    return tuple(cache) if isinstance(cache, (list, tuple)) else (cache,)


def ast_method(owner: str, name: str, **extra):
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == owner)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    fn.returns = None
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    scope = {"torch": torch, "_INDEXER_CACHE_TAG": _INDEXER_CACHE_TAG, "_DUMMY_TENSOR": _DUMMY_TENSOR, **extra}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope[name]


def adapter(n_layers=3, kv_lora_rank=512, rope_head_dim=64, index_head_dim=128, **xcfg):
    config = SimpleNamespace(
        n_layers=n_layers,
        kv_lora_rank=kv_lora_rank,
        rope_head_dim=rope_head_dim,
        index_head_dim=index_head_dim,
        index_full_mask=[True] * n_layers,
        **xcfg,
    )
    adp = SimpleNamespace(xlite_config=config, dtype=torch.bfloat16)
    adp._split_packed_sfa_cache = lambda packed: ast_method("DeepseekV32XliteModel", "_split_packed_sfa_cache")(
        adp, packed
    )
    return adp


def c8_masks_adapter(n_layers, li_layers, enable_sfa, cache_dtype="int8", indexer_dtype="int8"):
    adp = SimpleNamespace(
        xlite_config=SimpleNamespace(n_layers=n_layers, index_full_mask=[True] * n_layers),
        vllm_config=SimpleNamespace(
            attention_config=SimpleNamespace(indexer_kv_dtype=indexer_dtype, hisparse_config=None),
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        ),
    )
    adp._get_layers_and_model_prefix = lambda: ([], "")
    ascend_config = SimpleNamespace(
        is_sparse_li_c8_layer=lambda name: any(f"layers.{i}." in name for i in li_layers),
        enable_sparse_sfa_c8=enable_sfa,
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    return adp, ascend_config


# ---- _build_c8_masks ----------------------------------------------------------------------


def test_build_c8_masks_derives_per_layer_masks():
    adp, ascend_config = c8_masks_adapter(n_layers=3, li_layers={1}, enable_sfa=True)
    ast_method("DeepseekV32XliteModel", "_build_c8_masks", get_ascend_config=lambda: ascend_config)(adp)
    assert adp.xlite_config.index_c8_mask == [False, True, False]
    assert adp.xlite_config.sfa_c8_mask == [True, True, True]


def test_build_c8_masks_empty_when_disabled():
    adp, ascend_config = c8_masks_adapter(n_layers=2, li_layers=set(), enable_sfa=False)
    ast_method("DeepseekV32XliteModel", "_build_c8_masks", get_ascend_config=lambda: ascend_config)(adp)
    assert not hasattr(adp.xlite_config, "index_c8_mask")
    assert not hasattr(adp.xlite_config, "sfa_c8_mask")


@pytest.mark.parametrize(("cache_dtype", "indexer_dtype"), [("fp8", "int8"), ("int8", "fp8")])
def test_build_c8_masks_rejects_fp8(cache_dtype, indexer_dtype):
    adp, ascend_config = c8_masks_adapter(
        n_layers=2, li_layers={0}, enable_sfa=True, cache_dtype=cache_dtype, indexer_dtype=indexer_dtype
    )
    with pytest.raises(ValueError, match="int8"):
        ast_method("DeepseekV32XliteModel", "_build_c8_masks", get_ascend_config=lambda: ascend_config)(adp)


def test_build_c8_masks_rejects_li_c8_on_shared_layers():
    adp, ascend_config = c8_masks_adapter(n_layers=2, li_layers={1}, enable_sfa=False)
    adp.xlite_config.index_full_mask = [True, False]
    with pytest.raises(ValueError, match="full-indexer"):
        ast_method("DeepseekV32XliteModel", "_build_c8_masks", get_ascend_config=lambda: ascend_config)(adp)


# ---- _split_packed_sfa_cache ---------------------------------------------------------------


def test_split_packed_sfa_cache_views():
    adp = adapter()
    packed = torch.zeros(2, 1, 1, 656, dtype=torch.int8)
    knope, pe, k_scale = ast_method("DeepseekV32XliteModel", "_split_packed_sfa_cache")(adp, packed)
    assert knope.shape == (2, 1, 1, 512) and knope.dtype == torch.int8
    assert pe.shape == (2, 1, 1, 64) and pe.dtype == torch.bfloat16
    assert k_scale.shape == (2, 1, 1, 4) and k_scale.dtype == torch.float32
    # Zero-copy: every plane aliases the packed storage at its row offset.
    assert knope.data_ptr() == packed.data_ptr()
    assert pe.data_ptr() == packed.data_ptr() + 512
    assert k_scale.data_ptr() == packed.data_ptr() + 640


def test_split_packed_sfa_cache_nope():
    adp = adapter(rope_head_dim=0)
    packed = torch.zeros(1, 1, 1, 528, dtype=torch.int8)
    _, pe, k_scale = ast_method("DeepseekV32XliteModel", "_split_packed_sfa_cache")(adp, packed)
    assert pe.shape[-1] == 0 and pe.dtype == torch.bfloat16
    assert k_scale.shape == (1, 1, 1, 4)


# ---- extract_kv_cache ---------------------------------------------------------------------


def packed_attn_cache():
    return torch.zeros(4, 128, 1, 656, dtype=torch.int8)


def extract(adp, layer_caches):
    kv_caches = {i: dict(entries) for i, entries in enumerate(layer_caches)}
    return ast_method("DeepseekV32XliteModel", "extract_kv_cache", as_cache_tuple=_as_cache_tuple)(adp, kv_caches)


def test_extract_kv_cache_without_c8():
    adp = adapter(n_layers=1)
    knope, pe, index = torch.zeros(4, 128, 1, 512), torch.zeros(4, 128, 1, 64), torch.zeros(4, 128, 1, 128)
    (result,) = extract(
        adp,
        [{"model.layers.0.self_attn.k_cache": (knope, pe), "model.layers.0.self_attn.indexer.k_cache": index}],
    )
    assert result == (knope, pe, index)


def test_extract_kv_cache_li_c8_only():
    adp = adapter(n_layers=1, index_c8_mask=[True])
    main = torch.zeros(4, 128, 1, 512)
    index = torch.zeros(4, 128, 1, 128, dtype=torch.int8)
    scale = torch.zeros(4, 128, 1, 1, dtype=torch.float16)
    (result,) = extract(
        adp, [{"model.layers.0.self_attn.k_cache": main, "model.layers.0.self_attn.indexer.k_cache": (index, scale)}]
    )
    assert result == (main, index, scale)


def test_extract_kv_cache_sfa_c8_only():
    adp = adapter(n_layers=1, sfa_c8_mask=[True])
    packed, index = packed_attn_cache(), torch.zeros(4, 128, 1, 128)
    (result,) = extract(
        adp, [{"model.layers.0.self_attn.k_cache": packed, "model.layers.0.self_attn.indexer.k_cache": index}]
    )
    knope, pe, index_plane, li_slot, k_scale = result
    assert knope.dtype == torch.int8 and pe.dtype == torch.bfloat16 and k_scale.dtype == torch.float32
    assert li_slot is _DUMMY_TENSOR and index_plane is index
    assert knope.data_ptr() == packed.data_ptr() and k_scale.data_ptr() == packed.data_ptr() + 640


def test_extract_kv_cache_sfa_and_li_c8():
    adp = adapter(n_layers=1, index_c8_mask=[True], sfa_c8_mask=[True])
    packed = packed_attn_cache()
    index = torch.zeros(4, 128, 1, 128, dtype=torch.int8)
    scale = torch.zeros(4, 128, 1, 1, dtype=torch.float16)
    (result,) = extract(
        adp, [{"model.layers.0.self_attn.k_cache": packed, "model.layers.0.self_attn.indexer.k_cache": (index, scale)}]
    )
    assert [t.dtype for t in result] == [torch.int8, torch.bfloat16, torch.int8, torch.float16, torch.float32]
    assert result[2] is index and result[3] is scale
    assert result[4].data_ptr() == packed.data_ptr() + 640


def test_extract_kv_cache_shared_layer_under_sfa_c8():
    adp = adapter(n_layers=2, sfa_c8_mask=[True, True])
    adp.xlite_config.index_full_mask = [True, False]
    packed, index = packed_attn_cache(), torch.zeros(4, 128, 1, 128)
    result = extract(
        adp,
        [
            {"model.layers.0.self_attn.k_cache": packed, "model.layers.0.self_attn.indexer.k_cache": index},
            {"model.layers.1.self_attn.k_cache": packed},
        ],
    )
    assert len(result[1]) == 5
    assert result[1][2] is _DUMMY_TENSOR and result[1][3] is _DUMMY_TENSOR
    assert result[1][4].dtype == torch.float32


def test_extract_kv_cache_missing_entries_raise():
    adp = adapter()
    with pytest.raises(ValueError, match="no attention cache"):
        extract(adp, [{}])
    with pytest.raises(ValueError, match="no index_k_cache"):
        extract(adp, [{"model.layers.0.self_attn.k_cache": torch.zeros(4, 128, 1, 512)}])
