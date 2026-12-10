from typing import Any

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.models.step5.sparse_attention import AscendStep5CSATailRing, AscendStep5SparseSummaryCacheLayer


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Ascend KV cache layer binding for vLLM (#53781).

    Upstream ``init_kv_cache`` routes binding through ``bind_kv_cache_to_layers``,
    which calls each layer's ``bind_kv_cache`` with the standardized single-tensor
    layout (vLLM #51718). Ascend materializes per-layer ``(k, v)`` tuples and
    Mamba state lists/tuples directly. Known unpackers and opted-in layers
    take precedence over backend implementations. Both layers and backends
    opt in via ``binds_materialized_kv_cache`` because upstream hooks may
    require a single tensor.
    """
    unpacking_layers = (DeepseekV41CacheLayer, AscendStep5CSATailRing, AscendStep5SparseSummaryCacheLayer)
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        impl = getattr(layer, "impl", None)
        if isinstance(layer, unpacking_layers) or getattr(layer, "binds_materialized_kv_cache", False) is True:
            layer.bind_kv_cache(kv_cache)
        elif impl is not None and getattr(impl, "binds_materialized_kv_cache", False) is True:
            impl.bind_kv_cache(layer, kv_cache)
        else:
            layer.kv_cache = kv_cache
