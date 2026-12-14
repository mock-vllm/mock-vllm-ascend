# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend capabilities of speculative target and draft model pairs."""

from vllm.config import SpeculativeConfig

# Use the architectures resolved by vLLM. Different draft implementations can
# share a target architecture and speculation method.
_IN_GRAPH_DRAFT_TILING = frozenset({("eagle3", "Qwen3ForCausalLM", "LlamaForCausalLMEagle3")})


def supports_in_graph_draft_tiling(spec: SpeculativeConfig | None) -> bool:
    if spec is None or spec.target_model_config is None or spec.draft_model_config is None:
        return False
    pair = (spec.method, spec.target_model_config.architecture, spec.draft_model_config.architecture)
    return pair in _IN_GRAPH_DRAFT_TILING
