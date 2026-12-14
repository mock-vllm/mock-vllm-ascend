# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import functools
from inspect import Signature, signature
from typing import Any

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from vllm_ascend.utils import vllm_version_is

_BACKEND_ATTR = "_vllm_ascend_structured_output_backend"
_ORIGINAL_VALIDATE_ATTR = "_vllm_ascend_original_validate_structured_outputs"
_ORIGINAL_XGRAMMAR_COMPILE_JSON_ATTR = "_vllm_ascend_original_xgrammar_compile_json_schema"


def _raise_mixed_backend(initialized_backend: str, request_backend: str) -> None:
    raise VLLMValidationError(
        "V1 structured outputs only supports one backend per engine. "
        f"The engine is already using '{initialized_backend}', but "
        f"this request resolved to '{request_backend}'. Configure "
        "`structured_outputs_config.backend` explicitly or use schemas "
        "supported by the initialized backend."
    )


def _sampling_params_backend(sampling_params: SamplingParams) -> str | None:
    structured_outputs = getattr(sampling_params, "structured_outputs", None)
    backend = getattr(structured_outputs, "_backend", None)
    return backend if isinstance(backend, str) else None


def _structured_outputs_config_from_call(
    validate_signature: Signature,
    sampling_params: SamplingParams,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    bound_arguments = validate_signature.bind_partial(
        sampling_params,
        *args,
        **kwargs,
    )
    return bound_arguments.arguments.get("structured_outputs_config")


def _patch_sampling_params_validation() -> None:
    original_validate = SamplingParams._validate_structured_outputs
    validate_signature = signature(original_validate)
    setattr(SamplingParams, _ORIGINAL_VALIDATE_ATTR, original_validate)

    def _validate_structured_outputs(
        self: SamplingParams,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        result = original_validate(self, *args, **kwargs)
        structured_outputs_config = _structured_outputs_config_from_call(
            validate_signature,
            self,
            args,
            kwargs,
        )
        request_backend = _sampling_params_backend(self)
        if structured_outputs_config is None or request_backend is None:
            return result

        initialized_backend = getattr(structured_outputs_config, _BACKEND_ATTR, None)
        if initialized_backend is not None and request_backend != initialized_backend:
            _raise_mixed_backend(initialized_backend, request_backend)

        setattr(structured_outputs_config, _BACKEND_ATTR, request_backend)
        return result

    SamplingParams._validate_structured_outputs = _validate_structured_outputs


def _patch_xgrammar_disable_any_whitespace() -> None:
    """Ignore xgrammar's ``separators`` argument on both supported vLLM lanes.

    vLLM #58067 passes ``separators=(",", ":")`` to
    ``GrammarCompiler.compile_json_schema`` when
    ``disable_any_whitespace`` is set. The xgrammar releases shipped with
    Ascend (0.2.7/0.2.8) mishandle it: the resulting grammar lets small models
    loop on ``","`` until ``max_tokens`` and emit truncated, invalid JSON
    (e.g. ``test_guided_decoding.py::test_guided_json_completion_xgrammar``).
    Force the legacy grammar on both supported lanes until
    xgrammar >= 0.2.9 is pinned.
    """
    try:
        from xgrammar import GrammarCompiler
    except ImportError:
        return

    if getattr(GrammarCompiler, _ORIGINAL_XGRAMMAR_COMPILE_JSON_ATTR, None) is not None:
        return

    original_compile_json_schema = GrammarCompiler.compile_json_schema
    setattr(
        GrammarCompiler,
        _ORIGINAL_XGRAMMAR_COMPILE_JSON_ATTR,
        original_compile_json_schema,
    )

    @functools.wraps(original_compile_json_schema)
    def compile_json_schema(self: Any, schema: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs["separators"] = None
        return original_compile_json_schema(self, schema, *args, **kwargs)

    GrammarCompiler.compile_json_schema = compile_json_schema


# vLLM v0.34.0 already validates backend consistency in
# StructuredOutputManager.grammar_init (#49625), but still needs the frontend
# SamplingParams guard so offline LLM.generate() raises VLLMValidationError
# before registering the request in OutputProcessor.
# vLLM main routes each request to its own backend after #67335.
if vllm_version_is("0.34.0"):
    _patch_sampling_params_validation()

# vLLM #58067 is present in all supported vLLM versions.
_patch_xgrammar_disable_any_whitespace()
