# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output import backend_guidance, backend_xgrammar

from vllm_ascend.patch.platform import patch_structured_output
from vllm_ascend.utils import vllm_version_is

MODEL_CONFIG = SimpleNamespace(is_diffusion=False)


def allow_guidance_tokenizer(monkeypatch) -> None:
    """Accept the dummy tokenizer for the guidance backend.

    Both supported vLLM lanes gate the guidance backend on
    ``GuidanceBackend.is_tokenizer_supported``. The tests pass
    ``tokenizer=object()``, so make the backend accept it.
    """
    monkeypatch.setattr(
        backend_guidance.GuidanceBackend,
        "is_tokenizer_supported",
        staticmethod(lambda tokenizer: True),
    )


def validate_structured_outputs(params, config):
    params._validate_structured_outputs(MODEL_CONFIG, config, tokenizer=object())


def test_sampling_params_auto_selects_structured_output_backends(monkeypatch):
    allow_guidance_tokenizer(monkeypatch)

    def fake_validate_xgrammar(sampling_params):
        schema = sampling_params.structured_outputs.json
        if schema.get("force_guidance"):
            raise VLLMValidationError("xgrammar unsupported")

    monkeypatch.setattr(
        backend_xgrammar,
        "validate_xgrammar_grammar",
        fake_validate_xgrammar,
    )
    monkeypatch.setattr(
        backend_guidance,
        "has_guidance_unsupported_json_features",
        lambda schema: False,
    )
    monkeypatch.setattr(
        backend_guidance,
        "validate_guidance_grammar",
        lambda sampling_params, tokenizer=None: None,
    )

    config = StructuredOutputsConfig(backend="auto")
    xgrammar_params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"type": "object"}))
    validate_structured_outputs(xgrammar_params, config)

    assert xgrammar_params.structured_outputs._backend == "xgrammar"

    guidance_params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"force_guidance": True}))
    if vllm_version_is("0.34.0"):
        assert getattr(config, patch_structured_output._BACKEND_ATTR) == "xgrammar"
        with pytest.raises(VLLMValidationError, match="already using 'xgrammar'.*'guidance'"):
            validate_structured_outputs(guidance_params, config)
    else:
        validate_structured_outputs(guidance_params, config)
        assert guidance_params.structured_outputs._backend == "guidance"
        assert not hasattr(config, patch_structured_output._BACKEND_ATTR)


def test_sampling_params_allows_consistent_guidance_backend(monkeypatch):
    allow_guidance_tokenizer(monkeypatch)
    monkeypatch.setattr(
        backend_guidance,
        "has_guidance_unsupported_json_features",
        lambda schema: False,
    )
    monkeypatch.setattr(
        backend_guidance,
        "validate_guidance_grammar",
        lambda sampling_params, tokenizer=None: None,
    )

    config = StructuredOutputsConfig(backend="guidance")
    for _ in range(2):
        params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"type": "array"}))
        validate_structured_outputs(params, config)

        assert params.structured_outputs._backend == "guidance"
        if vllm_version_is("0.34.0"):
            assert getattr(config, patch_structured_output._BACKEND_ATTR) == "guidance"
        else:
            assert not hasattr(config, patch_structured_output._BACKEND_ATTR)


def test_failed_first_validation_does_not_lock_config(monkeypatch):
    allow_guidance_tokenizer(monkeypatch)
    monkeypatch.setattr(
        backend_xgrammar,
        "validate_xgrammar_grammar",
        lambda sampling_params: (_ for _ in ()).throw(VLLMValidationError("xgrammar error")),
    )
    monkeypatch.setattr(
        backend_guidance,
        "has_guidance_unsupported_json_features",
        lambda schema: False,
    )
    monkeypatch.setattr(
        backend_guidance,
        "validate_guidance_grammar",
        lambda sampling_params, tokenizer=None: (_ for _ in ()).throw(VLLMValidationError("guidance error")),
    )

    config = StructuredOutputsConfig(backend="auto")
    params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"force_guidance": True}))
    with pytest.raises(VLLMValidationError, match="guidance error"):
        validate_structured_outputs(params, config)

    assert not hasattr(config, patch_structured_output._BACKEND_ATTR)
