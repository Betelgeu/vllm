# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import _MAX_TEMP, SamplingParams, SamplingType


@pytest.mark.parametrize("value", [None, 0.0, 0.9, 2.0])
def test_thinking_temperature(value):
    params = SamplingParams.from_optional(thinking_temperature=value)
    assert params.clone().thinking_temperature == value


@pytest.mark.parametrize("value", [True, False, -0.1, 2.1, float("nan"), float("inf")])
def test_invalid_thinking_temperature(value):
    with pytest.raises(VLLMValidationError, match="thinking_temperature"):
        SamplingParams(thinking_temperature=value)


def test_small_thinking_temperature():
    assert SamplingParams(thinking_temperature=1e-8).thinking_temperature == _MAX_TEMP


@pytest.mark.parametrize(
    "temperature,thinking_temperature,sampling_type",
    [
        (0.0, None, SamplingType.GREEDY),
        (0.0, 0.0, SamplingType.GREEDY),
        (0.0, 0.9, SamplingType.RANDOM),
        (0.6, 0.0, SamplingType.RANDOM),
    ],
)
def test_phase_aware_sampling_type(temperature, thinking_temperature, sampling_type):
    assert (
        SamplingParams(
            temperature=temperature, thinking_temperature=thinking_temperature
        ).sampling_type
        == sampling_type
    )


def test_mixed_phase_preserves_random_sampling_filters():
    params = SamplingParams(temperature=0.0, thinking_temperature=0.9, top_k=5)
    assert params.top_k == 5


def test_openai_thinking_temperature():
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

    requests: list[ChatCompletionRequest | CompletionRequest | ResponsesRequest] = [
        ChatCompletionRequest(model="test", messages=[], thinking_temperature=0.9),
        CompletionRequest(model="test", prompt="test", thinking_temperature=0.9),
        ResponsesRequest(model="test", input="test", thinking_temperature=0.9),
    ]
    for request in requests:
        assert request.to_sampling_params(16, {}).thinking_temperature == 0.9


@pytest.mark.parametrize("value", [True, False, -1, 2.1, float("nan")])
def test_openai_rejects_invalid_thinking_temperature(value):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    with pytest.raises(VLLMValidationError, match="thinking_temperature"):
        ChatCompletionRequest(model="test", messages=[], thinking_temperature=value)
