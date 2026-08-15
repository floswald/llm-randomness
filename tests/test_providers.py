"""Mocked-client tests pinning the exact request payload each provider sends.
These are the calls that make the two-condition (deepseek) / no-reasoning (openai)
experimental design mean what the paper claims it means -- a regression here would
silently invalidate the design, not just perturb a number.
"""
from types import SimpleNamespace

import pytest

from llm_randomness.providers import anthropic as claude
from llm_randomness.providers import deepseek, openai_gpt


class FakeAPIError(Exception):
    """Stand-in for openai.APIError -- the real class requires a constructed
    httpx.Request to instantiate, which buys nothing here since call_one() only
    catches-and-stringifies it."""


def _fake_choice(content="positive", finish_reason="stop"):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(message=message, finish_reason=finish_reason)


def _fake_chat_completion(content="positive", finish_reason="stop"):
    return SimpleNamespace(choices=[_fake_choice(content, finish_reason)], usage=SimpleNamespace())


class FakeDeepseekClient:
    def __init__(self, response=None, raise_error=None):
        self._response = response or _fake_chat_completion()
        self._raise_error = raise_error
        self.calls = []

        class _Completions:
            def create(inner_self, **kwargs):
                self.calls.append(kwargs)
                if self._raise_error:
                    raise self._raise_error
                return self._response

        self.chat = SimpleNamespace(completions=_Completions())


def test_deepseek_sends_thinking_disabled_on_every_call():
    client = FakeDeepseekClient()
    deepseek.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=0.0)
    assert client.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_deepseek_omits_temperature_key_when_none():
    """The omission itself is load-bearing: sending temperature=None would be a
    different API call than omitting the key entirely."""
    client = FakeDeepseekClient()
    deepseek.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=None)
    assert "temperature" not in client.calls[0]


def test_deepseek_includes_temperature_key_when_zero():
    client = FakeDeepseekClient()
    deepseek.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=0.0)
    assert client.calls[0]["temperature"] == 0.0


def test_deepseek_content_filter_maps_to_refused():
    client = FakeDeepseekClient(response=_fake_chat_completion(finish_reason="content_filter"))
    output, usage = deepseek.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=0.0)
    assert output == "REFUSED"


def test_deepseek_insufficient_resource_becomes_retry_and_is_not_saved():
    client = FakeDeepseekClient(response=_fake_chat_completion(finish_reason="insufficient_system_resource"))
    output, usage = deepseek.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=0.0)
    assert output.startswith("__RETRY__")
    assert usage is None


def test_deepseek_api_error_becomes_retry_string():
    client = FakeDeepseekClient(raise_error=FakeAPIError("boom"))
    # call_one only catches openai.APIError specifically, so patch that reference for
    # this test rather than constructing a real httpx-backed APIError.
    import llm_randomness.providers.deepseek as mod
    original = mod.APIError
    mod.APIError = FakeAPIError
    try:
        output, usage = deepseek.call_one(client, messages=[{"role": "user", "content": "x"}], temperature=0.0)
    finally:
        mod.APIError = original
    assert output.startswith("__RETRY__")
    assert usage is None


class FakeOpenAIClient:
    def __init__(self, response=None, raise_error=None):
        self._response = response or SimpleNamespace(status="completed", output_text="positive")
        self._raise_error = raise_error
        self.calls = []

        class _Responses:
            def create(inner_self, **kwargs):
                self.calls.append(kwargs)
                if self._raise_error:
                    raise self._raise_error
                return self._response

        self.responses = _Responses()


def test_openai_sends_reasoning_effort_none():
    client = FakeOpenAIClient()
    openai_gpt.call_one(client, prompt_text="x", cache_key="AAPL")
    assert client.calls[0]["reasoning"] == {"effort": "none"}


def test_openai_sends_max_output_tokens_and_cache_key():
    client = FakeOpenAIClient()
    openai_gpt.call_one(client, prompt_text="x", cache_key="AAPL")
    assert client.calls[0]["max_output_tokens"] == openai_gpt.MAX_OUTPUT_TOKENS
    assert client.calls[0]["prompt_cache_key"] == "AAPL"


def test_openai_never_sends_temperature():
    client = FakeOpenAIClient()
    openai_gpt.call_one(client, prompt_text="x", cache_key="AAPL")
    assert "temperature" not in client.calls[0]


def test_openai_extract_text_happy_path():
    response = SimpleNamespace(status="completed", output_text="  neutral  ")
    assert openai_gpt.extract_text_or_flag(response) == "neutral"


def test_openai_extract_text_incomplete_status_becomes_retry():
    response = SimpleNamespace(status="incomplete", incomplete_details="max_output_tokens", output_text=None)
    result = openai_gpt.extract_text_or_flag(response)
    assert result.startswith("__RETRY__")


def test_openai_extract_text_refusal_block():
    block = SimpleNamespace(type="refusal")
    item = SimpleNamespace(content=[block])
    response = SimpleNamespace(status="completed", output_text=None, output=[item])
    assert openai_gpt.extract_text_or_flag(response) == "REFUSED"


def test_openai_api_error_becomes_retry_string():
    client = FakeOpenAIClient(raise_error=FakeAPIError("boom"))
    import llm_randomness.providers.openai_gpt as mod
    original = mod.APIError
    mod.APIError = FakeAPIError
    try:
        output = openai_gpt.call_one(client, prompt_text="x", cache_key="AAPL")
    finally:
        mod.APIError = original
    assert output.startswith("__RETRY__")


def _fake_text_block(text):
    return SimpleNamespace(type="text", text=text)


def _fake_message(content=("positive",), stop_reason="end_turn"):
    return SimpleNamespace(content=[_fake_text_block(t) for t in content], stop_reason=stop_reason)


class FakeAnthropicClient:
    def __init__(self, response=None, raise_error=None):
        self._response = response or _fake_message()
        self._raise_error = raise_error
        self.calls = []

        class _Messages:
            def create(inner_self, **kwargs):
                self.calls.append(kwargs)
                if self._raise_error:
                    raise self._raise_error
                return self._response

        self.messages = _Messages()


def test_anthropic_sends_model_max_tokens_and_messages():
    client = FakeAnthropicClient()
    claude.call_one(client, prompt_text="x")
    call = client.calls[0]
    assert call["model"] == claude.MODEL_ID
    assert call["max_tokens"] == claude.MAX_TOKENS
    assert call["messages"] == [{"role": "user", "content": "x"}]


def test_anthropic_sends_thinking_disabled_on_every_call():
    """Opus 5 defaults to extended thinking ENABLED -- confirmed live, a call with
    no `thinking` param spent its whole MAX_TOKENS budget on a ThinkingBlock and
    never produced a text block. Must be disabled on every call, mirroring
    deepseek.py's THINKING_DISABLED."""
    client = FakeAnthropicClient()
    claude.call_one(client, prompt_text="x")
    assert client.calls[0]["thinking"] == {"type": "disabled"}


def test_anthropic_never_sends_temperature():
    client = FakeAnthropicClient()
    claude.call_one(client, prompt_text="x")
    assert "temperature" not in client.calls[0]


def test_anthropic_extract_text_happy_path():
    response = _fake_message(content=("  neutral  ",))
    assert claude.extract_text_or_flag(response) == "neutral"


def test_anthropic_extract_text_refusal_stop_reason():
    response = _fake_message(content=(), stop_reason="refusal")
    assert claude.extract_text_or_flag(response) == "REFUSED"


def test_anthropic_extract_text_no_text_block_becomes_retry():
    response = SimpleNamespace(content=[SimpleNamespace(type="tool_use")], stop_reason="tool_use")
    result = claude.extract_text_or_flag(response)
    assert result.startswith("__RETRY__")


def test_anthropic_api_error_becomes_retry_string():
    client = FakeAnthropicClient(raise_error=FakeAPIError("boom"))
    import llm_randomness.providers.anthropic as mod
    original = mod.APIError
    mod.APIError = FakeAPIError
    try:
        output = claude.call_one(client, prompt_text="x")
    finally:
        mod.APIError = original
    assert output.startswith("__RETRY__")
