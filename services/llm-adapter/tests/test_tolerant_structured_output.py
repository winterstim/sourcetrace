import asyncio
import json
from typing import Any
from uuid import UUID

import httpx
import pytest
import respx
from pydantic import BaseModel, SecretStr

from llm_adapter import (
    LLMAdapterSettings,
    LLMRequest,
    Message,
    SchemaValidationError,
    acall_structured,
    call_structured,
    parse_tolerant,
    resolve_structured_mode,
)

_URL = "https://llm.example.test/v1/chat/completions"
_RUN_ID = UUID("11111111-2222-3333-4444-555555555555")


class _Reply(BaseModel):
    answer: str
    confidence: int


def _settings(**overrides: object) -> LLMAdapterSettings:
    values: dict[str, object] = {
        "env": "ci",
        "database_url": None,
        "llm_api_key": SecretStr("compat-test-key"),
        "llm_base_url": "https://llm.example.test/v1",
        "llm_model": "compat-test",
    }
    values.update(overrides)
    return LLMAdapterSettings(**values)  # type: ignore[arg-type]


def _request(provider: str = "openai_compatible", model: str = "compat-test") -> LLMRequest[_Reply]:
    return LLMRequest[_Reply](
        provider=provider,  # type: ignore[arg-type]
        model=model,
        messages=[
            Message(role="system", content="Extract."),
            Message(role="user", content="answer ok confidence 9"),
        ],
        response_schema=_Reply,
        max_retries=0,
        caller_service="llm-adapter",
        run_id=_RUN_ID,
    )


def _chat(content: str, *, prompt: int = 10, completion: int = 5) -> dict[str, Any]:
    return {
        "id": "chat_1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "compat-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


_GOOD = '{"answer": "ok", "confidence": 9}'


@pytest.mark.parametrize(
    "text",
    [
        _GOOD,
        f"```json\n{_GOOD}\n```",
        f"```\n{_GOOD}\n```",
        f"Sure! Here is the result you asked for:\n{_GOOD}\nHope that helps.",
        f"Thinking {{not json}} first.\n```json\n{_GOOD}\n```",
        f'{{"unrelated": 1}} then {_GOOD}',
    ],
)
def test_parse_tolerant_accepts_fenced_and_prose_wrapped_json(text: str) -> None:
    parsed, error, note = parse_tolerant(_Reply, text)
    assert parsed == _Reply(answer="ok", confidence=9)
    assert error is None
    assert note is None


@pytest.mark.parametrize(
    ("text", "expect_error"),
    [
        ("", False),
        ("I cannot do that.", False),
        ('{"answer": "ok"}', True),
        ('{"answer": "ok", "confidence": "high"}', True),
        ('```json\n{"answer": "ok", "confidence": 9\n```', False),
    ],
)
def test_parse_tolerant_rejects_invalid_replies(text: str, expect_error: bool) -> None:
    parsed, error, note = parse_tolerant(_Reply, text)
    assert parsed is None
    assert (error is not None) is expect_error
    assert expect_error or note


def test_capability_defaults_and_overrides() -> None:
    plain = _settings()
    assert resolve_structured_mode("openai", "gpt-4o", plain) == "native"
    assert resolve_structured_mode("anthropic", "x", plain) == "native"
    assert resolve_structured_mode("google", "x", plain) == "native"
    assert resolve_structured_mode("openai_compatible", "compat-test", plain) == "json_prompt"

    native = _settings(structured_output_overrides="openai_compatible=native")
    assert resolve_structured_mode("openai_compatible", "compat-test", native) == "native"

    per_model = _settings(
        structured_output_overrides="openai_compatible=native, openai_compatible:big=json"
    )
    assert resolve_structured_mode("openai_compatible", "small", per_model) == "native"
    assert resolve_structured_mode("openai_compatible", "big", per_model) == "json_prompt"

    # A driver that cannot send an unconstrained request keeps native structured output.
    forced = _settings(structured_output_overrides="openai=json")
    assert resolve_structured_mode("openai", "gpt-4o", forced) == "native"


def test_json_prompt_mode_sends_schema_in_prompt_and_parses_fenced_reply() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            return_value=httpx.Response(200, json=_chat(f"Here you go:\n```json\n{_GOOD}\n```"))
        )
        with httpx.Client() as client:
            response = call_structured(_request(), settings=_settings(), http_client=client)

    assert response.parsed == _Reply(answer="ok", confidence=9)
    assert len(route.calls) == 1
    body = json.loads(route.calls[0].request.content)
    assert body["response_format"] == {"type": "json_object"}
    system = body["messages"][0]["content"]
    assert system.startswith("Extract.")
    assert '"confidence"' in system
    assert "exactly one JSON object" in system


def test_repair_retry_succeeds_on_second_attempt_and_sums_usage() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat('{"answer": "ok"}', prompt=100, completion=10)),
                httpx.Response(200, json=_chat(_GOOD, prompt=130, completion=12)),
            ]
        )
        with httpx.Client() as client:
            response = call_structured(_request(), settings=_settings(), http_client=client)

    assert response.parsed == _Reply(answer="ok", confidence=9)
    assert len(route.calls) == 2
    assert response.usage.input_tokens == 230
    assert response.usage.output_tokens == 22
    assert response.attempts == 2
    repair_body = json.loads(route.calls[1].request.content)
    roles = [m["role"] for m in repair_body["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert repair_body["messages"][2]["content"] == '{"answer": "ok"}'
    assert "confidence" in repair_body["messages"][3]["content"]


def test_repair_retry_is_single_and_still_invalid_fails_closed() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat("no json here", prompt=100, completion=10)),
                httpx.Response(200, json=_chat('{"answer": "ok"}', prompt=130, completion=12)),
                httpx.Response(200, json=_chat(_GOOD)),
            ]
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError) as info:
            call_structured(_request(), settings=_settings(), http_client=client)

    assert len(route.calls) == 2
    assert info.value.retryable is False
    assert info.value.input_tokens == 230
    assert info.value.output_tokens == 22
    assert "confidence" in info.value.validation_detail


def test_empty_reply_gets_one_repair_without_echoing_an_assistant_turn() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat("")),
                httpx.Response(200, json=_chat(_GOOD)),
            ]
        )
        with httpx.Client() as client:
            response = call_structured(_request(), settings=_settings(), http_client=client)

    assert response.parsed.answer == "ok"
    repair_body = json.loads(route.calls[1].request.content)
    assert [m["role"] for m in repair_body["messages"]] == ["system", "user", "user"]


def test_repair_can_be_disabled() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat('{"answer": "ok"}')),
                httpx.Response(200, json=_chat(_GOOD)),
            ]
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError):
            call_structured(
                _request(), settings=_settings(json_repair_retry=False), http_client=client
            )
    assert len(route.calls) == 1


def test_async_repair_retry_succeeds_on_second_attempt() -> None:
    async def _run() -> None:
        with respx.mock as mock:
            route = mock.post(_URL).mock(
                side_effect=[
                    httpx.Response(200, json=_chat("```json\n{}\n```")),
                    httpx.Response(200, json=_chat(_GOOD)),
                ]
            )
            async with httpx.AsyncClient() as client:
                response = await acall_structured(
                    _request(), settings=_settings(), http_client=client
                )
        assert response.parsed.confidence == 9
        assert len(route.calls) == 2

    asyncio.run(_run())


def test_native_provider_keeps_strict_parsing_and_never_repairs() -> None:
    reply = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-4o",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": f"```json\n{_GOOD}\n```",
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        },
    }
    with respx.mock as mock:
        route = mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=reply)
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError):
            call_structured(_request("openai", "gpt-4o"), settings=_settings(), http_client=client)
    assert len(route.calls) == 1
    body = json.loads(route.calls[0].request.content)
    assert body["text"]["format"]["type"] == "json_schema"
    assert "exactly one JSON object" not in json.dumps(body["input"])


def test_json_mode_without_response_format_when_json_object_is_rejected() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(400, json={"error": {"message": "response_format unsupported"}}),
                httpx.Response(200, json=_chat(_GOOD)),
            ]
        )
        with httpx.Client() as client:
            response = call_structured(_request(), settings=_settings(), http_client=client)
    assert response.parsed.answer == "ok"
    first = json.loads(route.calls[0].request.content)
    second = json.loads(route.calls[1].request.content)
    assert first["response_format"] == {"type": "json_object"}
    assert "response_format" not in second
