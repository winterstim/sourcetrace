import base64
from decimal import Decimal
from typing import Literal
from uuid import uuid4

from hypothesis import assume, given
from hypothesis import strategies as st
from pydantic import BaseModel

from llm_adapter import (
    LLMRequest,
    MediaPart,
    Message,
    ProviderName,
    compute_prompt_sha256,
    estimate_cost,
)
from llm_adapter.pricing import load_pricing_table

_PROVIDERS: tuple[ProviderName, ...] = ("openai", "anthropic", "google", "openai_compatible")
_MODEL_MAP: dict[ProviderName, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-5",
    "google": "gemini-2.5-flash",
    "openai_compatible": "compat-v1",
}


class _SchemaAlpha(BaseModel):
    value: str


class _SchemaBeta(BaseModel):
    value: str


@given(
    provider=st.sampled_from(_PROVIDERS),
    input_tokens=st.integers(min_value=0, max_value=5_000_000),
    output_tokens=st.integers(min_value=0, max_value=1_000_000),
    cached_tokens=st.integers(min_value=0, max_value=5_000_000),
)
def test_property_estimate_cost_non_negative_and_precision(
    provider: ProviderName,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int,
) -> None:
    cost, version = estimate_cost(
        provider,
        _MODEL_MAP[provider],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_tokens,
    )
    assert isinstance(cost, Decimal)
    assert cost >= Decimal("0")
    assert cost == cost.quantize(Decimal("0.000001"))
    assert version == "2026-12-09"


@given(
    provider=st.sampled_from(_PROVIDERS),
    input_a=st.integers(min_value=0, max_value=2_000_000),
    delta_in=st.integers(min_value=0, max_value=2_000_000),
    output_a=st.integers(min_value=0, max_value=1_000_000),
    delta_out=st.integers(min_value=0, max_value=1_000_000),
    cached_a=st.integers(min_value=0, max_value=2_000_000),
    delta_cached=st.integers(min_value=0, max_value=2_000_000),
)
def test_property_estimate_cost_monotonic_and_clamped(
    provider: ProviderName,
    input_a: int,
    delta_in: int,
    output_a: int,
    delta_out: int,
    cached_a: int,
    delta_cached: int,
) -> None:
    model = _MODEL_MAP[provider]

    cost_base, _ = estimate_cost(provider, model, input_a, output_a, cached_input_tokens=0)
    cost_more_in, _ = estimate_cost(
        provider, model, input_a + delta_in, output_a, cached_input_tokens=0
    )
    cost_more_out, _ = estimate_cost(
        provider, model, input_a, output_a + delta_out, cached_input_tokens=0
    )
    assert cost_more_in >= cost_base
    assert cost_more_out >= cost_base

    cached_lo = min(cached_a, input_a)
    cached_hi = min(cached_a + delta_cached, input_a)
    cost_cached_lo, _ = estimate_cost(
        provider, model, input_a, output_a, cached_input_tokens=cached_lo
    )
    cost_cached_hi, _ = estimate_cost(
        provider, model, input_a, output_a, cached_input_tokens=cached_hi
    )
    assert cost_cached_hi <= cost_cached_lo

    cost_at_cap, _ = estimate_cost(provider, model, input_a, output_a, cached_input_tokens=input_a)
    cost_over_cap, _ = estimate_cost(
        provider, model, input_a, output_a, cached_input_tokens=input_a + delta_cached + 1
    )
    assert cost_over_cap == cost_at_cap


@given(
    provider=st.sampled_from(["openai", "anthropic", "google"]),
    k_uncached=st.integers(min_value=0, max_value=25),
    k_cached=st.integers(min_value=0, max_value=25),
    k_output=st.integers(min_value=0, max_value=25),
)
def test_property_estimate_cost_exact_linearity_in_million_blocks(
    provider: ProviderName,
    k_uncached: int,
    k_cached: int,
    k_output: int,
) -> None:
    model = _MODEL_MAP[provider]
    table = load_pricing_table()
    rates = table.models[provider][model]

    total_in = (k_uncached + k_cached) * 1_000_000
    cached_in = k_cached * 1_000_000
    total_out = k_output * 1_000_000

    cost, _ = estimate_cost(
        provider,
        model,
        input_tokens=total_in,
        output_tokens=total_out,
        cached_input_tokens=cached_in,
    )
    expected = (
        Decimal(k_uncached) * rates.input_per_1m
        + Decimal(k_cached) * rates.cached_input_per_1m
        + Decimal(k_output) * rates.output_per_1m
    ).quantize(Decimal("0.000001"))
    assert cost == expected


@given(
    content_a=st.text(min_size=1, max_size=120),
    content_b=st.text(min_size=1, max_size=120),
    role_a=st.sampled_from(["system", "user", "assistant"]),
    provider_a=st.sampled_from(_PROVIDERS),
    provider_b=st.sampled_from(_PROVIDERS),
    raw_img_a=st.binary(min_size=1, max_size=32),
    raw_img_b=st.binary(min_size=1, max_size=32),
)
def test_property_prompt_sha256_determinism_and_collision_sensitivity(
    content_a: str,
    content_b: str,
    role_a: Literal["system", "user", "assistant"],
    provider_a: ProviderName,
    provider_b: ProviderName,
    raw_img_a: bytes,
    raw_img_b: bytes,
) -> None:
    b64_a = base64.b64encode(raw_img_a).decode("ascii")
    b64_b = base64.b64encode(raw_img_b).decode("ascii")

    req_1 = LLMRequest[_SchemaAlpha](
        provider=provider_a,
        model=_MODEL_MAP[provider_a],
        messages=[
            Message(
                role=role_a,
                content=content_a,
                attachments=[MediaPart(mime_type="image/png", data_b64=b64_a)],
            )
        ],
        response_schema=_SchemaAlpha,
        caller_service="extract",
        run_id=uuid4(),
    )
    req_1_other_provider = LLMRequest[_SchemaAlpha](
        provider=provider_b,
        model=_MODEL_MAP[provider_b],
        messages=[
            Message(
                role=role_a,
                content=content_a,
                attachments=[MediaPart(mime_type="image/png", data_b64=b64_a)],
            )
        ],
        response_schema=_SchemaAlpha,
        caller_service="mcp-bench",
        run_id=uuid4(),
    )
    h1 = compute_prompt_sha256(req_1)
    assert len(h1) == 64
    assert h1 == h1.lower()
    assert all(ch in "0123456789abcdef" for ch in h1)
    assert h1 == compute_prompt_sha256(req_1_other_provider)

    req_diff_schema = LLMRequest[_SchemaBeta](
        provider=provider_a,
        model=_MODEL_MAP[provider_a],
        messages=[
            Message(
                role=role_a,
                content=content_a,
                attachments=[MediaPart(mime_type="image/png", data_b64=b64_a)],
            )
        ],
        response_schema=_SchemaBeta,
        caller_service="extract",
        run_id=uuid4(),
    )
    assert compute_prompt_sha256(req_diff_schema) != h1

    assume(content_a != content_b)
    req_diff_content = LLMRequest[_SchemaAlpha](
        provider=provider_a,
        model=_MODEL_MAP[provider_a],
        messages=[
            Message(
                role=role_a,
                content=content_b,
                attachments=[MediaPart(mime_type="image/png", data_b64=b64_a)],
            )
        ],
        response_schema=_SchemaAlpha,
        caller_service="extract",
        run_id=uuid4(),
    )
    assert compute_prompt_sha256(req_diff_content) != h1

    assume(raw_img_a != raw_img_b)
    req_diff_img = LLMRequest[_SchemaAlpha](
        provider=provider_a,
        model=_MODEL_MAP[provider_a],
        messages=[
            Message(
                role=role_a,
                content=content_a,
                attachments=[MediaPart(mime_type="image/png", data_b64=b64_b)],
            )
        ],
        response_schema=_SchemaAlpha,
        caller_service="extract",
        run_id=uuid4(),
    )
    assert compute_prompt_sha256(req_diff_img) != h1
