import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from email.utils import format_datetime
from uuid import uuid4

import pytest
from pydantic import BaseModel, Field, SecretStr, ValidationError

from llm_adapter.client import compute_prompt_sha256
from llm_adapter.config import LLMAdapterSettings, resolve_api_key
from llm_adapter.drivers import parse_retry_after, prepare_compat_json_schema
from llm_adapter.models import LLMRequest, MediaPart, Message, MissingApiKeyError
from llm_adapter.pricing import estimate_cost


class _Child(BaseModel):
    label: str
    score: int


class _FlatParent(BaseModel):
    title: str
    items: list[_Child]
    primary: _Child = Field(description="Primary item")


class _RecursiveNode(BaseModel):
    value: str
    next_node: "_RecursiveNode | None" = None


class _MutualB(BaseModel):
    label: str
    back: "_MutualA | None" = None


class _MutualA(BaseModel):
    name: str
    child: _MutualB | None = None


_MutualA.model_rebuild()
_MutualB.model_rebuild()


class _UnionRoot(BaseModel):
    kind: str


def test_estimate_cost_exact_and_cached() -> None:
    cost, version = estimate_cost(
        "openai",
        "gpt-4o",
        input_tokens=1_000_000,
        output_tokens=500_000,
        cached_input_tokens=400_000,
    )
    # 600k * 2.50 + 400k * 1.25 + 500k * 10.00 = 1.50 + 0.50 + 5.00 = 7.00
    assert cost == Decimal("7.000000")
    assert version == "2026-12-09"


def test_estimate_cost_all_providers_and_fallback() -> None:
    oai_cost, _ = estimate_cost(
        "openai",
        "gpt-4o",
        input_tokens=100,
        output_tokens=25,
        cached_input_tokens=20,
    )
    assert oai_cost == Decimal("0.000475")

    ant_cost, _ = estimate_cost(
        "anthropic",
        "claude-sonnet-4-5-20250929",
        input_tokens=100_000,
        output_tokens=10_000,
    )
    assert ant_cost == Decimal("0.450000")

    gem_cost, _ = estimate_cost(
        "google",
        "gemini-2.5-flash",
        input_tokens=100,
        output_tokens=25,
        cached_input_tokens=20,
    )
    assert gem_cost == Decimal("0.000088")

    compat_cost, _ = estimate_cost(
        "openai_compatible",
        "compat-unverified-id",
        input_tokens=50_000,
        output_tokens=5_000,
    )
    assert compat_cost == Decimal("0.000000")

    unknown_cost, _ = estimate_cost(
        "openai",
        "nonexistent-model",
        input_tokens=1000,
        output_tokens=100,
    )
    assert unknown_cost == Decimal("0.000000")


def test_prompt_sha256_is_deterministic_64_hex() -> None:
    req1 = LLMRequest[_Child](
        provider="openai",
        model="gpt-4o",
        messages=[Message(role="user", content="extract value")],
        response_schema=_Child,
        caller_service="llm-adapter",
        run_id=uuid4(),
    )
    req2 = LLMRequest[_Child](
        provider="anthropic",
        model="claude-sonnet-4-5",
        messages=[Message(role="user", content="extract value")],
        response_schema=_Child,
        caller_service="extract",
        run_id=uuid4(),
    )
    h1 = compute_prompt_sha256(req1)
    h2 = compute_prompt_sha256(req2)
    assert len(h1) == 64
    assert h1 == h2


def test_parse_retry_after_variants() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after("nan") is None
    assert parse_retry_after("inf") is None
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after("999") == 60.0

    future = datetime.now(UTC) + timedelta(seconds=12)
    parsed_future = parse_retry_after(format_datetime(future, usegmt=True))
    assert parsed_future is not None
    assert 5.0 <= parsed_future <= 15.0

    past = datetime.now(UTC) - timedelta(seconds=10)
    assert parse_retry_after(format_datetime(past, usegmt=True)) == 0.0


def test_prepare_compat_json_schema_inlines_defs_and_rejects_recursive() -> None:
    flat = prepare_compat_json_schema(_FlatParent)
    assert "$defs" not in flat
    assert "$ref" not in str(flat)
    assert flat["properties"]["items"]["items"]["properties"]["label"]["type"] == "string"
    assert flat["properties"]["primary"]["description"] == "Primary item"
    assert flat["properties"]["primary"]["properties"]["score"]["type"] == "integer"

    with pytest.raises(ValueError, match="recursive"):
        prepare_compat_json_schema(_RecursiveNode)

    with pytest.raises(ValueError, match="recursive"):
        prepare_compat_json_schema(_MutualA)


@pytest.mark.parametrize("combinator", ["anyOf", "oneOf", "allOf"])
def test_prepare_compat_json_schema_rejects_root_combinators(
    monkeypatch: pytest.MonkeyPatch,
    combinator: str,
) -> None:
    monkeypatch.setattr(
        _UnionRoot,
        "model_json_schema",
        classmethod(lambda cls: {combinator: [{"type": "object"}, {"type": "null"}]}),
    )
    with pytest.raises(ValueError, match=combinator):
        prepare_compat_json_schema(_UnionRoot)


def test_prepare_compat_json_schema_rejects_non_local_and_unresolved_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _UnionRoot,
        "model_json_schema",
        classmethod(
            lambda cls: {"type": "object", "properties": {"a": {"$ref": "https://example.com/a"}}}
        ),
    )
    with pytest.raises(ValueError, match="Unsupported external"):
        prepare_compat_json_schema(_UnionRoot)

    monkeypatch.setattr(
        _UnionRoot,
        "model_json_schema",
        classmethod(
            lambda cls: {"type": "object", "properties": {"a": {"$ref": "#/$defs/Missing"}}}
        ),
    )
    with pytest.raises(ValueError, match="Unresolved"):
        prepare_compat_json_schema(_UnionRoot)


def test_resolve_api_key_reads_the_single_llm_api_key(
    isolated_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "  the-key  ")
    settings = LLMAdapterSettings(_env_file=None)
    assert resolve_api_key(settings) == "the-key"


def test_resolve_api_key_rejects_whitespace_only(isolated_env: None) -> None:
    settings = LLMAdapterSettings(_env_file=None, llm_api_key=SecretStr("\t\n  "))
    with pytest.raises(MissingApiKeyError) as exc:
        resolve_api_key(settings)
    assert exc.value.env_var == "LLM_API_KEY"
    assert exc.value.retryable is False


def test_import_llm_adapter_never_raises_with_empty_env() -> None:
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "DATABASE_URL",
            "LLM_PROVIDER",
            "LLM_MODEL",
            "LLM_API_KEY",
            "LLM_BASE_URL",
        }
    }
    proc = subprocess.run(
        [sys.executable, "-c", "import llm_adapter; print('imported-ok')"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "imported-ok" in proc.stdout


def test_prepare_compat_json_schema_rejects_post_inlining_and_dag_explosion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _UnionRoot,
        "model_json_schema",
        classmethod(
            lambda cls: {
                "$defs": {"RootChoice": {"anyOf": [{"type": "object"}, {"type": "null"}]}},
                "$ref": "#/$defs/RootChoice",
            }
        ),
    )
    with pytest.raises(ValueError, match="anyOf"):
        prepare_compat_json_schema(_UnionRoot)

    dag_defs: dict[str, object] = {
        f"L{i}": {
            "type": "object",
            "properties": {
                "a": {"$ref": f"#/$defs/L{i + 1}"},
                "b": {"$ref": f"#/$defs/L{i + 1}"},
            },
        }
        for i in range(10)
    }
    dag_defs["L10"] = {"type": "string"}
    monkeypatch.setattr(
        _UnionRoot,
        "model_json_schema",
        classmethod(lambda cls: {"$defs": dag_defs, "$ref": "#/$defs/L0"}),
    )
    with pytest.raises(ValueError, match=r"budget|depth"):
        prepare_compat_json_schema(_UnionRoot)


@pytest.mark.parametrize(
    "valid_url",
    [
        "https://llm.example.test/v1",
        "http://localhost:8080/v1",
        "http://127.0.0.1:9000/v1",
    ],
)
def test_llm_base_url_accepts_https_and_localhost(valid_url: str) -> None:
    settings = LLMAdapterSettings(
        _env_file=None, env="ci", database_url=None, llm_base_url=valid_url
    )
    assert settings.llm_base_url == valid_url


@pytest.mark.parametrize(
    "invalid_url",
    [
        "http://llm.example.test/v1",
        "ftp://llm.example.test/v1",
        "not-a-url",
    ],
)
def test_llm_base_url_rejects_insecure_or_invalid(invalid_url: str) -> None:
    with pytest.raises(ValidationError):
        LLMAdapterSettings(_env_file=None, env="ci", database_url=None, llm_base_url=invalid_url)


@pytest.mark.parametrize("bad_b64", ["not-valid-base64!!!", "héllo==", "===="])
def test_media_part_rejects_invalid_base64_and_non_ascii(bad_b64: str) -> None:
    with pytest.raises(ValidationError, match="ASCII base64"):
        MediaPart(mime_type="image/png", data_b64=bad_b64)


def test_settings_read_the_four_llm_env_vars(
    isolated_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LLM_API_KEY", "some-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    settings = LLMAdapterSettings(_env_file=None)
    assert settings.llm_provider == "openai_compatible"
    assert settings.llm_model == "some-model"
    assert settings.llm_base_url == "https://llm.example.test/v1"
    assert resolve_api_key(settings) == "some-key"
