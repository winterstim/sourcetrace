import io
import json

import httpx
import pytest
from pydantic import SecretStr

from sourcetrace_platform.config import BasePlatformSettings
from sourcetrace_platform.logging import REDACTED, configure_logging, redact_secrets


class _ServiceSettings(BasePlatformSettings):
    primary_api_key: SecretStr | None = None
    secondary_api_key: SecretStr | None = None
    companies_house_api_key: SecretStr | None = None


def _pem_block(kind: str, body: str) -> str:
    label = " ".join((kind, "PRIVATE", "KEY"))
    return f"-----BEGIN {label}-----\n{body}\n-----END {label}-----"


def test_redact_secrets_scrubs_all_patterns() -> None:
    pem = _pem_block("RSA", "MIIEowIBAAK")
    sample = (
        "db=postgres://svc:mysecretpw@db.example.com:5432/app "
        "auth='Bearer tok_abc123XYZ' "
        "bearer_lower='bearer lower_tok999' "
        "openai=sk-proj12345678 google=AIzaSyDummyKey12345 "
        "gh=ghp_dummyToken987654 gho=gho_oauthToken12345 "
        f"pem={pem}"
    )
    scrubbed = redact_secrets(sample, extra_secrets=("my-custom-secret",))
    assert "mysecretpw" not in scrubbed
    assert "tok_abc123XYZ" not in scrubbed
    assert "lower_tok999" not in scrubbed
    assert "sk-proj12345678" not in scrubbed
    assert "AIzaSyDummyKey12345" not in scrubbed
    assert "ghp_dummyToken987654" not in scrubbed
    assert "gho_oauthToken12345" not in scrubbed
    assert "MIIEowIBAAK" not in scrubbed
    assert REDACTED in scrubbed


def test_redact_secrets_longest_first_and_multiline_ec_private_key() -> None:
    ec_key = _pem_block("EC", "MHcCAQEEIPartialLineOne\nPartTwoSecretData")
    text = f"short=abc long=abcdefg key={ec_key}"
    scrubbed = redact_secrets(text, extra_secrets=("abc", "abcdefg", ""))
    assert "abcdefg" not in scrubbed
    assert "abc" not in scrubbed
    assert "MHcCAQEEIPartialLineOne" not in scrubbed
    assert "PartTwoSecretData" not in scrubbed
    assert scrubbed == f"short={REDACTED} long={REDACTED} key={REDACTED}"


def test_redact_secrets_scrubs_basic_auth_tokens_but_leaves_prose() -> None:
    text = (
        "Authorization: Basic dXNlcjpwYXNzd29yZA== "
        "header='basic YXBpLWtleTo=' "
        "note='Basic auth failed'"
    )
    scrubbed = redact_secrets(text)
    assert "dXNlcjpwYXNzd29yZA==" not in scrubbed
    assert "YXBpLWtleTo=" not in scrubbed
    assert "Basic auth failed" in scrubbed
    assert f"Authorization: Basic {REDACTED}" in scrubbed
    assert f"basic {REDACTED}" in scrubbed


def test_configure_logging_redacts_json_events_and_exceptions() -> None:
    stream = io.StringIO()
    settings = _ServiceSettings(
        env="ci",
        database_url=SecretStr("postgres://user:super_db_secret@localhost:5432/db"),
        primary_api_key=SecretStr("sk-secretkey999999"),
        secondary_api_key=SecretStr("AIzaSyFakeGeminiKey888"),
        companies_house_api_key=SecretStr("ch-live-secret-key"),
        log_level="INFO",
    )
    logger = configure_logging("extract", settings, stream=stream)

    try:
        raise RuntimeError(
            "failed connecting to postgres://user:super_db_secret@localhost:5432/db "
            "with Bearer topsecretbearer, sk-secretkey999999, AIzaSyFakeGeminiKey888, "
            "and ch-live-secret-key"
        )
    except RuntimeError:
        logger.exception(
            "job_failed",
            nested={"token": "ghp_nestedToken1234", "items": ("gho_tupleTok99", 42)},
            keys=["sk-listKey12345"],
        )

    output = stream.getvalue().strip()
    assert "super_db_secret" not in output
    assert "sk-secretkey999999" not in output
    assert "AIzaSyFakeGeminiKey888" not in output
    assert "ch-live-secret-key" not in output
    assert "topsecretbearer" not in output
    assert "ghp_nestedToken1234" not in output
    assert "gho_tupleTok99" not in output
    assert "sk-listKey12345" not in output

    payload = json.loads(output)
    assert payload["service"] == "extract"
    assert payload["event"] == "job_failed"
    assert REDACTED in payload["exception"]
    assert payload["nested"]["token"] == REDACTED
    assert payload["nested"]["items"] == [REDACTED, 42]
    assert payload["keys"] == [REDACTED]


def test_configure_logging_redacts_non_string_structured_fields() -> None:
    stream = io.StringIO()
    settings = _ServiceSettings(
        env="ci",
        database_url=SecretStr("postgres://user:super_db_secret@localhost:5432/db"),
        primary_api_key=SecretStr("sk-structFieldKey99"),
    )
    logger = configure_logging("extract", settings, stream=stream)
    exc = RuntimeError("upstream failed with sk-structFieldKey99 and Bearer tok_xyz123")
    url = httpx.URL("https://svc:urlSecretPass@api.example.com/resource")

    logger.error("fail", err=exc, url=url, raw=b"payload sk-structFieldKey99")

    output = stream.getvalue().strip()
    assert "sk-structFieldKey99" not in output
    assert "tok_xyz123" not in output
    assert "urlSecretPass" not in output

    payload = json.loads(output)
    assert REDACTED in payload["err"]
    assert REDACTED in payload["url"]
    assert REDACTED in payload["raw"]


def test_configure_logging_local_mode_and_level_filtering() -> None:
    stream = io.StringIO()
    settings = BasePlatformSettings(
        env="local",
        database_url=SecretStr("postgres://user:local_secret_pw@localhost:5432/db"),
        log_level="WARNING",
    )
    logger = configure_logging("ingest_docs", settings, stream=stream)
    logger.info("should_be_filtered", secret="sk-shouldNotAppear123")
    logger.warning("visible_warning", dsn="postgres://user:local_secret_pw@localhost:5432/db")

    output = stream.getvalue()
    assert "should_be_filtered" not in output
    assert "visible_warning" in output
    assert "local_secret_pw" not in output
    assert REDACTED in output


def test_configure_logging_invalid_level_defaults_to_info() -> None:
    stream = io.StringIO()
    settings = BasePlatformSettings(
        env="prod",
        database_url=SecretStr("postgres://user:pw@localhost:5432/db"),
        log_level="NOT_A_REAL_LEVEL",
    )
    logger = configure_logging("report", settings, stream=stream)
    logger.debug("debug_hidden")
    logger.info("info_visible")

    output = stream.getvalue().strip()
    assert "debug_hidden" not in output
    payload = json.loads(output)
    assert payload["event"] == "info_visible"


def test_redact_secrets_extra_secret_postgres_does_not_bypass_uri_password() -> None:
    text = "429 throttled on postgres://dbuser:supersecretpass@localhost:5432/db"
    scrubbed = redact_secrets(text, extra_secrets=("postgres",))
    assert "postgres" not in scrubbed
    assert "supersecretpass" not in scrubbed
    assert scrubbed == f"429 throttled on {REDACTED}://dbuser:{REDACTED}@localhost:5432/db"


def test_redact_secrets_custom_sk_prefixed_non_standard_suffix() -> None:
    secret = "sk-custom.prod/secret123"
    scrubbed = redact_secrets(f"Upstream error with {secret}", extra_secrets=(secret,))
    assert secret not in scrubbed
    assert ".prod/secret123" not in scrubbed
    assert "secret123" not in scrubbed
    assert scrubbed == f"Upstream error with {REDACTED}"


@pytest.mark.parametrize(
    ("text", "secrets"),
    [
        ("abcdef", ("abc", "abcdef")),
        ("abcdef", ("abcdef", "abc")),
        ("abcde", ("abc", "cde")),
        ("abcde", ("cde", "abc")),
        ("ababa", ("aba",)),
        ("aaaaa", ("aaa",)),
    ],
)
def test_redact_overlapping_extra_secrets(text: str, secrets: tuple[str, ...]) -> None:
    assert redact_secrets(f"before {text} after", secrets) == f"before {REDACTED} after"
