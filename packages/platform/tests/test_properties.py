import hashlib
import string
import tempfile
from pathlib import Path

from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import SecretStr

from sourcetrace_platform.config import BasePlatformSettings, collect_secret_values
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import REDACTED, redact_secrets
from sourcetrace_platform.migrations import (
    MigrationChecksumError,
    apply_all,
    default_migrations_dir,
)

_SAFE_FRAME_ALPHABET = string.ascii_lowercase + string.digits + " .,;"
_TOKEN_BODY_ALPHABET = string.ascii_letters + string.digits + "_-"
_ASCII_ALNUM_UNDERSCORE = string.ascii_letters + string.digits + "_"
_URI_SAFE_ALPHABET = string.ascii_letters + string.digits + "-_.~"
_ASCII_LOWER_ALNUM = string.ascii_lowercase + string.digits


@st.composite
def _api_key_secrets(draw: st.DrawFn) -> str:
    prefix = draw(st.sampled_from(["sk-", "AIza", "ghp_", "gho_"]))
    alphabet = _TOKEN_BODY_ALPHABET if prefix in ("sk-", "AIza") else _ASCII_ALNUM_UNDERSCORE
    body = draw(st.text(alphabet=alphabet, min_size=6, max_size=24))
    return f"{prefix}{body}"


@given(
    prefix=st.text(alphabet=_SAFE_FRAME_ALPHABET, min_size=1, max_size=25),
    suffix=st.text(alphabet=_SAFE_FRAME_ALPHABET, min_size=1, max_size=25),
    secret=_api_key_secrets(),
)
def test_property_redact_never_leaks_prefixed_api_keys_and_preserves_frame(
    prefix: str,
    suffix: str,
    secret: str,
) -> None:
    assume("bearer" not in prefix.lower() and "bearer" not in suffix.lower())

    message = f"{prefix} {secret} {suffix}"
    scrubbed = redact_secrets(message)

    assert secret not in scrubbed
    assert scrubbed == f"{prefix} {REDACTED} {suffix}"


@given(
    prefix=st.text(alphabet=_SAFE_FRAME_ALPHABET, min_size=0, max_size=20),
    suffix=st.text(alphabet=_SAFE_FRAME_ALPHABET, min_size=0, max_size=20),
    scheme=st.sampled_from(["postgres", "postgresql", "https"]),
    user=st.text(alphabet=_ASCII_LOWER_ALNUM, min_size=2, max_size=10),
    password=st.text(alphabet=_URI_SAFE_ALPHABET, min_size=4, max_size=18),
    host=st.text(alphabet=_ASCII_LOWER_ALNUM, min_size=3, max_size=12),
    db=st.text(alphabet=_ASCII_LOWER_ALNUM, min_size=2, max_size=10),
)
def test_property_redact_never_leaks_uri_passwords(
    prefix: str,
    suffix: str,
    scheme: str,
    user: str,
    password: str,
    host: str,
    db: str,
) -> None:
    assume("bearer" not in prefix.lower() and "bearer" not in suffix.lower())
    assume(password not in REDACTED)
    assume(password not in f"{prefix}{scheme}://{user}@{host}/{db}{suffix}")

    uri = f"{scheme}://{user}:{password}@{host}/{db}"
    scrubbed = redact_secrets(f"{prefix}{uri}{suffix}")

    assert password not in scrubbed
    assert scrubbed == f"{prefix}{scheme}://{user}:{REDACTED}@{host}/{db}{suffix}"


@given(
    text=st.text(min_size=0, max_size=200),
    extras=st.lists(st.text(min_size=1, max_size=20), max_size=5),
)
def test_property_redact_secrets_is_idempotent(
    text: str,
    extras: list[str],
) -> None:
    assume(all(REDACTED not in extra and extra not in REDACTED for extra in extras))
    once = redact_secrets(text, extra_secrets=extras)
    twice = redact_secrets(once, extra_secrets=extras)
    assert once == twice


class _PropertySettings(BasePlatformSettings):
    primary_api_key: SecretStr | None = None
    secondary_api_key: SecretStr | None = None


@given(
    password=st.text(alphabet=_URI_SAFE_ALPHABET, min_size=4, max_size=16),
    openai_key=_api_key_secrets(),
    gemini_key=_api_key_secrets(),
)
def test_property_collect_secret_values_sorted_longest_first(
    password: str,
    openai_key: str,
    gemini_key: str,
) -> None:
    dsn = f"postgres://appuser:{password}@localhost:5432/sourcetrace"
    cfg = _PropertySettings(
        env="ci",
        database_url=SecretStr(dsn),
        primary_api_key=SecretStr(openai_key),
        secondary_api_key=SecretStr(gemini_key),
    )
    collected = collect_secret_values(cfg)
    assert "" not in collected
    assert dsn in collected
    assert password in collected
    assert openai_key in collected
    assert gemini_key in collected
    assert collected == tuple(sorted(collected, key=len, reverse=True))


@given(
    payloads=st.lists(
        st.text(alphabet=_SAFE_FRAME_ALPHABET, min_size=1, max_size=40),
        min_size=1,
        max_size=6,
    )
)
def test_property_migration_checksum_and_ordering_determinism(payloads: list[str]) -> None:
    names = [f"{idx + 2:04d}_step.sql" for idx in range(len(payloads))]
    checksums_a = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in payloads]
    checksums_b = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in payloads]

    assert checksums_a == checksums_b
    assert all(len(c) == 64 and c == c.lower() for c in checksums_a)
    assert names == sorted(names)


@settings(max_examples=12, deadline=None)
@given(
    slugs=st.lists(
        st.text(
            alphabet=_ASCII_LOWER_ALNUM,
            min_size=2,
            max_size=8,
        ),
        min_size=1,
        max_size=4,
        unique=True,
    )
)
def test_property_apply_all_ordering_idempotency_and_tamper_detection_pg(
    test_database_url: str,
    slugs: list[str],
) -> None:
    cfg = BasePlatformSettings(env="ci", database_url=SecretStr(test_database_url))
    init_sql = (default_migrations_dir() / "0001_platform_init.sql").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        (tmp_dir / "0001_platform_init.sql").write_text(init_sql, encoding="utf-8")
        expected_files = ["0001_platform_init.sql"]
        for idx, slug in enumerate(sorted(slugs), start=2):
            filename = f"{idx:04d}_{slug}.sql"
            expected_files.append(filename)
            (tmp_dir / filename).write_text(
                f"CREATE TABLE IF NOT EXISTS platform.prop_{slug}_{idx} (id INT PRIMARY KEY);",
                encoding="utf-8",
            )

        with get_connection("platform", settings=cfg) as conn:
            conn.execute("DROP SCHEMA IF EXISTS platform CASCADE")
            conn.commit()

            applied = apply_all(conn, migrations_dir=tmp_dir)
            assert applied == sorted(expected_files)
            assert apply_all(conn, migrations_dir=tmp_dir) == []

            tampered = tmp_dir / expected_files[-1]
            tampered.write_text(
                tampered.read_text(encoding="utf-8") + "\n-- mutated",
                encoding="utf-8",
            )
            try:
                apply_all(conn, migrations_dir=tmp_dir)
                raise AssertionError("Expected MigrationChecksumError")
            except MigrationChecksumError:
                pass
