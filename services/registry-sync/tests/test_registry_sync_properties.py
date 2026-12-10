import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import httpx
import respx
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from pydantic import SecretStr

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import normalize_cik, normalize_company_name, normalize_company_number
from registry_sync.runner import run_sync
from registry_sync.sources.companies_house import parse_companies_house_company
from registry_sync.sources.edgar import parse_edgar_company_facts
from sourcetrace_platform.db import get_connection


@given(name=st.text(min_size=0, max_size=120))
def test_property_normalize_company_name_is_deterministic_and_idempotent(name: str) -> None:
    once = normalize_company_name(name)
    twice = normalize_company_name(once)
    assert once == twice
    assert once == once.strip()
    assert "  " not in once
    assert once == once.casefold()


@given(cik_int=st.integers(min_value=1, max_value=9_999_999_999))
def test_property_normalize_cik_is_ten_digits_and_idempotent(cik_int: int) -> None:
    padded = normalize_cik(cik_int)
    assert len(padded) == 10
    assert padded.isdigit()
    assert normalize_cik(padded) == padded
    assert normalize_cik(f"CIK{padded}") == padded


@given(
    raw_num=st.one_of(
        st.integers(min_value=1, max_value=99_999_999).map(str),
        st.tuples(
            st.sampled_from(["SC", "NI", "OC", "SO", "NC", "sc", "ni"]),
            st.integers(min_value=0, max_value=999_999).map(lambda n: f"{n:06d}"),
        ).map(lambda pair: f"{pair[0]}{pair[1]}"),
    )
)
def test_property_normalize_company_number_eight_chars_and_idempotent(raw_num: str) -> None:
    normalized = normalize_company_number(raw_num)
    assert len(normalized) == 8
    assert normalized == normalized.upper()
    assert normalize_company_number(normalized) == normalized


_EDGAR_RESERVED_KEYS = frozenset(
    {
        "cik",
        "entityName",
        "facts",
        "units",
        "val",
        "accn",
        "form",
        "filed",
        "start",
        "end",
        "fy",
        "fp",
    }
)
_CH_RESERVED_KEYS = frozenset(
    {
        "company_number",
        "company_name",
        "company_status",
        "type",
        "date_of_creation",
        "sic_codes",
        "registered_office_address",
        "country",
        "locality",
    }
)
_SAFE_EXTRA_KEY_STRATEGY = st.text(
    alphabet=st.characters(
        whitelist_categories=("Ll", "Lu", "Nd"),
        min_codepoint=65,
        max_codepoint=122,
    ),
    min_size=1,
    max_size=24,
).filter(lambda k: k not in _EDGAR_RESERVED_KEYS and k not in _CH_RESERVED_KEYS)
_CANARY_VALUE_STRATEGY = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
    min_size=12,
    max_size=24,
).map(lambda s: f"CANARY_PII_{s}")


@hypothesis_settings(max_examples=40)
@given(
    extra_top=st.dictionaries(
        _SAFE_EXTRA_KEY_STRATEGY, _CANARY_VALUE_STRATEGY, min_size=1, max_size=5
    ),
    extra_fact=st.dictionaries(
        _SAFE_EXTRA_KEY_STRATEGY, _CANARY_VALUE_STRATEGY, min_size=1, max_size=5
    ),
)
def test_property_edgar_canary_pii_stripping_across_arbitrary_extra_keys(
    extra_top: dict[str, str],
    extra_fact: dict[str, str],
) -> None:
    payload: dict[str, object] = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        **extra_top,
        "facts": {
            "us-gaap": {
                "Assets": {
                    **extra_top,
                    "units": {
                        "USD": [
                            {
                                "end": "2024-09-28",
                                "val": 1000,
                                "accn": "0000320193-24-000123",
                                "form": "10-K",
                                "filed": "2024-11-01",
                                **extra_fact,
                            }
                        ]
                    },
                }
            }
        },
    }
    company, facts, _ = parse_edgar_company_facts(
        json.dumps(payload).encode("utf-8"),
        expected_cik10="0000320193",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        payload_hash="a" * 64,
        allowlisted_concepts=frozenset({"Assets"}),
    )
    serialized = repr(asdict(company)) + repr([asdict(f) for f in facts])
    for canary in [*extra_top.values(), *extra_fact.values()]:
        assert canary not in serialized


@hypothesis_settings(max_examples=40)
@given(
    extra_top=st.dictionaries(
        _SAFE_EXTRA_KEY_STRATEGY, _CANARY_VALUE_STRATEGY, min_size=1, max_size=5
    ),
    extra_addr=st.dictionaries(
        _SAFE_EXTRA_KEY_STRATEGY, _CANARY_VALUE_STRATEGY, min_size=1, max_size=5
    ),
)
def test_property_companies_house_canary_pii_stripping_across_arbitrary_extra_keys(
    extra_top: dict[str, str],
    extra_addr: dict[str, str],
) -> None:
    payload: dict[str, object] = {
        "company_number": "00102498",
        "company_name": "BP p.l.c.",
        "company_status": "active",
        "type": "plc",
        **extra_top,
        "registered_office_address": {
            "country": "United Kingdom",
            "locality": "London",
            "address_line_1": "CANARY_ADDR_LINE_1",
            "address_line_2": "CANARY_ADDR_LINE_2",
            "postal_code": "CANARY_POSTAL",
            **extra_addr,
        },
    }
    company = parse_companies_house_company(
        json.dumps(payload).encode("utf-8"),
        expected_company_number="00102498",
        source_url="https://api.company-information.service.gov.uk/company/00102498",
        payload_hash="b" * 64,
    )
    serialized = repr(asdict(company))
    for canary in [
        "CANARY_ADDR_LINE_1",
        "CANARY_ADDR_LINE_2",
        "CANARY_POSTAL",
        *extra_top.values(),
        *extra_addr.values(),
    ]:
        assert canary not in serialized


@hypothesis_settings(max_examples=20, deadline=None)
@given(
    outcomes=st.lists(
        st.sampled_from(["ok", "unchanged", "error_500", "error_429"]),
        min_size=1,
        max_size=5,
    )
)
def test_property_sync_count_conservation_across_outcomes(
    test_database_url: str,
    outcomes: list[str],
) -> None:
    prev_db = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = test_database_url
    try:
        ciks = [f"{1000 + i:010d}" for i in range(len(outcomes))]

        watchlist_lines = ["entities:"]
        for cik in ciks:
            watchlist_lines.append("  - source: sec_edgar")
            watchlist_lines.append(f'    external_id: "{cik}"')
        watchlist_lines.extend(["xbrl_concepts:", "  - Assets"])

        settings = RegistrySyncSettings(
            _env_file=None,
            env="ci",
            database_url=SecretStr(test_database_url),
            sec_user_agent=SecretStr("SourceTrace prop@example.com"),
            sec_max_rps=1000.0,
        )
        with get_connection("registry_sync", settings=settings) as conn:
            conn.execute(
                "TRUNCATE TABLE registry_sync.company_facts, registry_sync.companies, "
                "registry_sync.watermarks, registry_sync.sync_status RESTART IDENTITY CASCADE"
            )
            conn.commit()

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch("tenacity.nap.time.sleep", lambda _: None),
            respx.mock(assert_all_called=False) as mock,
        ):
            watchlist_path = Path(tmp_dir) / "watchlist.yaml"
            watchlist_path.write_text("\n".join(watchlist_lines), encoding="utf-8")

            for idx, (cik, outcome) in enumerate(zip(ciks, outcomes, strict=True)):
                url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
                if outcome == "ok":
                    body = json.dumps(
                        {
                            "cik": int(cik),
                            "entityName": f"Corp {idx} Inc.",
                            "facts": {},
                        }
                    ).encode("utf-8")
                    mock.get(url).mock(return_value=httpx.Response(200, content=body))
                elif outcome == "unchanged":
                    mock.get(url).mock(return_value=httpx.Response(304))
                elif outcome == "error_500":
                    mock.get(url).mock(return_value=httpx.Response(500))
                else:
                    mock.get(url).mock(
                        return_value=httpx.Response(429, headers={"Retry-After": "0"})
                    )

            summary = run_sync(
                source="sec_edgar",
                settings=settings,
                watchlist_path=watchlist_path,
            )

        assert (
            summary.entities_requested
            == summary.entities_succeeded
            + summary.entities_skipped_unchanged
            + summary.entities_failed
        )
        if summary.entities_failed == 0:
            assert summary.status == "completed"
        elif summary.entities_succeeded + summary.entities_skipped_unchanged == 0:
            assert summary.status == "failed"
        else:
            assert summary.status == "partial"
    finally:
        if prev_db is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_db
