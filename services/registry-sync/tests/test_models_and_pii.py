import json
from dataclasses import asdict
from pathlib import Path

import pytest

from registry_sync.config import RegistrySyncSettings, WatchlistConfig, load_watchlist
from registry_sync.models import (
    EdgarFactItem,
    PayloadValidationError,
    UnsafeSourceUrlError,
    normalize_cik,
    normalize_company_name,
    normalize_company_number,
    validate_accession_number,
    validate_source_url,
)
from registry_sync.runner import resolve_sync_targets
from registry_sync.sources.companies_house import parse_companies_house_company
from registry_sync.sources.edgar import parse_edgar_company_facts


def test_watchlist_contains_five_sec_five_ch_and_four_concepts() -> None:
    watchlist = load_watchlist()
    all_targets = watchlist.to_targets("all")
    sec_targets = watchlist.to_targets("sec_edgar")
    ch_targets = watchlist.to_targets("companies_house")
    assert len(all_targets) == 10
    assert len(sec_targets) == 5
    assert len(ch_targets) == 5
    assert all(len(t.external_id) == 10 and t.external_id.isdigit() for t in sec_targets)
    assert all(len(t.external_id) == 8 for t in ch_targets)
    assert set(watchlist.xbrl_concepts) == {
        "Revenues",
        "Assets",
        "NetIncomeLoss",
        "EntityCommonStockSharesOutstanding",
    }


def test_watchlist_validation_rejects_empty_invalid_or_extra_fields(tmp_path: Path) -> None:
    valid_path = tmp_path / "watchlist.yaml"
    valid_path.write_text(
        "\n".join(
            [
                "entities:",
                "  - source: sec_edgar",
                '    external_id: "320193"',
                "  - source: sec_edgar",
                '    external_id: "CIK0000320193"',
                "  - source: companies_house",
                '    external_id: "102498"',
                "xbrl_concepts:",
                "  - '  Assets  '",
                "  - ''",
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_watchlist(valid_path)
    assert loaded.xbrl_concepts == ["Assets"]
    assert len(loaded.to_targets("all")) == 2
    assert [t.external_id for t in loaded.to_targets("sec_edgar")] == ["0000320193"]
    assert [t.external_id for t in loaded.to_targets("companies_house")] == ["00102498"]

    with pytest.raises(ValueError):
        WatchlistConfig.model_validate({"entities": [], "xbrl_concepts": ["Assets"]})
    with pytest.raises(ValueError):
        WatchlistConfig.model_validate(
            {
                "entities": [{"source": "sec_edgar", "external_id": "320193"}],
                "xbrl_concepts": ["   "],
            }
        )
    with pytest.raises(ValueError):
        WatchlistConfig.model_validate(
            {
                "entities": [{"source": "sec_edgar", "external_id": "320193", "extra_key": "bad"}],
                "xbrl_concepts": ["Assets"],
            }
        )
    with pytest.raises(ValueError):
        WatchlistConfig.model_validate(
            {
                "entities": [{"source": "sec_edgar", "external_id": "320193"}],
                "xbrl_concepts": ["Assets"],
                "unexpected": True,
            }
        )


def test_edgar_parser_strips_canary_pii_and_non_allowlisted_concepts() -> None:
    canary_tokens = [
        "CANARY_OFFICER_JANE_DOE",
        "CANARY_1975_04_12",
        "CANARY_123_RESIDENTIAL_LANE",
        "CANARY_APT_9C",
        "CANARY_90210",
        "canary.personal@example.com",
        "CANARY_UNLISTED_CONCEPT_SECRET",
    ]
    payload = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "officers": [
            {
                "name": "CANARY_OFFICER_JANE_DOE",
                "date_of_birth": "CANARY_1975_04_12",
                "email": "canary.personal@example.com",
            }
        ],
        "address_line_1": "CANARY_123_RESIDENTIAL_LANE",
        "address_line_2": "CANARY_APT_9C",
        "postal_code": "CANARY_90210",
        "facts": {
            "dei": {
                "EntityAddressLine1": {"units": {"pure": [{"val": "CANARY_123_RESIDENTIAL_LANE"}]}},
                "EntityCommonStockSharesOutstanding": {
                    "officers": ["CANARY_OFFICER_JANE_DOE"],
                    "units": {
                        "shares": [
                            {
                                "end": "2024-09-28",
                                "val": 15115823000,
                                "accn": "0000320193-24-000123",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2024-11-01",
                                "officer_name": "CANARY_OFFICER_JANE_DOE",
                                "address_line_1": "CANARY_123_RESIDENTIAL_LANE",
                                "address_line_2": "CANARY_APT_9C",
                                "postal_code": "CANARY_90210",
                                "dob": "CANARY_1975_04_12",
                            }
                        ]
                    },
                },
            },
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-10-01",
                                "end": "2024-09-28",
                                "val": 391035000000,
                                "accn": "0000320193-24-000123",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2024-11-01",
                                "email": "canary.personal@example.com",
                            }
                        ]
                    }
                },
                "SecretExecutiveComp": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-09-28",
                                "val": 999,
                                "accn": "0000320193-24-000123",
                                "form": "10-K",
                                "filed": "2024-11-01",
                                "note": "CANARY_UNLISTED_CONCEPT_SECRET",
                            }
                        ]
                    }
                },
            },
        },
    }
    raw_bytes = json.dumps(payload).encode("utf-8")
    company, facts, max_filed = parse_edgar_company_facts(
        raw_bytes,
        expected_cik10="0000320193",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        payload_hash="a" * 64,
        allowlisted_concepts=frozenset(
            {"Revenues", "Assets", "NetIncomeLoss", "EntityCommonStockSharesOutstanding"}
        ),
    )

    assert company.external_id == "0000320193"
    assert company.normalized_name == "apple"
    assert len(facts) == 2
    assert {f.concept for f in facts} == {"Revenues", "EntityCommonStockSharesOutstanding"}
    assert max_filed is not None and max_filed.isoformat() == "2024-11-01"

    serialized = repr(asdict(company)) + repr([asdict(f) for f in facts])
    for canary in canary_tokens:
        assert canary not in serialized


def test_companies_house_parser_strips_all_canary_pii_fields() -> None:
    canary_tokens = [
        "CANARY_42_PRIVATE_ROAD",
        "CANARY_FLAT_2B",
        "SW1A 1AA",
        "CANARY_DIRECTOR_JOHN_SMITH",
        "1972-08-19",
        "director.personal@example.co.uk",
        "CANARY_PSC_NAME",
    ]
    payload = {
        "company_number": "102498",
        "company_name": "BP p.l.c.",
        "company_status": "active",
        "type": "plc",
        "date_of_creation": "1909-04-14",
        "sic_codes": ["06100"],
        "officers": [{"name": "CANARY_DIRECTOR_JOHN_SMITH", "date_of_birth": "1972-08-19"}],
        "persons_with_significant_control": [{"name": "CANARY_PSC_NAME"}],
        "email": "director.personal@example.co.uk",
        "registered_office_address": {
            "address_line_1": "CANARY_42_PRIVATE_ROAD",
            "address_line_2": "CANARY_FLAT_2B",
            "postal_code": "SW1A 1AA",
            "country": "United Kingdom",
            "locality": "London",
        },
    }
    company = parse_companies_house_company(
        json.dumps(payload).encode("utf-8"),
        expected_company_number="00102498",
        source_url="https://api.company-information.service.gov.uk/company/00102498",
        payload_hash="b" * 64,
    )

    assert company.external_id == "00102498"
    assert company.normalized_name == "bp"
    assert company.registered_country == "United Kingdom"
    assert company.registered_locality == "London"

    serialized = repr(asdict(company))
    for canary in canary_tokens:
        assert canary not in serialized


def test_normalization_and_validation_helpers() -> None:
    assert normalize_cik(320193) == "0000320193"
    assert normalize_cik("CIK320193") == "0000320193"
    assert normalize_cik("  cik 320193  ") == "0000320193"
    assert normalize_cik("0000789019") == "0000789019"
    for bad_cik in ("0", "0000000000", "-5", "abc", "12345678901", "", "١٢٣", True):
        with pytest.raises(ValueError):
            normalize_cik(bad_cik)  # type: ignore[arg-type]

    assert normalize_company_number("102498") == "00102498"
    assert normalize_company_number("sc123456") == "SC123456"
    assert normalize_company_number("  ni012345 ") == "NI012345"
    for bad_ch in (
        "",
        "0",
        "00000000",
        "TOOLONG123",
        "12-34",
        "S123456",
        "ABC12345",
        "SC12345",
        "\u0661\u0662\u0663\u0664\u0665\u0666",
        "SC\u0661\u0662\u0663\u0664\u0665\u0666",
    ):
        with pytest.raises(ValueError):
            normalize_company_number(bad_ch)

    assert validate_accession_number("0000320193-24-000123") == "0000320193-24-000123"
    for bad_accn in (
        "invalid",
        "0000320193-24-00012",
        "000032019324000123",
        "",
        "\u0660\u0660\u0660\u0660\u0663\u0662\u0660\u0661\u0669\u0663-"
        "\u0662\u0664-\u0660\u0660\u0660\u0661\u0662\u0663",
    ):
        with pytest.raises(ValueError):
            validate_accession_number(bad_accn)

    with pytest.raises(ValueError, match="finite"):
        EdgarFactItem.model_validate(
            {
                "val": "NaN",
                "accn": "0000320193-24-000123",
                "form": "10-K",
                "filed": "2024-11-01",
                "end": "2024-09-28",
            }
        )
    with pytest.raises(ValueError, match="empty"):
        EdgarFactItem.model_validate(
            {
                "val": "10",
                "accn": "0000320193-24-000123",
                "form": "   ",
                "filed": "2024-11-01",
                "end": "2024-09-28",
            }
        )

    assert (
        validate_source_url(
            "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            frozenset({"data.sec.gov"}),
        )
        == "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"
    )
    for bad_url in (
        "http://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        "https://evil.example.com/companyfacts.json",
        "https://user:pass@data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
    ):
        with pytest.raises(UnsafeSourceUrlError):
            validate_source_url(bad_url, frozenset({"data.sec.gov"}))


def test_normalize_company_name_cases() -> None:
    assert normalize_company_name("Apple Inc.") == "apple"
    assert normalize_company_name("APPLE, INCORPORATED") == "apple"
    assert normalize_company_name("Microsoft Corporation") == "microsoft"
    assert normalize_company_name("BP p.l.c.") == "bp"
    assert normalize_company_name("Shell Public Limited Company") == "shell"
    assert normalize_company_name("Acme Co., Ltd.") == "acme"
    assert normalize_company_name("Northwind & Sons LLC") == "northwind and sons"
    assert (
        normalize_company_name("O\u2019Connor_Holdings Limited Liability Company")
        == "oconnor holdings"
    )
    assert normalize_company_name("Limited") == "limited"
    assert normalize_company_name("  ---  ") == ""
    assert normalize_company_name("  \uff21\uff30\uff30\uff2c\uff25  Inc. ") == "apple"


def test_edgar_rejects_bad_accn_and_cik_mismatch() -> None:
    bad_accn_payload = {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-09-28",
                                "val": 100,
                                "accn": "NOT-AN-ACCN",
                                "form": "10-K",
                                "filed": "2024-11-01",
                            }
                        ]
                    }
                }
            }
        },
    }
    with pytest.raises(PayloadValidationError):
        parse_edgar_company_facts(
            json.dumps(bad_accn_payload).encode("utf-8"),
            expected_cik10="0000320193",
            source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            payload_hash="a" * 64,
            allowlisted_concepts=frozenset({"Assets"}),
        )

    mismatch_payload = {"cik": 789019, "entityName": "Microsoft", "facts": {}}
    with pytest.raises(PayloadValidationError, match="CIK mismatch"):
        parse_edgar_company_facts(
            json.dumps(mismatch_payload).encode("utf-8"),
            expected_cik10="0000320193",
            source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            payload_hash="a" * 64,
            allowlisted_concepts=frozenset({"Assets"}),
        )

    empty_name_payload = {"cik": 320193, "entityName": "   ", "facts": None}
    with pytest.raises(PayloadValidationError):
        parse_edgar_company_facts(
            json.dumps(empty_name_payload).encode("utf-8"),
            expected_cik10="0000320193",
            source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            payload_hash="a" * 64,
            allowlisted_concepts=frozenset({"Assets"}),
        )


def test_companies_house_rejects_invalid_json_mismatch_and_empty_fields() -> None:
    url = "https://api.company-information.service.gov.uk/company/00102498"
    with pytest.raises(PayloadValidationError):
        parse_companies_house_company(
            b"{not-valid-json",
            expected_company_number="00102498",
            source_url=url,
            payload_hash="b" * 64,
        )

    with pytest.raises(PayloadValidationError, match="mismatch"):
        parse_companies_house_company(
            json.dumps(
                {
                    "company_number": "00041424",
                    "company_name": "Unilever PLC",
                    "company_status": "active",
                }
            ).encode("utf-8"),
            expected_company_number="00102498",
            source_url=url,
            payload_hash="b" * 64,
        )

    with pytest.raises(PayloadValidationError):
        parse_companies_house_company(
            json.dumps(
                {
                    "company_number": "00102498",
                    "company_name": "   ",
                    "company_status": "active",
                }
            ).encode("utf-8"),
            expected_company_number="00102498",
            source_url=url,
            payload_hash="b" * 64,
        )

    with pytest.raises(PayloadValidationError):
        parse_companies_house_company(
            json.dumps(
                {
                    "company_number": "00102498",
                    "company_name": "BP p.l.c.",
                    "company_status": "active",
                    "sic_codes": "06100",
                }
            ).encode("utf-8"),
            expected_company_number="00102498",
            source_url=url,
            payload_hash="b" * 64,
        )


def test_settings_validate_rate_limits() -> None:
    with pytest.raises(ValueError, match="sec_max_rps"):
        RegistrySyncSettings(_env_file=None, database_url="postgres://u:p@h/db", sec_max_rps=0.0)
    with pytest.raises(ValueError, match="sec_max_rps"):
        RegistrySyncSettings(
            _env_file=None, database_url="postgres://u:p@h/db", sec_max_rps=float("inf")
        )
    with pytest.raises(ValueError, match="ch_max_per_5min"):
        RegistrySyncSettings(_env_file=None, database_url="postgres://u:p@h/db", ch_max_per_5min=0)
    with pytest.raises(ValueError, match="max_response_bytes"):
        RegistrySyncSettings(
            _env_file=None, database_url="postgres://u:p@h/db", max_response_bytes=0
        )


def test_resolve_sync_targets_filters_and_deduplication() -> None:
    with pytest.raises(ValueError, match="--cik cannot be combined"):
        resolve_sync_targets(source="companies_house", ciks=["320193"])
    with pytest.raises(ValueError, match="--company-number cannot be combined"):
        resolve_sync_targets(source="sec_edgar", company_numbers=["00102498"])

    targets, concepts = resolve_sync_targets(
        source="all",
        ciks=["320193", "CIK0000320193"],
        company_numbers=["102498", "00102498"],
    )
    assert [(t.source, t.external_id) for t in targets] == [
        ("sec_edgar", "0000320193"),
        ("companies_house", "00102498"),
    ]
    assert concepts == frozenset(
        {"Revenues", "Assets", "NetIncomeLoss", "EntityCommonStockSharesOutstanding"}
    )
