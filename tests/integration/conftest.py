import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import psycopg
import pytest
import respx
from e2e_recordings import (
    REGISTRY_COMPANIES_HOUSE,
    REGISTRY_EDGAR,
    build_golden_response,
    companies_house_profile,
    edgar_companyfacts,
)
from psycopg import sql

from sourcetrace_platform.db import close_pools

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO_ROOT / "fixtures" / "golden_bench"
LEDGER_DIR = REPO_ROOT / "fixtures" / "messy_ledger"
DEFAULT_DSN = "postgres://postgres:postgres@localhost:5432/sourcetrace_e2e"
RECORDED_DOC_IDS = (
    "45bed9bca68f0ca5389d5b5e3dae2ffd8fc490ec1c3cb26e318c0cb80f9c3829",
    "12d7e934f9caf7d503550141ec07cc6b9623b4d1a8f3dce29d6993e8b13e543b",
    "71fb54cac96ce3653c11e99d297cfec7518be2b589a90c15d9d073dfd5905bd9",
)


def _unique_dsns() -> tuple[str, str, str]:
    """Return (dsn, admin_dsn, db_name) for a database that only this session owns."""
    parts = urlsplit(os.environ.get("DATABASE_URL") or DEFAULT_DSN)
    base_name = parts.path.lstrip("/") or "sourcetrace_e2e"
    db_name = f"{base_name}_{uuid.uuid4().hex[:10]}"
    admin_dsn = os.environ.get("ADMIN_DATABASE_URL") or urlunsplit(parts._replace(path="/postgres"))
    return urlunsplit(parts._replace(path=f"/{db_name}")), admin_dsn, db_name


def _drop(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (db_name,),
        )
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


@pytest.fixture(scope="session")
def e2e_dsn() -> Iterator[str]:
    dsn, admin_dsn, db_name = _unique_dsns()
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
    try:
        yield dsn
    finally:
        close_pools()
        _drop(admin_dsn, db_name)


@pytest.fixture(scope="session")
def e2e_env(e2e_dsn: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Point every service at the throwaway database and an isolated data tree."""
    root = tmp_path_factory.mktemp("e2e")
    values = {
        "ENV": "ci",
        "DATABASE_URL": e2e_dsn,
        "DATA_DIR": str(root / "data"),
        "LOG_LEVEL": "WARNING",
        "OPENAI_API_KEY": "sk-test-e2e-placeholder",  # gitleaks:allow
        "LLM_PROVIDER": "openai",
        "LLM_MODEL": "gpt-4o-mini",
        "SEC_USER_AGENT": "SourceTraceE2E/1.0 e2e-role@example.test",
        "COMPANIES_HOUSE_API_KEY": "ch-e2e-placeholder-key",  # gitleaks:allow
        "SEC_MAX_RPS": "1000",
        "CH_MAX_PER_5MIN": "1000",
        "DIST_DIR": str(root / "dist"),
        "BUILD_DIR": str(root / "build"),
        "SITE_BASE_URL": "https://proof.example.test",
        "ARTIFACTS_DIR": str(root / "bench"),
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(REPO_ROOT)
        for key in ("GOOGLE_SERVICE_ACCOUNT_JSON", "GOOGLE_SHEET_ID", "ADMIN_DATABASE_URL"):
            mp.delenv(key, raising=False)
        for key, value in values.items():
            mp.setenv(key, value)
        yield root


def _responses_envelope(text: str) -> dict[str, object]:
    return {
        "id": "resp_e2e",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [
            {
                "id": "msg_e2e",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 400,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 150,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 550,
        },
    }


def _user_text(body: dict[str, object]) -> str:
    items = body["input"]
    assert isinstance(items, list)
    user = [i for i in items if isinstance(i, dict) and i.get("role") == "user"]
    content = user[-1]["content"]
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content)
    return str(content)


def llm_side_effect(request: httpx.Request) -> httpx.Response:
    """Answer extraction prompts from the recordings and entity tie-breaks with the top hit."""
    user_text = _user_text(json.loads(request.content))
    if user_text.lstrip().startswith("{") and '"candidates"' in user_text:
        payload = json.loads(user_text)
        candidates = payload["candidates"]
        decision = {
            "selected_entity_id": int(candidates[0]["entity_id"]) if candidates else None,
            "confidence": 0.91,
            "rationale": "Selected top registry candidate",
        }
        return httpx.Response(200, json=_responses_envelope(json.dumps(decision)))
    parsed = build_golden_response(user_text)
    return httpx.Response(200, json=_responses_envelope(parsed.model_dump_json()))


def mock_network(mock: respx.MockRouter) -> None:
    """Install every recorded HTTP response the offline pipeline needs."""
    mock.post("https://api.openai.com/v1/responses").mock(side_effect=llm_side_effect)
    for cik, name in REGISTRY_EDGAR:
        mock.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").mock(
            return_value=httpx.Response(
                200,
                content=json.dumps(edgar_companyfacts(cik, name)).encode(),
                headers={"ETag": f'"sec-{cik}"'},
            )
        )
    for number, name in REGISTRY_COMPANIES_HOUSE:
        mock.get(f"https://api.company-information.service.gov.uk/company/{number}").mock(
            return_value=httpx.Response(
                200,
                content=json.dumps(companies_house_profile(number, name)).encode(),
                headers={"ETag": f'"ch-{number}"'},
            )
        )


@pytest.fixture(autouse=True)
def _reset_llm_adapter_process_state() -> Iterator[None]:
    """Circuit breakers and Muse format memory are per-process; isolate every test."""
    from llm_adapter.breaker import reset_breakers
    from llm_adapter.drivers import reset_muse_format_memory

    reset_breakers()
    reset_muse_format_memory()
    yield
    reset_breakers()
    reset_muse_format_memory()
