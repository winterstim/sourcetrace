from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name: str) -> dict[str, Any]:
    loaded = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # YAML 1.1 reads the bare key `on` as the boolean True.
    return workflow.get("on") or workflow[True]  # type: ignore[no-any-return]


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if step.get("name") == name)


def test_ci_can_read_pull_requests_for_the_secret_scan() -> None:
    permissions = _load("ci.yml")["permissions"]
    assert permissions["contents"] == "read"
    assert permissions["pull-requests"] == "read"


def test_daily_pipeline_runs_daily_and_by_hand_with_time_limits() -> None:
    workflow = _load("daily-pipeline.yml")
    assert _triggers(workflow) == {
        "schedule": [{"cron": "17 5 * * *"}],
        "workflow_dispatch": None,
    }
    build = workflow["jobs"]["build"]
    assert build["timeout-minutes"] == 45
    assert _step(build, "Extract and verify values")["timeout-minutes"] <= 30


def test_extract_step_uses_the_configured_free_tier_provider() -> None:
    build = _load("daily-pipeline.yml")["jobs"]["build"]
    step = _step(build, "Extract and verify values")
    env = step["env"]
    assert env["LLM_PROVIDER"] == "${{ vars.LLM_PROVIDER || 'google' }}"
    assert env["LLM_MODEL"] == "${{ vars.LLM_MODEL || 'gemini-3.1-flash-lite' }}"
    assert env["LLM_API_KEY"] == "${{ secrets.LLM_API_KEY }}"
    assert env["LLM_BASE_URL"] == "${{ vars.LLM_BASE_URL }}"
    assert env["EXTRACT_REQUESTS_PER_MINUTE"] == "9"
    assert env["EXTRACT_RETRY_MAX_TOTAL_WAIT_S"] == "300"
    assert not [key for key in env if key.endswith("_API_KEY") and key != "LLM_API_KEY"]


def test_no_step_asks_for_provider_keys_the_repo_does_not_have() -> None:
    text = (WORKFLOWS / "daily-pipeline.yml").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" not in text
    assert "ANTHROPIC_API_KEY" not in text


def test_a_failed_extraction_still_builds_and_deploys_then_fails_the_run() -> None:
    workflow = _load("daily-pipeline.yml")
    build = workflow["jobs"]["build"]
    extract = _step(build, "Extract and verify values")
    assert extract["continue-on-error"] is True
    assert build["outputs"]["extract_outcome"] == "${{ steps.extract.outcome }}"
    names = [step.get("name") for step in build["steps"]]
    assert names.index("Extract and verify values") < names.index("Build the site and workbook")
    status = workflow["jobs"]["extract-status"]
    assert set(status["needs"]) == {"build", "publish"}
    assert "extract_outcome == 'failure'" in status["if"]
    assert workflow["jobs"]["publish"]["needs"] == "build"


def test_report_steps_get_the_sec_user_agent_and_sheet_failures_do_not_block_deploy() -> None:
    build = _load("daily-pipeline.yml")["jobs"]["build"]
    site = _step(build, "Build the site and workbook")
    assert site["env"]["SEC_USER_AGENT"] == "${{ secrets.SEC_USER_AGENT }}"
    assert "--skip-sheets" in site["run"]
    sheet = _step(build, "Publish the Google Sheet")
    assert sheet["continue-on-error"] is True
    assert sheet["env"]["SEC_USER_AGENT"] == "${{ secrets.SEC_USER_AGENT }}"
    names = [step.get("name") for step in build["steps"]]
    assert names.index("Upload site") < names.index("Publish the Google Sheet")


def test_stored_values_are_revalidated_before_extraction() -> None:
    build = _load("daily-pipeline.yml")["jobs"]["build"]
    names = [step.get("name") for step in build["steps"]]
    assert names.index("Revalidate stored values") < names.index("Extract and verify values")
    revalidate = _step(build, "Revalidate stored values")
    assert revalidate["run"] == "uv run python -m extract revalidate"
    assert set(revalidate["env"]) == {"ENV", "DATABASE_URL"}
    assert revalidate["env"]["DATABASE_URL"] == "${{ secrets.DATABASE_URL }}"
    assert "extract" not in revalidate["env"]
    assert not revalidate.get("continue-on-error")
    assert names.index("Revalidate stored values") > names.index("Sync company registries")
