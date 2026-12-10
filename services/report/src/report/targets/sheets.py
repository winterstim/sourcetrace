from report.gates import GateFailure, check_site_base_url, scan_sheets
from report.sheets import sync_sheets
from report.targets.base import BuildContext, Target


def _stage(ctx: BuildContext) -> None:
    del ctx


def _gate(ctx: BuildContext) -> list[GateFailure]:
    return [
        *check_site_base_url(ctx.settings.env, ctx.settings.site_base_url),
        *scan_sheets(ctx.sheets, ctx.policy),
    ]


def _publish(ctx: BuildContext) -> None:
    sync_sheets(
        ctx.sheets,
        service_account_json=ctx.settings.google_service_account_json.get_secret_value(),
        sheet_id=ctx.settings.google_sheet_id,
    )


def _fingerprint(ctx: BuildContext) -> list[tuple[str, str]]:
    del ctx
    return []


def _skip_reason(ctx: BuildContext) -> str | None:
    return "--skip-sheets" if ctx.skip_sheets else None


TARGET = Target("sheets", _stage, _gate, _publish, _fingerprint, _skip_reason)
