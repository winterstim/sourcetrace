from report.build_files import swap_file
from report.excel import write_workbook
from report.fingerprint import fingerprint_files
from report.gates import GateFailure, check_site_base_url, scan_workbook
from report.targets.base import BuildContext, Target, never_skipped

WORKBOOK_NAME = "portfolio_report.xlsx"


def _stage(ctx: BuildContext) -> None:
    write_workbook(ctx.sheets, ctx.staging / WORKBOOK_NAME)


def _gate(ctx: BuildContext) -> list[GateFailure]:
    return [
        *check_site_base_url(ctx.settings.env, ctx.settings.site_base_url),
        *scan_workbook(ctx.staging / WORKBOOK_NAME, ctx.policy),
    ]


def _publish(ctx: BuildContext) -> None:
    swap_file(ctx.staging / WORKBOOK_NAME, ctx.settings.dist_dir / WORKBOOK_NAME)


def _fingerprint(ctx: BuildContext) -> list[tuple[str, str]]:
    return fingerprint_files(ctx.settings.dist_dir, [ctx.settings.dist_dir / WORKBOOK_NAME])


TARGET = Target("excel", _stage, _gate, _publish, _fingerprint, never_skipped)
