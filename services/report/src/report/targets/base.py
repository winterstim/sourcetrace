from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from report.config import ReportSettings
from report.gates import GateFailure, ScanPolicy
from report.models import ReportData
from report.tables import Sheet


@dataclass(slots=True)
class BuildContext:
    """Everything a target needs while staging, gating and publishing one build."""

    settings: ReportSettings
    data: ReportData
    sheets: list[Sheet]
    staging: Path
    policy: ScanPolicy
    skip_sheets: bool = False
    bundle_bytes: int = 0


@dataclass(slots=True, frozen=True)
class Target:
    """One output: stage into build/staging, gate the staged output, then publish it."""

    name: str
    stage: Callable[[BuildContext], None]
    gate: Callable[[BuildContext], list[GateFailure]]
    publish: Callable[[BuildContext], None]
    fingerprint: Callable[[BuildContext], list[tuple[str, str]]]
    skip_reason: Callable[[BuildContext], str | None]


def never_skipped(ctx: BuildContext) -> str | None:
    del ctx
    return None
