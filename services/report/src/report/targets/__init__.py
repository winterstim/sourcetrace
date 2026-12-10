"""Output targets. Adding one means adding a module here and listing it below."""

from report.targets import excel, sheets, site
from report.targets.base import Target

REGISTRY: dict[str, Target] = {t.name: t for t in (site.TARGET, excel.TARGET, sheets.TARGET)}
TARGET_CHOICES = ("all", *REGISTRY)


def select(name: str) -> list[Target]:
    """Targets named by the CLI value; `all` selects every registered target."""
    return list(REGISTRY.values()) if name == "all" else [REGISTRY[name]]
