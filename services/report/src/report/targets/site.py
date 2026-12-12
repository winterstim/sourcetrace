from pathlib import Path

from report.build_files import swap_directory
from report.fingerprint import fingerprint_files
from report.gates import (
    GateFailure,
    bundle_size,
    check_internal_links,
    check_page_images,
    check_precision_labels,
    check_size,
    scan_site,
)
from report.site_data import build_site_data
from report.site_pages import render_site
from report.targets.base import BuildContext, Target, never_skipped

SITE_NAME = "site"


def _staged(ctx: BuildContext) -> Path:
    return ctx.staging / SITE_NAME


def _stage(ctx: BuildContext) -> None:
    site = build_site_data(ctx.data, ctx.settings, _staged(ctx))
    render_site(site, _staged(ctx))


def _gate(ctx: BuildContext) -> list[GateFailure]:
    site_dir = _staged(ctx)
    ctx.bundle_bytes += bundle_size(site_dir)
    return [
        *check_page_images(ctx.data, site_dir),
        *check_precision_labels(ctx.data, site_dir),
        *check_internal_links(site_dir),
        *scan_site(site_dir, ctx.policy),
        *check_size(bundle_size(site_dir), ctx.settings.max_bundle_bytes),
    ]


def _publish(ctx: BuildContext) -> None:
    swap_directory(_staged(ctx), ctx.settings.dist_dir / SITE_NAME)


def _fingerprint(ctx: BuildContext) -> list[tuple[str, str]]:
    dist = ctx.settings.dist_dir
    return fingerprint_files(dist, (dist / SITE_NAME).rglob("*"))


TARGET = Target("html", _stage, _gate, _publish, _fingerprint, never_skipped)
