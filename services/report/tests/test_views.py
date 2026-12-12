import pytest
from conftest import Seeder

from report.repository import load_report_data

VIEWS = (
    "v_verified_facts",
    "v_review_queue_summary",
    "v_bench_comparison",
    "v_reconciliation_audit",
)


@pytest.mark.parametrize("view", VIEWS)
def test_every_view_is_queryable_when_empty(conn, seed: Seeder, view: str) -> None:
    assert conn.execute(f"SELECT * FROM report.{view} LIMIT 1").fetchall() == []


def test_publish_runs_table_exists(conn) -> None:
    columns = {
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'report' AND table_name = 'publish_runs'"
        ).fetchall()
    }
    assert columns == {
        "run_id",
        "publish_key",
        "source_watermark",
        "git_sha",
        "targets_status",
        "bundle_bytes",
        "published_at",
    }


def test_verified_facts_expose_citation_box_and_page(conn, seed: Seeder) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.total", "10.00", bbox=(0.25, 0.5, 0.5, 0.75))
    data = load_report_data(conn)
    assert len(data.facts) == 1
    fact = data.facts[0]
    assert fact.doc_id == doc
    assert fact.bbox_norm == (0.25, 0.5, 0.5, 0.75)
    assert fact.page_num == 1
    assert fact.image_path == f"artifacts/pages/{doc}_p1.png"
    assert fact.match_method == "exact"


def test_uncited_value_stays_visible_so_the_gate_can_reject_it(conn, seed: Seeder) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.total", "10.00", cited=False)
    data = load_report_data(conn)
    assert len(data.facts) == 1
    assert data.facts[0].citation_id is None
    assert data.facts[0].bbox_norm is None


def test_review_summary_counts_only_and_never_leaks_payloads(conn, seed: Seeder) -> None:
    doc = seed.document("a")
    seed.value(doc, "invoice.total", "10.00")
    seed.review(doc, "invoice.date", "TOKEN_MISMATCH")
    seed.review(doc, "invoice.number", "TOKEN_MISMATCH")
    seed.sync_status()
    seed.batch(loaded=1, quarantined=2)
    rows = conn.execute(
        "SELECT source_service, reason_code, item_count FROM report.v_review_queue_summary "
        "ORDER BY 1, 2"
    ).fetchall()
    assert rows == [("clean_reconcile", "BAD_DATE", 2), ("extract", "TOKEN_MISMATCH", 2)]
    columns = [
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'report' AND table_name = 'v_review_queue_summary'"
        ).fetchall()
    ]
    assert sorted(columns) == ["item_count", "reason_code", "source_service"]
    flat = repr(rows)
    assert "Private Person" not in flat and "raw-proposed" not in flat


def test_review_summary_tells_period_and_segment_rejections_from_value_mismatches(
    conn, seed: Seeder
) -> None:
    doc = seed.document("a")
    seed.review(doc, "f.a", "VALUE_MISMATCH", "Period mismatch: cited column is 2024")
    seed.review(doc, "f.b", "VALUE_MISMATCH", "Segment mismatch: cited column is a segment")
    seed.review(doc, "f.c", "VALUE_MISMATCH", "Label mismatch: row label does not name the field")
    seed.review(doc, "f.d", "VALUE_MISMATCH", "Numeric value 5 does not match cited tokens '6'")
    seed.review(doc, "f.e", "VALUE_MISMATCH", "Period mismatch: cited column is 2023")
    seed.review(doc, "f.g", "VALUE_MISMATCH", "Scope mismatch: the amount is limited by 'in asia'")
    rows = conn.execute(
        "SELECT source_service, reason_code, item_count FROM report.v_review_queue_summary "
        "ORDER BY 1, 2"
    ).fetchall()
    assert rows == [
        ("extract", "LABEL_MISMATCH", 1),
        ("extract", "PERIOD_MISMATCH", 2),
        ("extract", "SCOPE_MISMATCH", 1),
        ("extract", "SEGMENT_MISMATCH", 1),
        ("extract", "VALUE_MISMATCH", 1),
    ]


def test_bench_comparison_aggregates_per_run(conn, seed: Seeder) -> None:
    seed.bench_run("claude", (1.0, 0.5))
    data = load_report_data(conn)
    assert len(data.bench) == 1
    row = data.bench[0]
    assert row.docs_total == 2
    assert row.avg_accuracy == 0.75
    assert row.refusal_rate == 0.5
    assert row.total_cost_usd == 1.0
    assert (row.client_version, row.model_id, row.billing_mode) == (
        "1.0.0",
        "model-x",
        "subscription",
    )


def test_reconciliation_audit_recounts_actual_rows(conn, seed: Seeder) -> None:
    seed.sync_status()
    seed.batch(loaded=3, quarantined=1)
    data = load_report_data(conn)
    row = data.recon[0]
    assert (row.source_rows, row.loaded_actual, row.quarantined_actual) == (4, 3, 1)
    assert row.conservation_verified is True
    assert row.registry_sync_status == "completed"
