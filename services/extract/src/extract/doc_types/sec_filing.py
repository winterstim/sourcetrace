from pathlib import Path

from extract.doc_types.base import DocTypeSpec, FieldSpec, load_prompt_file

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "sec_filing.md"

SEC_FILING_DOC_TYPE = DocTypeSpec(
    name="sec_filing",
    schema_version="1.0.0",
    description="SEC EDGAR filing summary and primary financial statement metrics",
    system_prompt=load_prompt_file(_PROMPT_PATH),
    page_keywords=(
        "consolidated statements of operations",
        "consolidated statements of income",
        "consolidated statements of comprehensive income",
        "consolidated balance sheets",
        "consolidated statements of cash flows",
        "condensed consolidated statements of operations",
        "condensed consolidated balance sheets",
        "selected financial data",
        "results of operations",
    ),
    fields=(
        FieldSpec(
            field_path="company_name",
            value_type="string",
            description="Exact registrant legal name",
            required=True,
            example="Meridian Orbital Technologies Inc.",
            keywords=(
                "exact name of registrant",
                "commission file number",
                "annual report",
                "quarterly report",
            ),
        ),
        FieldSpec(
            field_path="cik",
            value_type="string",
            description="10-digit SEC Central Index Key preserving leading zeros",
            required=True,
            example="0000900001",
            keywords=("central index key", "cik", "commission file number"),
            metadata_key="cik",
        ),
        FieldSpec(
            field_path="filing_date",
            value_type="date",
            description="Filing date normalized to YYYY-MM-DD",
            required=True,
            example="2026-02-24",
            keywords=("date of report", "filed", "filing date", "pursuant to section"),
            metadata_key="filing_date",
        ),
        FieldSpec(
            field_path="total_revenue",
            value_type="currency",
            description="Total or quarterly revenue for the primary reported period",
            required=True,
            supports_scale=True,
            latest_period_only=True,
            consolidated_total=True,
            example="482500000.00",
            keywords=("total revenue", "total revenues", "net revenue", "net sales", "revenues"),
            row_label_patterns=(r"(?:total |consolidated )?(?:net )?(?:revenues?|sales)",),
            phrase_patterns=(
                r"(?<!unearned )(?<!deferred )(?<!cost of )(?<!costs of )(?<!percent of )"
                r"(?<!percentage of )(?<!portion of )(?<!recognized as )"
                r"\brevenues?\b(?!-| backlog| sharing)",
                r"\bnet sales\b",
            ),
        ),
        FieldSpec(
            field_path="operating_income",
            value_type="currency",
            description="Operating income for the primary reported period, if present",
            required=False,
            supports_scale=True,
            latest_period_only=True,
            consolidated_total=True,
            example="74125000.00",
            keywords=("operating income", "income from operations", "operating profit"),
            row_label_patterns=(
                r"(?:total |consolidated )?(?:operating income|income from operations"
                r"|operating profit)(?:\s*/?\s*\(loss\))?",
            ),
            phrase_patterns=(
                r"\boperating income\b",
                r"\bincome from operations\b",
                r"\boperating profit\b",
            ),
        ),
        FieldSpec(
            field_path="cash_equivalents",
            value_type="currency",
            description="Cash and cash equivalents balance, if present",
            required=False,
            supports_scale=True,
            latest_period_only=True,
            example="34900000.00",
            keywords=("cash and cash equivalents",),
            row_label_patterns=(
                r"(?:total )?cash and (?:cash )?equivalents"
                r"(?:,? (?:at )?end of (?:the )?(?:period|year))?",
            ),
            phrase_patterns=(r"\bcash and (?:cash )?equivalents\b",),
        ),
    ),
)
