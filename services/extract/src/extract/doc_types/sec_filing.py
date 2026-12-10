from pathlib import Path

from extract.doc_types.base import DocTypeSpec, FieldSpec, load_prompt_file

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "sec_filing.md"

SEC_FILING_DOC_TYPE = DocTypeSpec(
    name="sec_filing",
    schema_version="1.0.0",
    description="SEC EDGAR filing summary and primary financial statement metrics",
    system_prompt=load_prompt_file(_PROMPT_PATH),
    fields=(
        FieldSpec(
            field_path="company_name",
            value_type="string",
            description="Exact registrant legal name",
            required=True,
            example="Meridian Orbital Technologies Inc.",
        ),
        FieldSpec(
            field_path="cik",
            value_type="string",
            description="10-digit SEC Central Index Key preserving leading zeros",
            required=True,
            example="0000900001",
        ),
        FieldSpec(
            field_path="filing_date",
            value_type="date",
            description="Filing date normalized to YYYY-MM-DD",
            required=True,
            example="2026-02-24",
        ),
        FieldSpec(
            field_path="total_revenue",
            value_type="currency",
            description="Total or quarterly revenue for the primary reported period",
            required=True,
            supports_scale=True,
            example="482500000.00",
        ),
        FieldSpec(
            field_path="operating_income",
            value_type="currency",
            description="Operating income for the primary reported period, if present",
            required=False,
            supports_scale=True,
            example="74125000.00",
        ),
        FieldSpec(
            field_path="cash_equivalents",
            value_type="currency",
            description="Cash and cash equivalents balance, if present",
            required=False,
            supports_scale=True,
            example="34900000.00",
        ),
    ),
)
