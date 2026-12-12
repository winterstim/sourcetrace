from pathlib import Path

from extract.doc_types.base import DocTypeSpec, FieldSpec, load_prompt_file

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "synthetic_invoice.md"

SYNTHETIC_INVOICE_DOC_TYPE = DocTypeSpec(
    name="synthetic_invoice",
    schema_version="1.0.0",
    description="Commercial invoice header and monetary summary totals",
    system_prompt=load_prompt_file(_PROMPT_PATH),
    fields=(
        FieldSpec(
            field_path="vendor_name",
            value_type="string",
            description="Issuing supplier or vendor legal name",
            required=True,
            example="Jones LLC",
            keywords=("invoice", "from", "vendor", "supplier"),
        ),
        FieldSpec(
            field_path="invoice_number",
            value_type="string",
            description="Unique invoice identifier",
            required=True,
            example="INV-2026-1005",
            keywords=("invoice number", "invoice no", "invoice #"),
        ),
        FieldSpec(
            field_path="issue_date",
            value_type="date",
            description="Invoice issue date normalized to YYYY-MM-DD",
            required=True,
            example="2026-02-17",
            keywords=("issue date", "invoice date", "date"),
        ),
        FieldSpec(
            field_path="due_date",
            value_type="date",
            description="Payment due date normalized to YYYY-MM-DD",
            required=True,
            example="2026-04-03",
            keywords=("due date", "payment due", "terms"),
        ),
        FieldSpec(
            field_path="subtotal_amount",
            value_type="currency",
            description="Pre-tax invoice subtotal amount",
            required=True,
            example="8160.25",
            keywords=("subtotal", "sub total"),
        ),
        FieldSpec(
            field_path="tax_amount",
            value_type="currency",
            description="Invoice tax or VAT amount",
            required=True,
            example="652.82",
            keywords=("tax", "vat"),
        ),
        FieldSpec(
            field_path="total_amount",
            value_type="currency",
            description="Total invoice amount due including tax",
            required=True,
            example="8813.07",
            keywords=("total", "amount due", "balance due"),
        ),
        FieldSpec(
            field_path="currency",
            value_type="string",
            description="3-letter ISO 4217 currency code",
            required=True,
            example="USD",
            keywords=("currency", "usd", "eur", "gbp"),
        ),
    ),
)
