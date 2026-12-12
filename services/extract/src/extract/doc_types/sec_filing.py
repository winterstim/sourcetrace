from pathlib import Path

from extract.doc_types.base import DocTypeSpec, FieldSpec, load_prompt_file

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "sec_filing.md"

# Banks and insurers print no row that matches these labels; they are left unsupported on
# purpose (no pattern), not by mistake.
# Words that, in the caption, block heading or column header of a cited cell, mark a figure
# that is not the reported, consolidated one.
_DENY = (
    r"\bpro forma\b",
    r"\bnon-?gaap\b",
    r"\badjusted\b",
    r"\bconstant currency\b",
    r"\bparent(?: company)?(?: only)?\b",
    r"\bregistrant only\b",
    r"\bguarantors?\b",
    r"\bnon-?guarantors?\b",
    r"\bconsolidating\b",
    r"\bdiscontinued\b",
    r"\brelated part(?:y|ies)\b",
    r"\bacquiree\b",
    r"\bacquired business(?:es)?\b",
    r"\bas previously reported\b",
    r"\bunaudited pro forma\b",
    r"\breconciliations? of gaap\b",
)
_DENY_UNLESS_SOLE_COLUMN = (r"\brestated\b",)
# A bare "Total" row under a caption of this kind is the total of something narrower.
_TOTAL_CAPTION_DENY = (
    r"remaining performance obligations?",
    r"\bexcluding\b",
    r"by type of customer",
    r"from customers by",
    r"\bexpected\b",
    r"related to",
    r"\bbacklog\b",
    r"\bdeferred\b",
    r"\bdisaggregat\w*",
)


def _titled(name: str) -> str:
    """A caption that is only the title of a statement: a name before it and "continued" or
    "unaudited" after it are allowed, a sentence is not."""
    return (
        r"(?:[\w.,&'-]+ ){0,5}(?:condensed )?(?:consolidated )?"
        + name
        + r"(?: \(?(?:continued|unaudited)\)?)*"
    )


_STATEMENT_CAPTION = _titled(
    r"statements? of (?:consolidated )?(?:operations|income|earnings|comprehensive income"
    r"|operations and comprehensive income)"
)
_BALANCE_CAPTION = _titled(r"balance sheets?")
_CASH_FLOW_CAPTION = _titled(r"statements? of cash flows?")
# Statement sections that are not blocks of a segment or entity.
_NEUTRAL_HEADINGS = (
    r"(?:(?:total|net|operating|other|non-operating|costs?|and|of|revenues?|sales|expenses?"
    r"|income|\(expense\)|\(loss\)|selling|general|administrative|research|development"
    r"|interest|products?|services?|gross|profit|margin|before|taxes?|from|operations|items?"
    r"|continuing|net|earnings|loss|expense)[\s/,&-]*)+",
)
_NEUTRAL_WORDS = ("company's", "group's", "registrant's", "corporation's", "year's", "quarter's")
_PROSE_AFTER_DENY = (r"^(?:and\s+(?:was|were)\s+)?(?:recognized|reported\s+by|of\s+our)\b",)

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
            row_label_patterns=(
                r"(?:total |consolidated )*(?:net |operating )?(?:revenues?|sales)(?:,? net)?",
                r"net sales and other operating revenues?",
                r"(?:total )?revenues? from contracts? with customers",
                r"total revenues? and other income",
            ),
            deny_patterns=_DENY,
            deny_unless_sole_column=_DENY_UNLESS_SOLE_COLUMN,
            whole_measure_patterns=(
                _STATEMENT_CAPTION,
                r"(?:total |consolidated )?(?:net )?(?:revenues?|sales)",
            ),
            total_caption_deny=_TOTAL_CAPTION_DENY,
            neutral_headings=_NEUTRAL_HEADINGS,
            prose_neutral_words=_NEUTRAL_WORDS,
            prose_after_deny=_PROSE_AFTER_DENY,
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
                r"(?:total |consolidated )?(?:operating (?:income|profit|loss)"
                r"|(?:income|profit|loss) from operations)(?:\s*/?\s*\((?:loss|income)\))?",
                r"(?:total |consolidated )?\((?:loss|income)\)\s*(?:income|profit)?"
                r" from operations",
                r"(?:total |consolidated )?operating\s*\((?:loss|income)\)\s*(?:income|profit)?",
                r"(?:total |consolidated )?(?:income|loss) \(?(?:loss|income)\)? from operations",
            ),
            deny_patterns=_DENY,
            deny_unless_sole_column=_DENY_UNLESS_SOLE_COLUMN,
            whole_measure_patterns=(_STATEMENT_CAPTION, r"operating (?:income|loss)"),
            total_caption_deny=_TOTAL_CAPTION_DENY,
            neutral_headings=_NEUTRAL_HEADINGS,
            prose_neutral_words=_NEUTRAL_WORDS,
            prose_after_deny=_PROSE_AFTER_DENY,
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
                r"(?:total )?cash (?:and|&) (?:cash )?equivalents"
                r"(?:\s*[,\-\u2013\u2014]?\s*(?:(?:at )?(?:the )?end of (?:the )?(?:period|year)"
                r"|ending balance))?",
            ),
            deny_patterns=_DENY,
            deny_unless_sole_column=_DENY_UNLESS_SOLE_COLUMN,
            whole_measure_patterns=(
                _BALANCE_CAPTION,
                _CASH_FLOW_CAPTION,
                r"cash (?:and|&) (?:cash )?equivalents",
            ),
            total_caption_deny=_TOTAL_CAPTION_DENY,
            prose_neutral_words=_NEUTRAL_WORDS,
            prose_after_deny=_PROSE_AFTER_DENY,
            phrase_patterns=(r"\bcash (?:and|&) (?:cash )?equivalents\b",),
        ),
    ),
)
