import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pandera.pandas as pa
import psycopg

from clean_reconcile.models import LoadedRecord, RegistryEntry

_DOTTED_ABBREV_RE = re.compile(r"\b(?:[a-z]\.){2,}[a-z]?\.?")
_NON_ALNUM_RE = re.compile(r"[^\w\s]|_")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ColumnAliases:
    """Canonical input column aliases for a reconciliation schema."""

    label: tuple[str, ...]
    txn_date: tuple[str, ...] = ("txn_date", "date")
    amount: tuple[str, ...] = ("amount",)
    currency: tuple[str, ...] = ("currency",)
    source_pointer: tuple[str, ...] = ("source_pointer",)


@dataclass(frozen=True, slots=True)
class ReconciliationSchema:
    """Domain-specific reconciliation schema plugin definition."""

    name: str
    column_aliases: ColumnAliases
    strip_suffixes: frozenset[str]
    normalize_name: Callable[[str], str]
    build_validation_schema: Callable[[frozenset[str]], pa.DataFrameSchema]
    tie_breaker_system_prompt: str
    fetch_registry_entries: Callable[[psycopg.Connection[Any]], list[RegistryEntry]]
    write_loaded_records: Callable[
        [psycopg.Connection[Any], UUID, UUID, list[LoadedRecord]],
        None,
    ]
    loaded_table_name: str = "clean_reconcile.loaded_records"


SCHEMA_REGISTRY: dict[str, ReconciliationSchema] = {}


def normalize_registry_label(
    raw: str,
    *,
    strip_suffixes: frozenset[str] = frozenset(),
) -> str:
    """Normalize a label by folding Unicode, punctuation, and trailing domain suffixes."""
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", raw))
    ascii_ish = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    lowered = ascii_ish.casefold()
    no_dots = _DOTTED_ABBREV_RE.sub(lambda m: m.group(0).replace(".", ""), lowered)
    with_and = no_dots.replace("&", " and ")
    cleaned = _NON_ALNUM_RE.sub(" ", with_and)
    tokens = _MULTI_SPACE_RE.sub(" ", cleaned).strip().split()
    while len(tokens) > 1 and tokens[-1] in strip_suffixes:
        tokens.pop()
    return " ".join(tokens)


def build_standard_validation_schema(iso_codes: frozenset[str]) -> pa.DataFrameSchema:
    """Build the standard Pandera DataFrameSchema for normalized tabular records."""
    return pa.DataFrameSchema(
        columns={
            "source_row_num": pa.Column(int, checks=[pa.Check.ge(1)], nullable=False),
            "raw_label": pa.Column(
                str,
                checks=[pa.Check.str_length(min_value=1)],
                nullable=False,
            ),
            "currency": pa.Column(
                str,
                checks=[
                    pa.Check.str_matches(r"^[A-Z]{3}\Z"),
                    pa.Check.isin(sorted(iso_codes)),
                ],
                nullable=False,
            ),
            "amount_minor_units": pa.Column("Int64", nullable=False),
            "txn_date": pa.Column(pa.DateTime, nullable=False),
            "source_pointer": pa.Column(
                str,
                checks=[pa.Check.str_length(min_value=1)],
                nullable=False,
            ),
        },
        strict=False,
    )


def register_schema(schema: ReconciliationSchema) -> ReconciliationSchema:
    """Register a reconciliation schema plugin by name."""
    if not schema.name or not schema.name.strip():
        raise ValueError("ReconciliationSchema.name must be non-empty")
    SCHEMA_REGISTRY[schema.name] = schema
    return schema


def get_schema(name: str) -> ReconciliationSchema:
    """Return a registered reconciliation schema plugin by name."""
    schema = SCHEMA_REGISTRY.get(name)
    if schema is None:
        raise ValueError(f"Unknown reconciliation schema: {name!r}")
    return schema


def list_schemas() -> tuple[str, ...]:
    """Return sorted registered reconciliation schema names."""
    return tuple(sorted(SCHEMA_REGISTRY))
