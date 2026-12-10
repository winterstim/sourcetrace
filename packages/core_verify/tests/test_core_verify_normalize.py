from datetime import date
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from core_verify.normalize import parse_date_with_ambiguity, parse_decimal_value, to_minor_units

_cents = st.integers(min_value=-999_999_999, max_value=999_999_999)


@given(cents=_cents)
@settings(max_examples=100, deadline=None)
def test_decimal_minor_units_round_trip(cents: int) -> None:
    amount = Decimal(cents) / 100
    text = f"{amount:,.2f}"
    parsed = parse_decimal_value(text)
    assert parsed == amount
    assert to_minor_units(parsed) == cents
    assert to_minor_units(parsed, exact=True) == cents


@given(cents=_cents)
@settings(max_examples=100, deadline=None)
def test_eu_formatting_round_trip(cents: int) -> None:
    amount = Decimal(cents) / 100
    text = f"{amount:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    assert parse_decimal_value(text, "de_DE") == amount


def test_exact_minor_units_rejects_extra_precision() -> None:
    assert to_minor_units(Decimal("1.005"), exact=True) is None
    assert to_minor_units(Decimal("1.005")) == 100


@given(dt=st.dates(min_value=date(1990, 1, 1), max_value=date(2099, 12, 31)))
@settings(max_examples=100, deadline=None)
def test_date_round_trip_iso_and_locale(dt: date) -> None:
    assert parse_date_with_ambiguity(dt.isoformat(), None) == (dt, False)
    day_first = f"{dt.day:02d}/{dt.month:02d}/{dt.year}"
    month_first = f"{dt.month:02d}/{dt.day:02d}/{dt.year}"
    assert parse_date_with_ambiguity(day_first, "en_GB")[0] == dt
    assert parse_date_with_ambiguity(month_first, "en_US")[0] == dt
    if dt.day != dt.month and dt.day <= 12:
        assert parse_date_with_ambiguity(day_first, None) == (None, True)
