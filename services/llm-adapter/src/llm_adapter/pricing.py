import tomllib
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from importlib import resources
from typing import get_args

import structlog

from llm_adapter.config import ProviderName

_ONE_MILLION = Decimal("1000000")
_USD_QUANTUM = Decimal("0.000001")
_ZERO_USD = Decimal("0.000000")

_logger = structlog.get_logger("llm_adapter.pricing")


@dataclass(frozen=True, slots=True)
class ModelRates:
    """Token pricing rates in USD per 1M tokens."""

    input_per_1m: Decimal
    cached_input_per_1m: Decimal
    output_per_1m: Decimal


@dataclass(frozen=True, slots=True)
class PricingTable:
    """Loaded pricing table keyed by provider and model id."""

    version: str
    models: dict[ProviderName, dict[str, ModelRates]]


@lru_cache(maxsize=1)
def load_pricing_table() -> PricingTable:
    """Load and parse the bundled pricing.toml rates using Decimal arithmetic."""
    raw_bytes = resources.files("llm_adapter").joinpath("pricing.toml").read_bytes()
    parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    version = str(parsed["pricing_version"])
    raw_models = parsed.get("models", {})
    models: dict[ProviderName, dict[str, ModelRates]] = {}
    for provider_key in get_args(ProviderName):
        provider_entries = raw_models.get(provider_key, {})
        models[provider_key] = {
            model_name: ModelRates(
                input_per_1m=Decimal(str(rates["input_per_1m"])),
                cached_input_per_1m=Decimal(str(rates["cached_input_per_1m"])),
                output_per_1m=Decimal(str(rates["output_per_1m"])),
            )
            for model_name, rates in provider_entries.items()
        }
    return PricingTable(version=version, models=models)


def _lookup_rates(table: PricingTable, provider: ProviderName, model: str) -> ModelRates | None:
    provider_rates = table.models.get(provider, {})
    if model in provider_rates:
        return provider_rates[model]
    prefix_matches = [
        (key, rates)
        for key, rates in provider_rates.items()
        if key != "default" and model.startswith(key)
    ]
    if prefix_matches:
        prefix_matches.sort(key=lambda item: len(item[0]), reverse=True)
        return prefix_matches[0][1]
    return provider_rates.get("default")


def estimate_cost(
    provider: ProviderName,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> tuple[Decimal, str]:
    """Estimate USD cost for a single LLM call using Decimal arithmetic."""
    table = load_pricing_table()
    rates = _lookup_rates(table, provider, model)
    if rates is None:
        _logger.warning("pricing_model_not_found", provider=provider, model=model)
        return _ZERO_USD, table.version

    clamped_cached = max(0, min(cached_input_tokens, input_tokens))
    uncached_input = max(0, input_tokens - clamped_cached)

    total_usd = (
        (Decimal(uncached_input) * rates.input_per_1m)
        + (Decimal(clamped_cached) * rates.cached_input_per_1m)
        + (Decimal(max(0, output_tokens)) * rates.output_per_1m)
    ) / _ONE_MILLION

    return total_usd.quantize(_USD_QUANTUM, rounding=ROUND_HALF_UP), table.version
