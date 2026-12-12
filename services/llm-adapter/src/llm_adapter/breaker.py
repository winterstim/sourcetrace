"""Circuit breaker keyed by (provider, model).

After ``threshold`` consecutive calls that ended in an exhausted 429, 5xx or quota failure, the
breaker opens for ``cooldown_s``. While open, calls fail immediately with the non-retryable
``ProviderUnavailableError`` instead of burning more retries. A success closes it.
"""

import threading
from dataclasses import dataclass

from llm_adapter.models import ProviderUnavailableError
from llm_adapter.pacing import get_clock


@dataclass(slots=True)
class _State:
    failures: int = 0
    open_until: float | None = None
    reason: str = ""


_states: dict[tuple[str, str], _State] = {}
_lock = threading.Lock()


def reset_breakers() -> None:
    """Forget all breaker state (tests and fresh runs)."""
    with _lock:
        _states.clear()


def reset_failure_streaks() -> None:
    """Forget failure streaks of closed breakers; breakers that are open stay open.

    Called at a document boundary so a bad stretch inside one document does not carry over
    into the next one.
    """
    with _lock:
        for key in [k for k, state in _states.items() if state.open_until is None]:
            del _states[key]


def check_breaker(provider: str, model: str) -> None:
    """Raise ProviderUnavailableError when the breaker for this provider/model is open."""
    with _lock:
        state = _states.get((provider, model))
        if state is None or state.open_until is None:
            return
        remaining = state.open_until - get_clock().monotonic()
        if remaining <= 0:
            # Cooldown over: half-open. The next failure re-opens it immediately.
            state.open_until = None
            return
        reason = state.reason
    raise ProviderUnavailableError(
        f"Provider {provider}/{model} is unavailable for another {remaining:.0f}s ({reason})",
        provider=provider,
        model=model,
        cooldown_remaining_s=remaining,
    )


def record_success(provider: str, model: str) -> None:
    """Close the breaker and clear the failure streak."""
    with _lock:
        _states.pop((provider, model), None)


def record_failure(
    provider: str,
    model: str,
    *,
    threshold: int,
    cooldown_s: float,
    reason: str,
    force_open: bool = False,
) -> bool:
    """Count one exhausted retryable failure; return True when the breaker is now open."""
    with _lock:
        state = _states.setdefault((provider, model), _State())
        state.failures += 1
        if force_open or state.failures >= threshold:
            state.open_until = get_clock().monotonic() + cooldown_s
            state.reason = reason[:200]
            return True
        return False
