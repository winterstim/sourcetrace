import logging
import re
import sys
from collections.abc import Sequence
from typing import TextIO

import structlog
from structlog.typing import EventDict, FilteringBoundLogger, Processor, WrappedLogger

from sourcetrace_platform.config import BasePlatformSettings, collect_secret_values

REDACTED = "***REDACTED***"

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_URI_PASSWORD_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:\s/@]+:)([^@\s/]+)(@)")
_BEARER_RE = re.compile(r"\b(Bearer\s+)([A-Za-z0-9._~+/=-]{4,})", re.IGNORECASE)
_BASIC_AUTH_RE = re.compile(r"\b(Basic\s+)([A-Za-z0-9+/=_-]{8,})", re.IGNORECASE)
_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{4,}|AIza[A-Za-z0-9_-]{4,}|ghp_[A-Za-z0-9_]{4,}|gho_[A-Za-z0-9_]{4,})"
)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Scrub secrets, URI passwords, Bearer/Basic tokens, private keys, and API key prefixes."""
    spans: list[tuple[int, int]] = []
    for secret in set(extra_secrets) - {""}:
        start_pos = 0
        secret_len = len(secret)
        while True:
            idx = text.find(secret, start_pos)
            if idx == -1:
                break
            spans.append((idx, idx + secret_len))
            start_pos = idx + 1

    for match in _PRIVATE_KEY_RE.finditer(text):
        spans.append(match.span())
    for match in _URI_PASSWORD_RE.finditer(text):
        spans.append(match.span(2))
    for match in _BEARER_RE.finditer(text):
        spans.append(match.span(2))
    for match in _BASIC_AUTH_RE.finditer(text):
        spans.append(match.span(2))
    for match in _KEY_PREFIX_RE.finditer(text):
        spans.append(match.span())

    if not spans:
        return text

    spans.sort(key=lambda span: (span[0], -span[1]))
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            prev_start, prev_end = merged[-1]
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(text[cursor:start])
        parts.append(REDACTED)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _redact_value(value: object, extra_secrets: tuple[str, ...]) -> object:
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets)
    if isinstance(value, bytes):
        return redact_secrets(value.decode("utf-8", errors="replace"), extra_secrets)
    if isinstance(value, BaseException):
        return redact_secrets(str(value), extra_secrets)
    if isinstance(value, dict):
        return {k: _redact_value(v, extra_secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, extra_secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, extra_secrets) for item in value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets(str(value), extra_secrets)


def _make_redaction_processor(extra_secrets: tuple[str, ...]) -> Processor:
    def _redact_event(
        _logger: WrappedLogger,
        _method_name: str,
        event_dict: EventDict,
    ) -> EventDict:
        for key, value in list(event_dict.items()):
            event_dict[key] = _redact_value(value, extra_secrets)
        return event_dict

    return _redact_event


def configure_logging(
    service_name: str,
    settings: BasePlatformSettings,
    *,
    stream: TextIO | None = None,
) -> FilteringBoundLogger:
    """Configure structlog with mandatory secret redaction and return a service-bound logger."""
    secrets = collect_secret_values(settings)
    level_num = logging.getLevelNamesMapping().get(settings.log_level.upper(), logging.INFO)
    renderer: Processor = (
        structlog.dev.ConsoleRenderer()
        if settings.env == "local"
        else structlog.processors.JSONRenderer()
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _make_redaction_processor(secrets),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level_num),
        logger_factory=structlog.WriteLoggerFactory(
            file=stream if stream is not None else sys.stderr
        ),
        cache_logger_on_first_use=False,
    )
    logger: FilteringBoundLogger = structlog.get_logger(service_name)
    return logger.bind(service=service_name)
