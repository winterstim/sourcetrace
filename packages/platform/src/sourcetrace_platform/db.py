import atexit
import hashlib
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

import psycopg
import psycopg_pool
import structlog
from psycopg import sql

from sourcetrace_platform.config import BasePlatformSettings, extract_uri_secrets
from sourcetrace_platform.logging import redact_secrets

_CONNECT_TIMEOUT_SECONDS = 20
_MAX_CONNECT_ATTEMPTS = 4
_RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
_SERVICE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

_POOLS_LOCK = threading.Lock()
_POOLS: dict[str, psycopg_pool.ConnectionPool[psycopg.Connection[Any]]] = {}

_logger = structlog.get_logger("platform.db")


def _validate_service_name(service_name: str) -> None:
    if not _SERVICE_NAME_RE.fullmatch(service_name):
        raise ValueError(f"Invalid service_name {service_name!r}: must match ^[a-z][a-z0-9_]*$")


def _resolve_dsn(dsn: str | None, settings: BasePlatformSettings | None) -> str:
    if dsn is not None:
        return dsn
    resolved_settings = settings if settings is not None else BasePlatformSettings()  # type: ignore[call-arg]
    return resolved_settings.database_url.get_secret_value()


def _pool_key(dsn: str) -> str:
    return hashlib.sha256(dsn.encode("utf-8")).hexdigest()


def _dsn_secrets(dsn: str) -> tuple[str, ...]:
    return (dsn, *extract_uri_secrets(dsn))


def _get_or_create_pool(dsn: str) -> psycopg_pool.ConnectionPool[psycopg.Connection[Any]]:
    key = _pool_key(dsn)
    with _POOLS_LOCK:
        pool = _POOLS.get(key)
        if pool is None or pool.closed:
            pool = psycopg_pool.ConnectionPool(
                conninfo=dsn,
                min_size=0,
                max_size=5,
                open=True,
                timeout=float(_CONNECT_TIMEOUT_SECONDS),
                check=psycopg_pool.ConnectionPool.check_connection,
                kwargs={"connect_timeout": _CONNECT_TIMEOUT_SECONDS},
            )
            _POOLS[key] = pool
        return pool


def _configure_search_path(conn: psycopg.Connection[Any], service_name: str) -> None:
    stmt = sql.SQL("SET search_path TO {}, platform").format(sql.Identifier(service_name))
    conn.execute(stmt)
    if not conn.autocommit:
        conn.commit()


@contextmanager
def get_connection(
    service_name: str,
    *,
    dsn: str | None = None,
    settings: BasePlatformSettings | None = None,
) -> Iterator[psycopg.Connection[Any]]:
    """Yield a pooled psycopg v3 connection with service search_path and cold-start retry."""
    _validate_service_name(service_name)
    resolved_dsn = _resolve_dsn(dsn, settings)
    dsn_secrets = _dsn_secrets(resolved_dsn)
    pool = _get_or_create_pool(resolved_dsn)
    conn_cm = None
    conn: psycopg.Connection[Any] | None = None

    for attempt in range(1, _MAX_CONNECT_ATTEMPTS + 1):
        try:
            conn_cm = pool.connection(timeout=float(_CONNECT_TIMEOUT_SECONDS))
            conn = conn_cm.__enter__()
            _configure_search_path(conn, service_name)
            break
        except (psycopg.OperationalError, psycopg_pool.PoolTimeout) as exc:
            if conn_cm is not None:
                with suppress(psycopg.Error):
                    conn_cm.__exit__(type(exc), exc, exc.__traceback__)
                conn_cm = None
                conn = None
            if attempt >= _MAX_CONNECT_ATTEMPTS:
                raise
            delay = _RETRY_BACKOFF_SECONDS[attempt - 1]
            _logger.warning(
                "db_connect_retry",
                service=service_name,
                attempt=attempt,
                delay_s=delay,
                error=redact_secrets(str(exc), dsn_secrets),
            )
            time.sleep(delay)
        except BaseException as exc:
            if conn_cm is not None:
                with suppress(psycopg.Error):
                    conn_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise

    assert conn is not None and conn_cm is not None
    try:
        yield conn
    except BaseException as exc:
        conn_cm.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        conn_cm.__exit__(None, None, None)


def close_pools() -> None:
    """Close all open database connection pools cleanly."""
    with _POOLS_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        if not pool.closed:
            pool.close()


atexit.register(close_pools)
