from pathlib import Path

import yaml

_EDGAR_SOURCE = "sec_edgar"


def load_watchlist_ciks(path: Path) -> tuple[str, ...]:
    """Read SEC CIKs from a registry watchlist YAML file without importing registry-sync."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Watchlist {path} must be a mapping with an 'entities' list")
    entities = payload.get("entities")
    if not isinstance(entities, list):
        raise ValueError(f"Watchlist {path} must contain an 'entities' list")
    ciks: list[str] = []
    for entity in entities:
        if not isinstance(entity, dict) or entity.get("source") != _EDGAR_SOURCE:
            continue
        external_id = entity.get("external_id")
        if external_id is None or not str(external_id).strip():
            raise ValueError(f"Watchlist {path} has a sec_edgar entity without external_id")
        cik = str(external_id).strip()
        if cik not in ciks:
            ciks.append(cik)
    return tuple(ciks)
