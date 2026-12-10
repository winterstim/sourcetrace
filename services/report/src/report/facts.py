import re

from report.images import BBoxError, validate_bbox
from report.models import Fact

_WHITESPACE = re.compile(r"\s+")


def is_cited(fact: Fact) -> bool:
    """True when the value has a citation with a page and a valid normalized box."""
    if fact.citation_id is None or fact.match_method is None:
        return False
    if fact.page_num is None or fact.page_num < 1:
        return False
    try:
        validate_bbox(fact.bbox_norm)
    except BBoxError:
        return False
    return True


def anchor_ids(facts: list[Fact]) -> list[str]:
    """Return a stable, document-unique anchor id for each fact, in input order."""
    seen: dict[tuple[str, str], int] = {}
    ids: list[str] = []
    for fact in facts:
        base = "f-" + _WHITESPACE.sub("_", fact.field_path)
        key = (fact.doc_id, base)
        count = seen.get(key, 0)
        seen[key] = count + 1
        ids.append(base if count == 0 else f"{base}~{count + 1}")
    return ids
