from mcp_bench.models import ExpectedFieldSpec, PageTokenOut
from mcp_bench.offline import _find_tokens_for_expected


def _token(token_id: str, text: str, y: float) -> PageTokenOut:
    return PageTokenOut(token_id=token_id, text=text, bbox_norm=(0.1, y, 0.3, y + 0.02))


def _expected(y: float) -> ExpectedFieldSpec:
    return ExpectedFieldSpec(
        value="INV-1005",
        value_type="string",
        currency=None,
        page_num=1,
        bbox_norm=(0.1, y, 0.3, y + 0.02),
    )


def test_repeated_value_is_cited_where_the_golden_box_is_regardless_of_token_order() -> None:
    header = _token("p1_t0001", "INV-1005", 0.1)
    footer = _token("p1_t0002", "INV-1005", 0.8)
    for order in ([header, footer], [footer, header]):
        found = _find_tokens_for_expected(list(order), _expected(0.1))
        assert [t.token_id for t in found] == ["p1_t0001"]
        found = _find_tokens_for_expected(list(order), _expected(0.8))
        assert [t.token_id for t in found] == ["p1_t0002"]


def test_missing_value_still_returns_nothing() -> None:
    assert _find_tokens_for_expected([_token("p1_t0001", "OTHER", 0.1)], _expected(0.1)) == []
