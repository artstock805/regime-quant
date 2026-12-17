"""
거래 종합 화면(/trades)이 기대는 성질.

    열린 거래와 닫힌 거래를 한 응답에 담는다 — 두 화면을 오가며 더하지 않게
    전략별 성적은 **진입을 가장 세게 민 전략** 하나에 붙인다 — 합이 전체와 맞는다
    전략을 모르는 거래(남의 앱·사람 손)는 따로 묶는다 — 엔진 성적에 섞지 않는다
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.server import fx_api, trades_api
from src.server.app import app


def closed(profit: float, *strategies: str, symbol: str = "EUR/USD",
           r: float | None = None) -> dict:
    return {"display": symbol, "symbol": symbol.replace("/", ""), "profit": profit,
            "commission": 0.0, "swap": 0.0, "r_multiple": r, "ours": bool(strategies),
            "closed_at": "2026-12-10T10:00:00+00:00",
            "strategies": [{"strategy": s, "korean": s.upper()} for s in strategies]}


def opened(profit: float, *strategies: str, symbol: str = "EUR/USD",
           side: str = "LONG", swap: float = 0.0) -> dict:
    return {"display": symbol, "symbol": symbol.replace("/", ""), "profit": profit,
            "swap": swap, "side": side, "volume": 0.1,
            "strategies": [{"strategy": s, "korean": s.upper()} for s in strategies]}


def test_strategy_rows_credit_the_lead_strategy_and_merge_open_trades():
    rows = trades_api.by_strategy(
        [closed(10.0, "a", "b", r=1.0), closed(-4.0, "a", r=-0.5), closed(7.0, "b")],
        [opened(3.0, "b", swap=-0.5), opened(-1.0, "c")])
    got = {row["key"]: row for row in rows}

    assert got["a"]["closed"]["trades"] == 2 and got["a"]["closed"]["net"] == 6.0
    assert got["a"]["label"] == "A" and got["a"]["open"] == 0
    assert got["b"]["closed"]["trades"] == 1, "두 번째로 민 전략에는 붙이지 않는다"
    assert got["b"]["open"] == 1 and got["b"]["unrealised"] == 2.5, "스왑까지 더한다"
    assert got["c"]["closed"]["trades"] == 0 and got["c"]["open"] == 1
    assert got["a"]["total"] == 6.0 and got["b"]["total"] == 9.5


def test_trades_without_a_known_strategy_get_their_own_row():
    rows = trades_api.by_strategy([closed(5.0), closed(2.0, "a")], [opened(1.0)])
    got = {row["key"]: row for row in rows}

    assert got[trades_api.UNKNOWN]["closed"]["trades"] == 1
    assert got[trades_api.UNKNOWN]["open"] == 1
    assert sum(row["closed"]["net"] for row in rows) == 7.0, "합은 전체와 같다"


def test_symbol_rows_count_both_sides():
    rows = trades_api.by_symbol(
        [closed(10.0, "a"), closed(-3.0, "a", symbol="USD/JPY")],
        [opened(2.0, "a", symbol="USD/JPY")])
    got = {row["key"]: row for row in rows}

    assert got["EUR/USD"]["closed"]["net"] == 10.0 and got["EUR/USD"]["open"] == 0
    assert got["USD/JPY"]["total"] == -1.0 and got["USD/JPY"]["open"] == 1


@pytest.fixture
def client(monkeypatch):
    trades = [closed(10.0, "a", r=1.0), closed(-4.0, "a", r=-0.5), closed(7.0)]
    monkeypatch.setattr(fx_api, "_enriched", lambda days: (trades, {}))
    monkeypatch.setattr(fx_api, "fx_status", lambda: {
        "connected": True,
        "account": {"balance": 10_013.0, "equity": 10_015.5, "currency": "USD",
                    "is_demo": True},
        "positions": [opened(3.0, "a", swap=-0.5)]})
    return TestClient(app)


def test_the_overview_holds_open_and_closed_trades_together(client):
    body = client.get("/api/fx/overview?days=30").json()

    assert body["totals"] == {"realised": 13.0, "unrealised": 2.5, "net": 15.5,
                              "open": 1, "closed": 3}
    assert len(body["open"]) == 1 and len(body["closed"]) == 3
    assert body["summary"]["all"]["trades"] == 3 and body["summary"]["ours"]["trades"] == 2
    assert {row["key"] for row in body["by_strategy"]} == {"a", trades_api.UNKNOWN}
    assert body["account"]["is_demo"] is True


def test_the_overview_can_show_only_the_engines_trades(client):
    body = client.get("/api/fx/overview?days=30&only_ours=true").json()

    assert body["totals"]["closed"] == 2 and body["totals"]["realised"] == 6.0
    assert body["totals"]["open"] == 0, "주문 표시가 없는 포지션은 엔진 것이 아니다"


def test_an_engine_position_counts_as_ours_even_without_recorded_strategies(client, monkeypatch):
    """진입 전략 기록이 없어도 엔진이 낸 주문(magic)이면 엔진 거래다."""
    from src.fx import broker
    mine = {**opened(4.0), "magic": broker.MAGIC}
    monkeypatch.setattr(fx_api, "fx_status", lambda: {
        "connected": True, "account": {"balance": 1.0, "equity": 5.0},
        "positions": [mine, opened(9.0, "a")]})

    body = client.get("/api/fx/overview?only_ours=true").json()

    assert body["totals"]["open"] == 1 and body["totals"]["unrealised"] == 4.0


def test_picking_a_strategy_narrows_everything_but_the_strategy_list(client):
    d = client.get("/api/fx/overview?strategy=a").json()

    assert d["strategy"] == "a"
    assert d["totals"] == {"realised": 6.0, "unrealised": 2.5, "net": 8.5,
                           "open": 1, "closed": 2}
    assert d["summary"]["all"]["trades"] == 2 and d["summary"]["all"]["wins"] == 1
    assert len(d["closed"]) == 2 and len(d["open"]) == 1
    assert [row["key"] for row in d["by_symbol"]] == ["EUR/USD"]
    # 전략 목록은 그대로 남는다 — 다른 전략으로 옮겨 갈 수 있어야 한다
    assert {row["key"] for row in d["by_strategy"]} == {"a", trades_api.UNKNOWN}


def test_the_unknown_row_can_be_picked_too(client):
    d = client.get(f"/api/fx/overview?strategy={trades_api.UNKNOWN}").json()

    assert d["totals"]["closed"] == 1 and d["totals"]["realised"] == 7.0
    assert d["totals"]["open"] == 0


def test_a_strategy_with_no_trades_shows_nothing_rather_than_everything(client):
    d = client.get("/api/fx/overview?strategy=nobody").json()

    assert d["totals"]["closed"] == 0 and d["totals"]["open"] == 0
    assert d["closed"] == [] and d["open"] == []


def test_without_a_pick_the_overview_is_unchanged(client):
    d = client.get("/api/fx/overview").json()

    assert d["strategy"] is None and d["totals"]["closed"] == 3


def test_the_overview_says_so_when_the_broker_is_unreachable(client, monkeypatch):
    monkeypatch.setattr(fx_api, "fx_status",
                        lambda: {"connected": False, "message": "MT5 꺼짐"})

    assert client.get("/api/fx/overview").status_code == 502


def test_the_trades_screen_is_reachable_from_every_screen(client):
    assert "거래 종합" in client.get("/trades").text
    for path in ("/", "/review", "/trades"):
        assert 'href="/trades"' in client.get(path).text, f"{path} 에 거래 종합 탭이 없다"
