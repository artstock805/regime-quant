"""
거래 종합 — 지금 들고 있는 거래와 끝난 거래를 **한 화면에서** 본다.

    GET /trades            거래 종합 화면
    GET /api/fx/overview   열린 포지션 + 닫힌 거래 + 전략별·종목별 성적

FX 상황판은 열린 포지션을 옆 칸에, 닫힌 거래를 아래 표에 따로 둔다. 전략을 직접
돌려 보며 계속 쓸지 정하려면 "이 전략이 지금까지 얼마를 벌었고 지금 얼마를 들고
있나"를 한 줄로 봐야 한다. 그 표가 이 화면의 중심이다.

숫자는 FX 상황판과 **같은 함수**에서 온다(fx_api 의 _enriched·_block·fx_status).
따로 계산하면 두 화면의 숫자가 언젠가 어긋난다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..fx import broker
from . import fx_api

STATIC = Path(__file__).parent / "static"
router = APIRouter()

# 우리 장부에 진입 전략이 없는 거래 — 남의 앱·사람 손, 또는 기록을 남기기 전의 것.
UNKNOWN = "unknown"
UNKNOWN_LABEL = "전략 미상"
CLOSED_LIMIT = 500


def _lead_strategy(trade: dict) -> tuple[str, str]:
    """
    이 거래를 **가장 세게 민 전략** (이름, 화면 표시). 진입은 투표로 정해지지만
    성적을 찬성한 전략 모두에 붙이면 한 거래가 여러 번 세어져 합이 전체를 넘는다.
    """
    votes = trade.get("strategies") or []
    if not votes:
        return UNKNOWN, UNKNOWN_LABEL
    lead = votes[0]
    return str(lead["strategy"]), str(lead.get("korean") or lead["strategy"])


def _symbol(trade: dict) -> tuple[str, str]:
    name = str(trade.get("display") or trade.get("symbol") or "")
    return name, name


def floating(position: dict) -> float:
    """열린 포지션의 평가손익. 스왑은 이미 계좌에서 빠져나가고 있으므로 더한다."""
    return float(position.get("profit") or 0.0) + float(position.get("swap") or 0.0)


def _grouped(closed: list[dict], open_: list[dict],
             key_of: Callable[[dict], tuple[str, str]]) -> list[dict[str, Any]]:
    labels: dict[str, str] = {}
    done: dict[str, list[dict]] = {}
    live: dict[str, list[dict]] = {}
    for bucket, rows in ((done, closed), (live, open_)):
        for row in rows:
            key, label = key_of(row)
            labels.setdefault(key, label)
            bucket.setdefault(key, []).append(row)
    out = []
    for key, label in labels.items():
        block = fx_api._block(done.get(key, []))
        unrealised = round(sum(floating(p) for p in live.get(key, [])), 2)
        out.append({"key": key, "label": label, "closed": block,
                    "open": len(live.get(key, [])), "unrealised": unrealised,
                    "total": round(block["net"] + unrealised, 2)})
    # 활동이 많은 쪽이 위. 모르는 묶음은 맨 아래 — 엔진 성적을 읽는 데 방해가 된다.
    out.sort(key=lambda r: (r["key"] == UNKNOWN,
                            -(r["closed"]["trades"] + r["open"]), r["label"]))
    return out


def by_strategy(closed: list[dict], open_: list[dict]) -> list[dict[str, Any]]:
    """전략별 성적: 끝난 거래의 실현손익 + 지금 들고 있는 거래의 평가손익."""
    return _grouped(closed, open_, _lead_strategy)


def by_symbol(closed: list[dict], open_: list[dict]) -> list[dict[str, Any]]:
    """종목별 성적."""
    return _grouped(closed, open_, _symbol)


@router.get("/trades")
def trades_page() -> FileResponse:
    return FileResponse(STATIC / "trades.html", headers=fx_api.NO_CACHE)


@router.get("/api/fx/overview")
def overview(days: int = 90, only_ours: bool = False,
             strategy: str | None = None) -> dict[str, Any]:
    """
    열린 거래와 닫힌 거래를 한 번에. only_ours 면 엔진이 낸 것만 본다.

    strategy 를 주면 **그 전략이 가장 세게 민 거래만** 남긴다 — 손익·승률·종목별
    성적·거래 목록이 전부 그 전략의 것이 된다. 전략별 성적만은 그대로 둔다.
    화면이 그 목록에서 전략을 고르므로, 좁혀 버리면 다른 전략으로 옮겨 갈 수 없다.
    """
    status = fx_api.fx_status()
    if not status.get("connected"):
        raise HTTPException(502, status.get("message") or "MT5 연결 안 됨")
    closed, _ = fx_api._enriched(days)
    open_ = list(status["positions"])
    if only_ours:
        closed = [t for t in closed if t["ours"]]
        open_ = [p for p in open_ if broker.ours(p)]
    strategy_rows = by_strategy(closed, open_)
    if strategy:
        closed = [t for t in closed if _lead_strategy(t)[0] == strategy]
        open_ = [p for p in open_ if _lead_strategy(p)[0] == strategy]

    realised = round(sum(t["profit"] for t in closed), 2)
    unrealised = round(sum(floating(p) for p in open_), 2)
    return {
        "days": days,
        "only_ours": only_ours,
        "strategy": strategy or None,
        "account": status["account"],
        "totals": {"realised": realised, "unrealised": unrealised,
                   "net": round(realised + unrealised, 2),
                   "open": len(open_), "closed": len(closed)},
        "summary": {"all": fx_api._block(closed),
                    "ours": fx_api._block([t for t in closed if t["ours"]])},
        "by_strategy": strategy_rows,
        "by_symbol": by_symbol(closed, open_),
        "open": open_,
        "closed": closed[:CLOSED_LIMIT],
        "truncated": max(0, len(closed) - CLOSED_LIMIT),
    }
