"""
지지·저항 박스 (오더블록).

트레이딩뷰 지표 'Renewal_V 재구성'의 박스 계산을 그대로 옮겼다.

    스윙 고점   lookback 봉 전 고가가 그 뒤 lookback 봉의 고가보다 모두 높다
    지지 박스   종가가 스윙 고점을 넘으면, 그 사이 저가가 가장 낮은 봉의 고가~저가
    저항 박스   종가가 스윙 저점을 깨면, 그 사이 고가가 가장 높은 봉의 고가~저가
    깨진 박스   몸통이 박스를 뚫고 나가면 깨진 것으로 본다. 종가가 반대쪽으로
                다시 넘어오면 목록에서 지운다

봉마다 **가장 최근에 생긴, 아직 깨지지 않은** 박스 하나를 돌려준다. 그 봉까지의
값만 쓰므로 미래를 보지 않는다. 원본처럼 스윙 상태는 '고점'에서 시작하므로,
첫 스윙 저점이 나오기 전의 스윙 고점은 기록되지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HIGH, LOW = 0, 1


@dataclass
class _Swing:
    price: float
    index: int
    crossed: bool = False


@dataclass
class _Box:
    top: float
    btm: float
    broken: bool = False


def _swing_state(high: np.ndarray, low: np.ndarray, i: int, lookback: int, state: int) -> int:
    pivot = i - lookback
    if high[pivot] > high[pivot + 1:i + 1].max():
        return HIGH
    if low[pivot] < low[pivot + 1:i + 1].min():
        return LOW
    return state


def _box_between(high: np.ndarray, low: np.ndarray, start: int, end: int, *,
                 support: bool) -> _Box:
    """start 초과 end 미만 봉 가운데 저가가 가장 낮은(지지) / 고가가 가장 높은(저항) 봉."""
    window = slice(start + 1, end)
    at = start + 1 + int(np.argmin(low[window]) if support else np.argmax(high[window]))
    return _Box(top=float(high[at]), btm=float(low[at]))


def _age(boxes: list[_Box], *, broke, recovered) -> None:
    for at in range(len(boxes) - 1, -1, -1):
        box = boxes[at]
        if not box.broken:
            box.broken = broke(box)
        elif recovered(box):
            del boxes[at]


def _latest(boxes: list[_Box]) -> tuple[float, float]:
    live = next((box for box in boxes if not box.broken), None)
    return (live.top, live.btm) if live else (np.nan, np.nan)


def latest_boxes(open_: np.ndarray, high: np.ndarray, low: np.ndarray,
                 close: np.ndarray, lookback: int) -> dict[str, np.ndarray]:
    """봉마다 가장 최근의 살아 있는 지지·저항 박스 {sup_top, sup_btm, res_top, res_btm}."""
    out = {key: np.full(len(close), np.nan)
           for key in ("sup_top", "sup_btm", "res_top", "res_btm")}
    state = HIGH
    swing: dict[int, _Swing | None] = {HIGH: None, LOW: None}
    supports: list[_Box] = []
    resistances: list[_Box] = []
    for i in range(lookback, len(close)):
        new_state = _swing_state(high, low, i, lookback, state)
        if new_state != state:
            pivot = i - lookback
            swing[new_state] = _Swing((high if new_state == HIGH else low)[pivot], pivot)
        state = new_state
        body_low, body_high = min(open_[i], close[i]), max(open_[i], close[i])

        top = swing[HIGH]
        if top and not top.crossed and close[i] > top.price:
            top.crossed = True
            supports.insert(0, _box_between(high, low, top.index, i, support=True))
        _age(supports, broke=lambda box: body_low < box.btm,
             recovered=lambda box: close[i] > box.top)

        bottom = swing[LOW]
        if bottom and not bottom.crossed and close[i] < bottom.price:
            bottom.crossed = True
            resistances.insert(0, _box_between(high, low, bottom.index, i, support=False))
        _age(resistances, broke=lambda box: body_high > box.top,
             recovered=lambda box: close[i] < box.btm)

        out["sup_top"][i], out["sup_btm"][i] = _latest(supports)
        out["res_top"][i], out["res_btm"][i] = _latest(resistances)
    return out
