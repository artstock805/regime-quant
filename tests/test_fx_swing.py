"""
변곡점 손절 — 지정한 전략이 찬성한 진입은 직전 변곡점에 손절을 걸고, 그 거리의
정해진 배수에서 익절한다 (src/fx/swing.py).

지키려는 것:

    · 변곡점은 좌우 width 봉보다 낮은(높은) 봉이고, 오른쪽 width 봉이 지나야 쓴다
    · 진입가보다 불리한 쪽에 있는 가장 최근 변곡점을 손절로 쓴다
    · 지정한 전략이 찬성한 진입에만 듣는다. 변곡점이 없으면 평소 규칙으로 들어간다
    · 수량은 변곡점까지의 거리에 맞추고, 목표가는 체결가에서 그 거리의 reward 배다
    · 이렇게 연 포지션은 추가 진입도, 트레일링도, 신호 청산도 하지 않는다 —
      브로커에 걸린 손절과 목표가만이 닫는다

MT5 와 broker 는 전부 가짜다. 테스트가 돈을 움직이면 안 된다.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.fx import engine as eng
from src.fx import swing
from test_fx_defense import make_desk
from test_fx_engine import Signal

RENEWAL = "yt_renewal_v_ut_box_trend_1h"
DIP = 1.0940                        # 종가 1.1000 아래 60핍에 있는 스윙 저점
PEAK = 1.1060


def ramp(n: int = 600, *, dip_at: int | None = -10, peak_at: int | None = None,
         rising: bool = True) -> pd.DataFrame:
    """
    한 방향으로만 가는 봉. 그대로면 변곡점이 하나도 없다 — 넣은 것만 변곡점이다.
    """
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    close = np.linspace(1.0900, 1.1000, n) if rising else np.linspace(1.1100, 1.1000, n)
    low, high = close - 0.0006, close + 0.0006
    if dip_at is not None:
        low[dip_at] = DIP
    if peak_at is not None:
        high[peak_at] = PEAK
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": np.full(n, 100.0), "spread": np.full(n, 10.0)}, index=idx)


# ─── 변곡점 찾기 ─────────────────────────────────────────────────

def test_a_long_stops_at_the_last_swing_low_below_the_price():
    assert swing.stop(ramp(), "LONG", 5, 1.1000) == pytest.approx(DIP)


def test_a_short_stops_at_the_last_swing_high_above_the_price():
    df = ramp(dip_at=None, peak_at=-10, rising=False)
    assert swing.stop(df, "SHORT", 5, 1.1000) == pytest.approx(PEAK)


def test_a_swing_is_not_used_until_the_bars_to_its_right_have_closed():
    # 3봉 전의 저점은 좌우 5봉 기준으로 아직 확정되지 않았다
    assert swing.stop(ramp(dip_at=-3), "LONG", 5, 1.1000) is None


def test_a_swing_on_the_wrong_side_of_the_price_is_skipped():
    df = ramp()
    df.iloc[-30, df.columns.get_loc("low")] = 1.0900        # 더 오래된, 더 낮은 저점
    assert swing.stop(df, "LONG", 5, 1.0930) == pytest.approx(1.0900)


def test_no_swing_means_no_stop():
    assert swing.stop(ramp(dip_at=None), "LONG", 5, 1.1000) is None
    assert swing.stop(ramp(n=8, dip_at=-3), "LONG", 5, 1.1000) is None


def test_a_swing_too_close_for_the_spread_is_not_used():
    df = ramp()
    assert swing.stop(df, "LONG", 5, 1.1000, spread=0.0019) == pytest.approx(DIP)
    assert swing.stop(df, "LONG", 5, 1.1000, spread=0.0021) is None     # 60핍 < 3 × 21핍


def test_a_single_strategy_name_is_read_as_one_name():
    plan = swing.rules(Config({"fx": {"swing_exit": {"strategies": RENEWAL}}}))
    assert plan.strategies == (RENEWAL,)


def test_the_rules_come_from_the_config():
    plan = swing.rules(Config({"fx": {"swing_exit": {
        "strategies": [RENEWAL], "width": 7, "reward": 1.5}}}))
    assert plan.strategies == (RENEWAL,) and plan.width == 7 and plan.reward == 1.5
    assert swing.rules(Config({"fx": {}})).strategies == ()


# ─── 엔진 ────────────────────────────────────────────────────────

def voted(sig: Signal, *names: str) -> Signal:
    sig.votes = [SimpleNamespace(strategy=name, korean=name, weight=1.0, strength=1.0,
                                 contribution=1.0 * sig.direction, has_voice=True)
                 for name in names]
    return sig


@pytest.fixture
def desk(tmp_path, monkeypatch):
    trader, book, drive = make_desk(tmp_path, monkeypatch, final_stop=False)
    raw = dict(trader.cfg.raw)
    raw["fx"] = {**raw["fx"], "swing_exit": {"strategies": [RENEWAL], "width": 5,
                                             "reward": 2.0}}
    trader.cfg = Config(raw)
    monkeypatch.setattr(eng, "bars", lambda *a, **k: ramp())
    return trader, book, drive


def only(book) -> dict:
    (pos,) = book.live.values()
    return pos


def test_an_entry_the_strategy_voted_for_stops_at_the_swing_and_aims_twice_as_far(desk):
    trader, book, drive = desk
    drive(sig=voted(Signal("롱진입", 1), RENEWAL, "donchian"))
    pos = only(book)
    assert pos["stop_loss"] == pytest.approx(DIP)
    assert pos["take_profit"] == pytest.approx(1.1000 + 2 * (1.1000 - DIP))
    assert pos["comment"].endswith(swing.SUFFIX)


def test_the_size_is_fitted_to_the_swing_distance(desk, monkeypatch):
    trader, book, drive = desk
    asked = []
    monkeypatch.setattr(eng.broker, "lots_for_risk",
                        lambda symbol, side, entry, stop, money: asked.append(stop) or (0.10, ""))
    drive(sig=voted(Signal("롱진입", 1), RENEWAL))
    assert asked == [pytest.approx(DIP)]


def test_the_target_is_measured_from_the_fill_not_the_bar_close(desk):
    trader, book, drive = desk
    book.price = 1.1002                                   # 롱은 매도호가에 체결된다
    drive(sig=voted(Signal("롱진입", 1, close=1.1000), RENEWAL))
    pos = only(book)
    assert pos["take_profit"] == pytest.approx(1.1002 + 2 * (1.1002 - DIP))
    assert trader.state.opened[0]["risk_per_unit"] == pytest.approx(1.1002 - DIP)


def test_a_short_entry_mirrors_it(desk, monkeypatch):
    trader, book, drive = desk
    monkeypatch.setattr(eng, "bars",
                        lambda *a, **k: ramp(dip_at=None, peak_at=-10, rising=False))
    drive(sig=voted(Signal("숏진입", -1, stop=1.1050, target=1.0900), RENEWAL))
    pos = only(book)
    assert pos["side"] == "SHORT"
    assert pos["stop_loss"] == pytest.approx(PEAK)
    assert pos["take_profit"] == pytest.approx(1.1000 - 2 * (PEAK - 1.1000))


def test_an_entry_without_that_strategy_follows_the_usual_rules(desk):
    trader, book, drive = desk
    drive(sig=voted(Signal("롱진입", 1), "donchian"))
    pos = only(book)
    assert pos["comment"].endswith("m0") and pos["stop_loss"] is None


def test_a_vote_against_the_entry_does_not_count(desk):
    trader, book, drive = desk
    sig = voted(Signal("롱진입", 1), "donchian")
    sig.votes.append(SimpleNamespace(strategy=RENEWAL, korean="", weight=1.0, strength=1.0,
                                     contribution=-1.0, has_voice=True))
    drive(sig=sig)
    assert only(book)["comment"].endswith("m0")


def test_without_a_swing_the_entry_follows_the_usual_rules(desk, monkeypatch):
    trader, book, drive = desk
    monkeypatch.setattr(eng, "bars", lambda *a, **k: ramp(dip_at=None))
    drive(sig=voted(Signal("롱진입", 1), RENEWAL))
    assert only(book)["comment"].endswith("m0")


def test_a_swing_position_is_never_added_to(desk):
    trader, book, drive = desk
    drive(sig=voted(Signal("롱진입", 1), RENEWAL))
    drive(price=1.0945)                                   # 평소라면 1단계 추가 자리
    assert len(book.live) == 1


def test_a_swing_position_is_not_closed_by_a_signal(desk):
    trader, book, drive = desk
    drive(sig=voted(Signal("롱진입", 1), RENEWAL))
    drive(sig=Signal("청산", 0))
    drive(sig=Signal("숏진입", -1, stop=1.1050, target=1.0900))
    pos = only(book)
    assert pos["side"] == "LONG" and pos["comment"].endswith(swing.SUFFIX)


def test_the_trailing_stop_leaves_a_swing_position_alone(tmp_path, monkeypatch):
    trader, book, drive = make_desk(tmp_path, monkeypatch, final_stop=False, leverage=100,
                                    add_gap=0.40, trail_start=0.07, trail_gap=0.03)
    raw = dict(trader.cfg.raw)
    raw["fx"] = {**raw["fx"], "swing_exit": {"strategies": [RENEWAL], "width": 5,
                                             "reward": 2.0}}
    trader.cfg = Config(raw)
    monkeypatch.setattr(eng, "bars", lambda *a, **k: ramp())
    monkeypatch.setattr(eng, "positions", lambda: {
        k: {**v, "current_price": 1.1030} for k, v in book.live.items()})   # +27%
    drive(sig=voted(Signal("롱진입", 1), RENEWAL))
    trader._trail()
    assert only(book)["stop_loss"] == pytest.approx(DIP)

    # 같은 자리의 평소 진입은 끌어올려진다 — 위가 헛통과가 아님을 보인다
    book.live.clear()
    drive(sig=voted(Signal("롱진입", 1), "donchian"))
    trader._trail()
    assert only(book)["stop_loss"] == pytest.approx(1.1000 * (1 + (0.2727 - 0.03) / 100), abs=1e-5)


def test_the_status_shows_the_swing_rules(desk):
    trader, book, drive = desk
    assert trader.status()["swing_exit"] == {"strategies": [RENEWAL], "width": 5,
                                             "reward": 2.0}
