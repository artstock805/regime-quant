"""
성적 부진 전략 자동 제외 — 실거래 성적이 나쁜 전략을 투표에서 뺀다 (src/fx/pruning.py).

지키려는 것:

    · 그 전략이 찬성한 진입이 min_trades 건 이상 청산됐고 실현손익 합이 마이너스면 뺀다
    · 건수는 **진입**으로 센다 — 분할 진입으로 다리가 여럿인 묶음도 한 건이다
    · 건수가 모자라거나 손익이 플러스면 건드리지 않는다
    · 한 번 뺀 전략은 파일에 남아 재시작해도, 기록이 조회 기간 밖으로 밀려나도 빠져 있다
    · 엔진이 낸 거래, 자기 군의 거래만 센다
    · 성적을 못 읽어도 매매는 계속 돈다

MT5 와 broker 는 전부 가짜다. 테스트가 돈을 움직이면 안 된다.
"""

from __future__ import annotations

import json

import pytest

from src.config import Config
from src.fx import pruning
from test_fx_defense import make_desk

BAD, GOOD = "vixfix_reversal", "vwap_reversion"


def trade(n: int, profit: float, *names: str, suffix: str = "p500m0", ours: bool = True,
          group: str = "main") -> dict:
    return {"position_id": 1000 + n, "comment": f"rqEURUSD25060{n % 10}{n:04d}00{suffix}"[:31],
            "profit": profit, "ours": ours, "group": group,
            "strategies": [{"strategy": name, "korean": name.upper()} for name in names]}


def losing(count: int, name: str = BAD, each: float = -5.0) -> list[dict]:
    return [trade(n, each, name) for n in range(count)]


# ─── 성적 세기 ───────────────────────────────────────────────────

def test_every_strategy_that_voted_for_an_entry_gets_its_result():
    got = pruning.records([trade(1, -10.0, BAD, GOOD), trade(2, 4.0, GOOD)])
    assert got[BAD] == {"strategy": BAD, "korean": "VIXFIX_REVERSAL", "trades": 1, "net": -10.0}
    assert got[GOOD]["trades"] == 2 and got[GOOD]["net"] == pytest.approx(-6.0)


def test_the_legs_of_one_basket_count_as_one_entry():
    legs = [trade(1, -30.0, BAD, suffix="p500m0"), trade(1, 12.0, BAD, suffix="p500m1"),
            trade(1, 3.0, BAD, suffix="p500h")]
    got = pruning.records(legs)[BAD]
    assert got["trades"] == 1 and got["net"] == pytest.approx(-15.0)


def test_a_trade_without_a_known_strategy_is_nobodys():
    assert pruning.records([trade(1, -10.0)]) == {}


def test_ten_losing_entries_are_enough_and_nine_are_not():
    rule = pruning.Rules(enabled=True, min_trades=10)
    assert pruning.losers(pruning.records(losing(9)), rule) == []
    (row,) = pruning.losers(pruning.records(losing(10)), rule)
    assert row["strategy"] == BAD and row["trades"] == 10 and row["net"] == pytest.approx(-50.0)


def test_a_strategy_in_profit_stays_however_many_trades_it_has():
    rule = pruning.Rules(enabled=True, min_trades=10)
    assert pruning.losers(pruning.records(losing(20, each=1.0)), rule) == []
    assert pruning.losers(pruning.records(losing(20, each=0.0)), rule) == []


def test_what_is_already_gone_is_not_reported_again():
    rule = pruning.Rules(enabled=True, min_trades=10)
    assert pruning.losers(pruning.records(losing(10)), rule, skip={BAD: {}}) == []


def test_the_list_survives_on_disk(tmp_path):
    file = tmp_path / "deep" / "pruned.json"
    assert pruning.load(file) == {}
    pruning.add(file, [{"strategy": BAD, "korean": "빅스", "trades": 10, "net": -50.0}],
                "2026-12-17T01:00:00+00:00")
    assert pruning.load(file)[BAD]["net"] == -50.0
    assert json.loads(file.read_text(encoding="utf-8"))[BAD]["at"].startswith("2026-12-17")


def test_an_entry_with_a_leg_still_open_is_not_counted_yet():
    legs = [trade(1, -30.0, BAD, suffix="p500m1"), trade(2, -5.0, BAD)]
    still_open = {pruning.entry_key({"comment": legs[0]["comment"][:-2] + "m0"})}
    got = pruning.records(legs, still_open)[BAD]
    assert got["trades"] == 1 and got["net"] == pytest.approx(-5.0)


def test_adding_keeps_what_a_person_wrote_and_leaves_no_temp_file(tmp_path):
    file = tmp_path / "pruned.json"
    file.write_text(json.dumps({BAD: {"strategy": BAD, "keep": True}}), encoding="utf-8")
    pruning.add(file, [{"strategy": BAD, "korean": "", "trades": 10, "net": -50.0},
                       {"strategy": GOOD, "korean": "", "trades": 12, "net": -1.0}], "now")
    listed = pruning.load(file)
    assert listed[BAD] == {"strategy": BAD, "keep": True}
    assert pruning.banned(listed) == {GOOD}
    assert [p.name for p in tmp_path.iterdir()] == ["pruned.json"]


def test_entries_that_are_not_objects_are_ignored(tmp_path):
    file = tmp_path / "pruned.json"
    file.write_text(json.dumps({BAD: "oops", GOOD: {"strategy": GOOD}}), encoding="utf-8")
    assert list(pruning.load(file)) == [GOOD]


def test_a_broken_file_reads_as_empty(tmp_path):
    file = tmp_path / "pruned.json"
    file.write_text("{not json", encoding="utf-8")
    assert pruning.load(file) == {}


def test_the_rules_come_from_the_config():
    rule = pruning.rules(Config({"fx": {"prune": {"enabled": True, "min_trades": 7}}}))
    assert rule.enabled and rule.min_trades == 7
    assert not pruning.rules(Config({"fx": {}})).enabled


# ─── 엔진 ────────────────────────────────────────────────────────

@pytest.fixture
def desk(tmp_path, monkeypatch):
    trader, book, drive = make_desk(tmp_path, monkeypatch, final_stop=False)
    raw = dict(trader.cfg.raw)
    raw["fx"] = {**raw["fx"], "prune": {"enabled": True, "min_trades": 10,
                                        "file": str(tmp_path / "pruned.json")}}
    trader.cfg = Config(raw)
    record: list[dict] = []
    trader.live_record = lambda: list(record)
    return trader, record, drive


def names(trader) -> set[str]:
    return {s.name for s in trader.strategies()}


def test_a_losing_strategy_leaves_the_vote(desk):
    trader, record, drive = desk
    assert BAD in names(trader)
    record.extend(losing(10))
    drive()
    assert BAD not in names(trader) and GOOD in names(trader)
    assert [r["strategy"] for r in trader.status()["pruned"]] == [BAD]


def test_it_is_journalled_once(desk):
    trader, record, drive = desk
    record.extend(losing(10))
    drive()
    drive()
    rows = trader.journal.tail(100, kinds=["prune"])
    assert len(rows) == 1 and rows[0]["strategy"] == BAD and rows[0]["trades"] == 10


def test_it_stays_out_after_the_history_forgets(desk):
    trader, record, drive = desk
    record.extend(losing(10))
    drive()
    record.clear()
    drive()
    assert BAD not in names(trader)


def test_a_strategy_a_person_switched_back_on_stays_on(desk):
    trader, record, drive = desk
    record.extend(losing(10))
    drive()
    file = pruning.path(trader.cfg)
    listed = pruning.load(file)
    listed[BAD]["keep"] = True
    file.write_text(json.dumps(listed), encoding="utf-8")
    drive()
    assert BAD in names(trader) and trader.status()["pruned"] == []
    assert len(trader.journal.tail(100, kinds=["prune"])) == 1


def test_a_basket_with_an_open_leg_does_not_count_against_it(desk):
    trader, record, drive = desk
    record.extend(losing(10))
    # 첫 거래와 같은 묶음의 다리 하나가 아직 열려 있다 — 끝난 진입은 9건뿐이다
    trader._known = {"1": {"ticket": 1, "symbol": "GBPUSD",
                           "comment": record[0]["comment"][:-2] + "m1"}}
    trader._prune()
    assert BAD in names(trader)
    trader._known = {}
    trader._prune()
    assert BAD not in names(trader)


def test_a_malformed_record_does_not_stop_trading(desk):
    trader, record, drive = desk
    record.append({"ours": True, "group": "main", "comment": "x", "profit": "많이",
                   "strategies": [{"strategy": BAD}]})
    out = drive()
    assert out["last_error"] is None
    assert trader.journal.tail(10, kinds=["error"])[0]["where"] == "prune"


def test_nothing_leaves_before_the_threshold(desk):
    trader, record, drive = desk
    record.extend(losing(9))
    drive()
    assert BAD in names(trader) and trader.status()["pruned"] == []


def test_other_apps_and_the_other_group_do_not_count(desk):
    trader, record, drive = desk
    record.extend(trade(n, -5.0, BAD, ours=False) for n in range(10))
    record.extend(trade(n + 20, -5.0, BAD, group="short") for n in range(10))
    drive()
    assert BAD in names(trader)


def test_an_unreadable_record_does_not_stop_trading(desk):
    trader, record, drive = desk

    def broken():
        raise RuntimeError("MT5 연결 안 됨")

    trader.live_record = broken
    out = drive()
    assert out["last_error"] is None and BAD in names(trader)
    assert trader.journal.tail(10, kinds=["error"])[0]["where"] == "prune"


def test_it_does_nothing_when_switched_off(desk):
    trader, record, drive = desk
    raw = dict(trader.cfg.raw)
    raw["fx"] = {**raw["fx"], "prune": {**raw["fx"]["prune"], "enabled": False}}
    trader.cfg = Config(raw)
    record.extend(losing(10))
    drive()
    assert BAD in names(trader)


def test_an_engine_without_a_record_source_prunes_nothing(desk):
    trader, record, drive = desk
    trader.live_record = None
    drive()
    assert BAD in names(trader)
