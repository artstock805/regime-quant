"""서버가 뜰 때 엔진을 자동으로 켜는 기능 (src/fx/autostart.py)."""

from types import SimpleNamespace

import pytest

from src.fx import autostart
from src.fx.mt5 import MT5Error

DEMO = SimpleNamespace(login=1, is_demo=True)
LIVE = SimpleNamespace(login=2, is_demo=False)


class FakeJournal:
    def __init__(self):
        self.rows = []

    def write(self, kind, **fields):
        self.rows.append({"kind": kind, **fields})


class FakeTrader:
    def __init__(self, journal, fails=False):
        self.journal, self.fails, self.started = journal, fails, 0

    def start(self):
        if self.fails:
            raise MT5Error("연결 끊김")
        self.started += 1


class FakeConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


@pytest.fixture
def desk(monkeypatch):
    journal = FakeJournal()
    traders = {name: FakeTrader(journal) for name in autostart.engine.GROUPS}
    monkeypatch.setattr(autostart.engine, "trader", lambda group="main": traders[group])
    return SimpleNamespace(journal=journal, traders=traders)


def test_autostart_is_off_unless_configured(monkeypatch):
    monkeypatch.setattr(autostart, "start_engines",
                        lambda: pytest.fail("설정이 꺼져 있는데 켰다"))

    assert autostart.begin(FakeConfig({})) is None


def test_autostart_runs_in_the_background_when_configured(monkeypatch):
    calls = []
    monkeypatch.setattr(autostart, "start_engines", lambda: calls.append(1))

    thread = autostart.begin(FakeConfig({"fx.autostart_engines": True}))
    thread.join(5)

    assert calls == [1] and thread.daemon


def test_starts_every_group_on_a_demo_account(desk, monkeypatch):
    monkeypatch.setattr(autostart, "account", lambda: DEMO)

    started = autostart.start_engines()

    assert started == list(autostart.engine.GROUPS)
    assert all(t.started == 1 for t in desk.traders.values())
    assert desk.journal.rows[-1]["event"] == "autostart"


def test_never_starts_on_a_live_account(desk, monkeypatch):
    monkeypatch.setattr(autostart, "account", lambda: LIVE)

    assert autostart.start_engines() == []
    assert all(t.started == 0 for t in desk.traders.values())
    assert desk.journal.rows[-1]["event"] == "autostart_skipped"


def test_waits_until_mt5_is_connected(desk, monkeypatch):
    answers = [MT5Error("터미널 없음"), MT5Error("로그인 전"), DEMO]
    naps = []

    def flaky():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(autostart, "account", flaky)

    started = autostart.start_engines(attempts=5, wait=7, sleep=naps.append)

    assert started == list(autostart.engine.GROUPS) and naps == [7, 7]


def test_gives_up_when_mt5_never_connects(desk, monkeypatch):
    def down():
        raise MT5Error("터미널 없음")

    monkeypatch.setattr(autostart, "account", down)

    assert autostart.start_engines(attempts=3, wait=0, sleep=lambda _: None) == []
    assert all(t.started == 0 for t in desk.traders.values())


def test_one_group_failing_does_not_block_the_other(desk, monkeypatch):
    monkeypatch.setattr(autostart, "account", lambda: DEMO)
    desk.traders["main"].fails = True

    assert autostart.start_engines() == ["short"]
    assert desk.journal.rows[0]["kind"] == "error"
