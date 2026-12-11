"""앱이 꺼져 있으면 다시 띄우는 감시 (src/watchdog.py)."""

import socket

import pytest

from src import watchdog


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(watchdog, "launch", lambda: calls.append(1))
    return calls


def test_listening_sees_an_open_port_and_a_closed_one():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        assert watchdog.listening(port=port) is True
    assert watchdog.listening(port=port, timeout=0.5) is False


def test_does_nothing_while_the_app_is_up(launched, monkeypatch):
    monkeypatch.setattr(watchdog, "listening", lambda: True)

    assert watchdog.ensure_running(sleep=lambda _: pytest.fail("기다릴 이유가 없다")) is False
    assert launched == []


def test_starts_the_app_when_it_stays_down(launched, monkeypatch):
    naps = []
    monkeypatch.setattr(watchdog, "listening", lambda: False)

    assert watchdog.ensure_running(wait=45, sleep=naps.append) is True
    assert launched == [1] and naps == [45]


def test_never_starts_a_second_copy_while_the_app_is_still_booting(launched, monkeypatch):
    """로그인 직후: 시작 프로그램이 띄우는 중이라 처음엔 포트가 닫혀 있다."""
    answers = iter([False, True])
    monkeypatch.setattr(watchdog, "listening", lambda: next(answers))

    assert watchdog.ensure_running(sleep=lambda _: None) is False
    assert launched == []


def test_launch_runs_the_start_script_without_a_browser(monkeypatch):
    seen = {}
    monkeypatch.setattr(watchdog.subprocess, "Popen",
                        lambda args, **kwargs: seen.update(args=args, **kwargs))

    watchdog.launch()

    assert seen["args"][-2].endswith("start.bat") and seen["args"][-1] == "--serve-only"
    assert seen["creationflags"] == watchdog.subprocess.CREATE_NEW_CONSOLE
