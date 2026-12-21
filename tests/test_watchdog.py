"""앱이 꺼져 있거나 얼어 있으면 다시 띄우는 감시 (src/watchdog.py)."""

import socket

import pytest

from src import watchdog


@pytest.fixture
def launched(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(watchdog, "launch", lambda: calls.append(1))
    monkeypatch.setattr(watchdog, "LOG", tmp_path / "watchdog.log")
    return calls


@pytest.fixture
def frozen(monkeypatch):
    """포트는 열려 있는데 대답이 없는 앱. 내리면 포트가 닫힌다."""
    state = {"up": True, "stopped": [], "ours": True}
    monkeypatch.setattr(watchdog, "listening", lambda: state["up"])
    monkeypatch.setattr(watchdog, "responding", lambda: False)
    monkeypatch.setattr(watchdog, "owner", lambda: 4242)
    monkeypatch.setattr(watchdog, "is_app", lambda pid: state["ours"])

    def stop(pid):
        state["stopped"].append(pid)
        state["up"] = False

    monkeypatch.setattr(watchdog, "stop", stop)
    return state


def test_listening_sees_an_open_port_and_a_closed_one():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        assert watchdog.listening(port=port) is True
    assert watchdog.listening(port=port, timeout=0.5) is False


def test_responding_tells_an_answering_server_from_a_silent_one():
    """포트만 열고 대답하지 않는 것 — 얼어붙은 앱이 밖에서 보이는 모습이다."""
    import http.server
    import threading

    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert watchdog.responding(port=server.server_address[1], timeout=5) is True
    finally:
        server.shutdown()
        server.server_close()
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        assert watchdog.responding(port=silent.getsockname()[1], timeout=0.5) is False


def test_owner_reads_the_listening_process_from_netstat(monkeypatch):
    monkeypatch.setattr(watchdog, "_run", lambda args: (
        "  TCP    127.0.0.1:8787         127.0.0.1:51682        CLOSE_WAIT      111\n"
        "  TCP    127.0.0.1:18787        0.0.0.0:0              LISTENING       222\n"
        "  TCP    127.0.0.1:8787         0.0.0.0:0              LISTENING       42600\n"))
    assert watchdog.owner() == 42600
    monkeypatch.setattr(watchdog, "_run", lambda args: "")
    assert watchdog.owner() is None


def test_a_frozen_app_is_stopped_and_started_again(launched, frozen):
    naps = []

    assert watchdog.ensure_running(sleep=naps.append) is True
    assert frozen["stopped"] == [4242] and launched == [1]
    assert naps == [watchdog.PROBE_GAP] * (watchdog.PROBE_TRIES - 1), "한 번 늦었다고 내리지 않는다"
    assert "4242" in watchdog.LOG.read_text(encoding="utf-8")


def test_an_app_that_answers_on_a_later_try_is_left_alone(launched, frozen, monkeypatch):
    answers = iter([False, True])
    monkeypatch.setattr(watchdog, "responding", lambda: next(answers))

    assert watchdog.ensure_running(sleep=lambda _: None) is False
    assert frozen["stopped"] == [] and launched == []


def test_someone_elses_program_on_the_port_is_never_stopped(launched, frozen):
    frozen["ours"] = False

    assert watchdog.ensure_running(sleep=lambda _: None) is False
    assert frozen["stopped"] == [] and launched == []


def test_no_second_copy_if_the_port_never_closes(launched, frozen, monkeypatch):
    """포트가 남아 있는데 띄우면 새 앱이 옆 포트로 뜬다 — 엔진 없는 앱이 된다."""
    monkeypatch.setattr(watchdog, "stop", lambda pid: frozen["stopped"].append(pid))

    assert watchdog.ensure_running(sleep=lambda _: None) is False
    assert frozen["stopped"] == [4242] and launched == []


def test_does_nothing_while_the_app_is_up(launched, monkeypatch):
    monkeypatch.setattr(watchdog, "listening", lambda: True)
    monkeypatch.setattr(watchdog, "responding", lambda: True)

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
