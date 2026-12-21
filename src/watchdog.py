"""
앱이 꺼져 있거나 **얼어 있으면** 다시 띄운다. Windows 예약 작업이 몇 분마다 부른다.

    .venv\\Scripts\\pythonw.exe -m src.watchdog

앱이 떠서 대답하면 아무것도 하지 않는다. 꺼져 있으면 start.bat --serve-only 를 최소화된
창으로 띄운다 — 엔진은 앱이 뜰 때 스스로 켜진다 (fx.autostart_engines).

**포트가 열려 있다고 살아 있는 것이 아니다.** 실제로 있었던 일이다: PC 가 이틀 넘게
절전에 있다 깨어난 뒤 MT5 호출 하나가 돌아오지 않아 프로세스가 통째로 얼었다.
포트는 열린 채라 이 감시는 "떠 있다"고 보고 한 시간 넘게 그냥 두었고, 그동안 엔진은
한 바퀴도 돌지 못했다. 그래서 첫 화면을 실제로 받아 본다. 여러 번 물어도 대답이
없으면 그 프로세스를 내리고 다시 띄운다 — 우리 앱(src.launcher)일 때만.

**두 번 띄우지 않는다.** 로그인 직후에는 시작 프로그램이 앱을 띄우는 중일 수 있다.
포트가 닫혀 있어도 잠깐 기다렸다가 다시 본 뒤에만 띄운다. 앱이 둘이면 두 번째는
다른 포트로 뜨고, 사람이 그쪽 엔진을 켜면 같은 신호로 두 번 주문한다.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
HOST, PORT = "127.0.0.1", 8787
# 앱이 뜨는 데 걸리는 시간보다 길게 기다린다 (실측 10~20초)
SETTLE_SECONDS = 45
_SW_SHOWMINNOACTIVE = 7
# 바퀴가 도는 중에도 첫 화면은 1초 안에 온다. 한 번 늦었다고 내리지 않는다.
PROBE_TIMEOUT = 10
PROBE_TRIES = 3
PROBE_GAP = 20
# 내린 뒤 포트가 닫히기까지 (실측: 3초로는 모자라 새 앱이 옆 포트로 떴다)
CLOSE_SECONDS = 30
LOG = ROOT / "runs" / "watchdog.log"


def listening(host: str = HOST, port: int = PORT, timeout: float = 2.0) -> bool:
    with socket.socket() as probe:
        probe.settimeout(timeout)
        return probe.connect_ex((host, port)) == 0


def responding(host: str = HOST, port: int = PORT,
               timeout: float = PROBE_TIMEOUT) -> bool:
    """첫 화면이 실제로 오는가. MT5 를 건드리지 않는 화면이라 느릴 이유가 없다."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/", timeout=timeout) as reply:
            return reply.status == 200
    except (OSError, ValueError):
        return False


def _run(args: list[str]) -> str:
    done = subprocess.run(args, capture_output=True, text=True, errors="replace",
                          timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    return done.stdout


def owner(port: int = PORT) -> int | None:
    """그 포트를 열고 있는 프로세스."""
    for line in _run(["netstat", "-ano", "-p", "TCP"]).splitlines():
        parts = line.split()
        if (len(parts) == 5 and parts[3] == "LISTENING"
                and parts[1].endswith(f":{port}") and parts[4].isdigit()):
            return int(parts[4])
    return None


def is_app(pid: int) -> bool:
    """우리 앱인가. 같은 포트를 쓰는 남의 프로그램은 내리지 않는다."""
    line = _run(["powershell", "-NoProfile", "-Command",
                 f'(Get-CimInstance Win32_Process -Filter "ProcessId={int(pid)}").CommandLine'])
    return "src.launcher" in line


def stop(pid: int) -> None:
    _run(["taskkill", "/PID", str(int(pid)), "/F"])


def note(message: str) -> None:
    """내리고 다시 띄운 일을 남긴다 — 얼마나 자주 어는지 알 수 있게."""
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as out:
            out.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")
    except OSError:
        pass


def revive(sleep: Callable[[float], None] = time.sleep) -> bool:
    """떠 있는데 대답이 없는 앱을 내리고 다시 띄운다. 띄웠으면 True."""
    for attempt in range(PROBE_TRIES):
        if responding():
            return False
        if attempt < PROBE_TRIES - 1:
            sleep(PROBE_GAP)
    pid = owner()
    if pid is None or not is_app(pid):
        note(f"대답이 없지만 우리 앱이 아니어서 그대로 둠 (pid {pid})")
        return False
    stop(pid)
    for _ in range(CLOSE_SECONDS):
        if not listening():
            break
        sleep(1)
    else:
        note(f"대답 없는 앱(pid {pid})을 내렸지만 포트가 닫히지 않아 띄우지 않음")
        return False
    launch()
    note(f"대답 없는 앱(pid {pid})을 내리고 다시 띄움")
    return True


def launch() -> None:
    """앱을 최소화된 새 창으로 띄운다. 이 프로세스가 끝나도 앱은 남는다."""
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = _SW_SHOWMINNOACTIVE
    subprocess.Popen(
        ["cmd.exe", "/c", str(ROOT / "windows" / "start.bat"), "--serve-only"],
        cwd=str(ROOT), startupinfo=startup,
        creationflags=subprocess.CREATE_NEW_CONSOLE)


def ensure_running(wait: float = SETTLE_SECONDS,
                   sleep: Callable[[float], None] = time.sleep) -> bool:
    """앱이 꺼져 있거나 얼어 있으면 띄운다. 띄웠으면 True."""
    if listening():
        return revive(sleep)
    sleep(wait)
    if listening():
        return False
    launch()
    note("꺼져 있던 앱을 띄움")
    return True


def main() -> int:
    ensure_running()
    return 0


if __name__ == "__main__":
    sys.exit(main())
