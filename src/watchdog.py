"""
앱이 꺼져 있으면 다시 띄운다. Windows 예약 작업이 몇 분마다 부른다.

    .venv\\Scripts\\pythonw.exe -m src.watchdog

앱이 떠 있으면 아무것도 하지 않는다. 꺼져 있으면 start.bat --serve-only 를 최소화된
창으로 띄운다 — 엔진은 앱이 뜰 때 스스로 켜진다 (fx.autostart_engines).

**두 번 띄우지 않는다.** 로그인 직후에는 시작 프로그램이 앱을 띄우는 중일 수 있다.
포트가 닫혀 있어도 잠깐 기다렸다가 다시 본 뒤에만 띄운다. 앱이 둘이면 두 번째는
다른 포트로 뜨고, 사람이 그쪽 엔진을 켜면 같은 신호로 두 번 주문한다.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
HOST, PORT = "127.0.0.1", 8787
# 앱이 뜨는 데 걸리는 시간보다 길게 기다린다 (실측 10~20초)
SETTLE_SECONDS = 45
_SW_SHOWMINNOACTIVE = 7


def listening(host: str = HOST, port: int = PORT, timeout: float = 2.0) -> bool:
    with socket.socket() as probe:
        probe.settimeout(timeout)
        return probe.connect_ex((host, port)) == 0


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
    """앱이 꺼져 있으면 띄운다. 띄웠으면 True."""
    if listening():
        return False
    sleep(wait)
    if listening():
        return False
    launch()
    return True


def main() -> int:
    ensure_running()
    return 0


if __name__ == "__main__":
    sys.exit(main())
