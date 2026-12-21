"""프로세스가 통째로 얼었을 때 스택을 남기는 장치 (src/launcher.py watch_for_freeze)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SCRIPT = """
import ctypes, sys, time
from pathlib import Path
from src.launcher import watch_for_freeze

watch_for_freeze(Path(sys.argv[1]), timeout=1.0, beat=0.2)
time.sleep(1.5)                     # 그냥 오래 걸리는 일 — 울리면 안 된다
if sys.argv[2] == "freeze":
    def stuck_in_a_native_call():
        # PyDLL 은 GIL 을 쥔 채 부른다 — 돌아오지 않는 MT5 호출과 같은 모습이다
        ctypes.PyDLL("kernel32").Sleep(2500)
    stuck_in_a_native_call()
"""


def run(tmp_path, mode: str) -> str:
    log = tmp_path / "freeze.log"
    subprocess.run([sys.executable, "-c", SCRIPT, str(log), mode],
                   cwd=str(ROOT), check=True, timeout=60)
    return log.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="kernel32 로 얼린다")
def test_a_frozen_process_leaves_where_it_was_stuck(tmp_path):
    text = run(tmp_path, "freeze")

    assert "Timeout" in text
    assert "stuck_in_a_native_call" in text


def test_slow_work_alone_leaves_nothing(tmp_path):
    assert run(tmp_path, "busy") == ""
