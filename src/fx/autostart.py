"""
서버가 뜰 때 엔진을 자동으로 켠다 — **설정으로 켰을 때만**.

엔진의 기본은 "꺼진 채로 시작한다"이다. PC 가 재부팅된 뒤에도 사람이 누르지 않고
이어서 돌게 하려면 config 의 fx.autostart_engines 를 true 로 둔다.

    · MT5 터미널이 뜨고 로그인될 때까지 기다린다 (부팅 직후에는 시간이 걸린다)
    · **데모 계좌에서만** 켠다. 실계좌가 붙어 있으면 켜지 않고 기록만 남긴다
    · 서버 시작을 막지 않도록 별도 스레드에서 돈다
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from ..config import Config, load_config
from . import engine
from .mt5 import MT5Error, account

logger = logging.getLogger(__name__)
RETRY_SECONDS = 15
ATTEMPTS = 40          # 15초 × 40 = 10분


def enabled(cfg: Config) -> bool:
    return bool(cfg.get("fx.autostart_engines", False))


def _wait_for_account(attempts: int, wait: float, sleep: Callable[[float], None]):
    for attempt in range(1, attempts + 1):
        try:
            return account()
        except MT5Error as exc:
            logger.info("자동 시작: MT5 연결 대기 %d/%d (%s)", attempt, attempts, exc)
            if attempt < attempts:
                sleep(wait)
    return None


def start_engines(attempts: int = ATTEMPTS, wait: float = RETRY_SECONDS,
                  sleep: Callable[[float], None] = time.sleep) -> list[str]:
    """MT5 가 붙으면 모든 군의 엔진을 켠다. 켠 군의 이름을 돌려준다."""
    acct = _wait_for_account(attempts, wait, sleep)
    if acct is None:
        logger.warning("자동 시작: MT5 에 연결하지 못해 엔진을 켜지 않았습니다")
        return []
    journal = engine.trader("main").journal
    if not acct.is_demo:
        journal.write("engine", event="autostart_skipped", login=acct.login,
                      reason="데모 계좌가 아니어서 자동으로 켜지 않았습니다")
        return []
    started = []
    for group in engine.GROUPS:
        try:
            engine.trader(group).start()
        except MT5Error as exc:
            journal.write("error", where="autostart", group=group, message=str(exc))
            continue
        started.append(group)
    journal.write("engine", event="autostart", groups=started)
    return started


def begin(cfg: Config | None = None) -> threading.Thread | None:
    """설정이 켜져 있으면 자동 시작 스레드를 띄운다. 꺼져 있으면 아무것도 하지 않는다."""
    if not enabled(cfg or load_config()):
        return None
    thread = threading.Thread(target=start_engines, name="fx-autostart", daemon=True)
    thread.start()
    return thread
