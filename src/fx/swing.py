"""
변곡점 손절 — 지정한 전략이 찬성한 진입의 손절과 목표가.

    손절     직전 변곡점. 롱은 직전 스윙 저점, 숏은 직전 스윙 고점이다.
    목표가   체결가에서 손절 거리의 reward 배 (2.0 → 익절:손절 = 2:1).
    수량     손절에 맞았을 때 잔고의 risk_per_trade 를 잃는 크기.

**변곡점**은 좌우 width 봉보다 낮은(높은) 봉이다. 오른쪽 width 봉이 마감해야
확정되므로 그 전에는 쓰지 않는다 — 지금 막 찍은 저점은 아직 저점인지 모른다.
진입가보다 불리한 쪽에 있는 가장 최근 것을 쓴다. 최근 LOOKBACK 개 안에 없으면
이 규칙으로 들어가지 않고 평소 규칙을 따른다. 변곡점이 스프레드의 MIN_SPREADS 배
보다 가까울 때도 그렇다 — 손절 거리의 큰 부분이 스프레드면 수량이 부풀고, 맞았을
때 잃는 돈이 정한 위험보다 훨씬 커진다.

이렇게 연 포지션은 **역행 대응의 묶음이 아니다.** 추가 진입도, 트레일링도, 신호
청산도 하지 않는다 — 브로커에 걸린 손절과 목표가만이 닫는다. 그래야 정한 비율이
지켜진다. 계좌 손실 한도와 킬 스위치는 그대로 듣는다.

표식은 주문 태그 끝의 `sw` 다. 역행 대응의 표식(m0·m1·h)과 겹치지 않으므로
src/fx/defense.py 는 이 포지션을 묶음으로 읽지 않는다. 재시작해도 태그에서 읽는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SUFFIX = "sw"
LOOKBACK = 20                      # 최근 변곡점 몇 개까지 거슬러 보는가
MIN_SPREADS = 3.0                  # 손절 거리가 스프레드의 이 배수보다 가까우면 쓰지 않는다


@dataclass(frozen=True)
class Rules:
    # 이 전략들 중 하나라도 진입에 찬성했으면 변곡점 손절로 들어간다. 비면 쓰지 않는다.
    strategies: tuple[str, ...] = ()
    width: int = 5
    reward: float = 2.0

    def as_dict(self) -> dict:
        return {"strategies": list(self.strategies), "width": self.width,
                "reward": self.reward}


def rules(cfg) -> Rules:
    def get(key: str, default):
        return cfg.get(f"fx.swing_exit.{key}", default)

    names = get("strategies", None) or ()
    if isinstance(names, str):     # YAML 에 목록이 아니라 이름 하나만 적었을 때
        names = (names,)
    return Rules(strategies=tuple(str(name) for name in names),
                 width=max(int(get("width", 5)), 1),
                 reward=max(float(get("reward", 2.0)), 0.0))


def marked(pos: dict) -> bool:
    """변곡점 손절로 연 포지션인가."""
    return str(pos.get("comment", "")).strip().endswith(SUFFIX)


def stop(df: pd.DataFrame, side: str, width: int, ref: float,
         spread: float = 0.0) -> float | None:
    """
    ref(지금 가격)에서 진입할 때의 손절 — 불리한 쪽에 있는 가장 최근 확정 변곡점.
    없거나, 스프레드(가격 단위)에 비해 너무 가까우면 None.
    """
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"방향은 LONG/SHORT 여야 합니다: {side}")
    span = 2 * width + 1
    if width < 1 or len(df) < span:
        return None
    sign = 1 if side == "LONG" else -1
    values = df["low" if sign > 0 else "high"].to_numpy("float64")
    window = pd.Series(values).rolling(span, center=True)
    edge = (window.min() if sign > 0 else window.max()).to_numpy()
    seen = 0
    # 마지막 width 봉은 오른쪽이 아직 다 마감하지 않았다
    for i in range(len(values) - width - 1, width - 1, -1):
        if values[i] != edge[i]:
            continue
        if sign * (ref - values[i]) > 0:
            near = abs(ref - values[i]) < MIN_SPREADS * spread
            return None if near else float(values[i])
        seen += 1
        if seen >= LOOKBACK:
            break
    return None
