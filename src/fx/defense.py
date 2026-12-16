"""
역행 대응 — 들고 있는 포지션이 불리하게 갈 때 무엇을 할지.

기본 동작은 "손절 거리(1R)만큼 역행하면 손절"이다. 이 모듈을 켜면 그 자리에서
손절하는 대신 **대응한다.**

    마팅게일   손절 거리 1배마다 직전의 multiplier 배 수량으로 같은 방향에 추가한다.
               최대 max_adds 회. 평균 단가가 가격을 따라 내려와, 조금만 되돌려도
               묶음 전체가 처음 노렸던 수익을 낸다.
    양방 대응  추가할 자리에 왔는데 방금 마감한 봉이 **급변동**이면(최근 평균의
               shock_mult 배 이상 크게, 불리한 쪽으로) 물량을 늘리지 않는다. 묶음과
               같은 수량의 반대 포지션을 열어 손실을 그 자리에 묶는다.
    최종 손절  마지막 추가 뒤 한 단계 더 역행하면 묶음 전체가 손절된다. 이 손절은
               첫 진입 때부터 브로커에 걸려 있다 — 앱이 꺼져 있어도 지켜진다.
               **선택 사항이다** (`final_stop`). 끄면 손절 없이 진입하고, 묶음은
               목표가에 닿거나 신호가 닫을 때까지 열려 있다. 그때 손실에는
               끝이 없다 — 막는 것은 브로커의 증거금 강제 청산뿐이다.

**최악의 손실은 1R 이 아니다.** 첫 진입은 손절 거리 1배에 잔고의 risk_per_trade
(1%)를 거는 크기 그대로다. 2배씩 3회 추가하고 최종 손절에 닿으면
1×4 + 2×3 + 4×2 + 8×1 = **26R (잔고의 약 26%)** 를 잃는다. 양방 대응이 열리면
그 시점의 손실에서 멈춘다.

**봉 마감에만 판단한다** (엔진의 규칙과 같다). 추가 진입은 그 단계 가격이 아니라
단계를 넘긴 봉의 마감 가격에 나간다. 한 봉에 여러 단계를 건너뛰어도 한 번에 한
단계만 추가한다.

**증거금 수익률 기준 규칙** (`leverage` > 0 일 때). 손절 거리(1R) 대신 포지션의
수익률로 잰다 — 평균 단가에서 움직인 비율 × leverage. 100배면 가격 0.40% 가
수익률 40% 다. 계좌의 실제 레버리지와는 상관없는 **환산 기준**이다.

    분할 진입   수익률이 −add_gap 에 닿으면 추가한다. **평균 단가에서 잰다** —
                추가할 때마다 평균이 따라 내려오므로 다음 자리도 따라 내려온다.
    트레일링    수익률이 trail_start 를 넘으면 가장 좋았던 자리에서 trail_gap 만큼
                뒤에 **브로커 손절을 걸고 끌어올린다.** 되돌리면 그 손절이 묶음을
                닫는다. 30초마다 본다. 손절이 브로커에 있으므로 앱이 꺼져도, 다시
                켜도 지켜진다. 이때 목표가는 걸지 않는다 — 청산은 트레일링이 맡는다.

**역할은 주문 태그 끝에 남긴다.** `m0` 첫 진입, `m1`~`m9` 추가, `h` 양방 대응.
기억에만 두면 재시작한 순간 묶음을 잃는다 — 엔진은 매 바퀴 MT5 의 포지션에서
묶음을 다시 읽는다. 표식이 없는 포지션(이 기능 전에 연 것)은 예전처럼 다룬다.
단계 간격은 첫 진입의 손절에서 거꾸로 읽으므로(손절 = 진입가 ∓ (max_adds+1) 간격),
**묶음이 열려 있는 동안 max_adds 를 바꾸면 간격이 틀어진다.**
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import pandas as pd

BASE = "m0"
HEDGE = "h"
_ROLE = re.compile(r"(?:m(\d)|h)$")
# 단계 간격(포인트). 역할 표식 바로 앞에 온다: rqEURUSD2506011200p500m0
_STEP = re.compile(r"p(\d+)(?:m\d|h)$")
SHOCK_LOOKBACK = 14


@dataclass(frozen=True)
class Rules:
    enabled: bool = False
    max_adds: int = 3
    multiplier: float = 2.0
    shock_mult: float = 2.0
    # 최종 손절(강제 손절)을 거는가. 끄면 **손절 없이** 진입한다 — 마지막 추가
    # 뒤에도 묶음은 목표가에 닿거나 신호가 닫을 때까지 열려 있다.
    final_stop: bool = True
    # 계좌 전체의 손실 한도. 평가 자산이 입금액의 이 비율만큼 줄면 **앱이 연 포지션을
    # 전부 닫고 엔진을 멈춘다** (예: 0.20 → 입금 10,000 이면 8,000 아래에서).
    # 최종 손절을 꺼 두었을 때 손실에 끝을 두는 유일한 장치다. 0 이면 쓰지 않는다.
    seed_stop: float = 0.0
    # 추가 진입이 이 횟수에 이른 묶음은 **본전(평균 단가)에서 청산**한다. 그 전까지는
    # 처음 노렸던 수익을 목표로 한다. 깊이 물린 묶음은 수익을 노리지 않고 빠져나온다.
    # 0 이면 쓰지 않는다.
    breakeven_after: int = 0
    # 증거금 수익률로 환산하는 배수(100 → 가격 1% = 수익률 100%). 0 이면 아래 셋을
    # 쓰지 않는다. 계좌의 실제 레버리지가 아니라 환산 기준이다.
    leverage: float = 0.0
    # 분할 간격. 묶음의 수익률이 −add_gap 에 닿으면 추가한다 (0.40 → −40%).
    add_gap: float = 0.0
    # 최소수익. 수익률이 이만큼 나야 트레일링이 걸린다 (0.07 → +7%).
    trail_start: float = 0.0
    # 트레일링. 가장 좋았던 수익률에서 이만큼 되돌리면 청산한다 (0.03 → 3%).
    trail_gap: float = 0.0

    @property
    def margin_adds(self) -> bool:
        """추가 진입 자리를 손절 거리가 아니라 수익률로 정하는가."""
        return self.leverage > 0 and self.add_gap > 0

    @property
    def trailing(self) -> bool:
        return self.leverage > 0 and self.trail_start > 0 and self.trail_gap > 0

    def as_dict(self) -> dict:
        return {**asdict(self), "margin_adds": self.margin_adds, "trailing": self.trailing}


def rules(cfg) -> Rules:
    def get(key: str, default):
        return cfg.get(f"fx.defense.{key}", default)

    return Rules(enabled=bool(get("enabled", False)),
                 # 단계는 태그에 한 자리 숫자로 남는다
                 max_adds=min(max(int(get("max_adds", 3)), 0), 9),
                 multiplier=max(float(get("multiplier", 2.0)), 1.0),
                 shock_mult=float(get("shock_mult", 2.0)),
                 final_stop=bool(get("final_stop", True)),
                 seed_stop=min(max(float(get("seed_stop", 0.0)), 0.0), 1.0),
                 breakeven_after=max(int(get("breakeven_after", 0)), 0),
                 leverage=max(float(get("leverage", 0.0)), 0.0),
                 add_gap=max(float(get("add_gap", 0.0)), 0.0),
                 trail_start=max(float(get("trail_start", 0.0)), 0.0),
                 trail_gap=max(float(get("trail_gap", 0.0)), 0.0))


def base_suffix(step: float, point: float) -> str:
    """
    첫 진입의 태그 끝에 붙일 표식 — **단계 간격**과 역할.

    간격을 손절 가격에서 거꾸로 읽으면 손절을 걸지 않는 순간 읽을 곳이 없다.
    그래서 진입할 때 간격을 포인트 단위로 태그에 적는다. 포지션의 comment 는
    MT5 가 들고 있으므로 재시작해도, 손절이 없어도 그대로 읽힌다.
    """
    points = int(round(step / point)) if point > 0 else 0
    return f"p{points}{BASE}" if points > 0 else BASE


def role(pos: dict) -> tuple[str, int] | None:
    """이 포지션의 역할 ("base"|"add"|"hedge", 단계). 표식이 없으면 None."""
    found = _ROLE.search(str(pos.get("comment", "")).strip())
    if not found:
        return None
    if found.group(1) is None:
        return "hedge", 0
    level = int(found.group(1))
    return ("base", 0) if level == 0 else ("add", level)


def round_step(volume: float, step: float) -> float:
    """랏 단위로 내림한다 (broker 와 같은 규칙 — 올리면 의도보다 커진다)."""
    if step <= 0:
        return volume
    return round(math.floor(volume / step + 1e-9) * step, 8)


def shock(df: pd.DataFrame, mult: float) -> int:
    """
    마지막 마감봉이 급변동이면 그 방향(+1 상승, -1 하락), 아니면 0.

    급변동 = 봉의 고저 폭이 그 앞 14봉 평균 폭의 mult 배 이상. 천천히 밀린 것과
    한 봉에 크게 밀린 것을 가른다 — 앞의 것은 되돌림을 기다릴 만하지만 뒤의 것에
    물량을 두 배로 싣는 것은 떨어지는 칼을 잡는 일이다.
    """
    if mult <= 0 or len(df) < SHOCK_LOOKBACK + 1:
        return 0
    spans = (df["high"] - df["low"]).to_numpy("float64")
    usual = spans[-SHOCK_LOOKBACK - 1:-1].mean()
    if not usual > 0 or spans[-1] < mult * usual:
        return 0
    move = float(df["close"].iloc[-1] - df["open"].iloc[-1])
    return (move > 0) - (move < 0)


@dataclass(frozen=True)
class Basket:
    """한 종목에 쌓인 묶음 — 첫 진입, 추가 진입들, (있으면) 양방 대응."""
    base: dict
    adds: tuple[dict, ...]
    hedge: dict | None
    rules: Rules
    point: float = 0.0             # 이 종목의 1포인트 (태그의 간격을 가격으로 바꾼다)

    @property
    def side(self) -> str:
        return self.base["side"]

    @property
    def sign(self) -> int:
        return 1 if self.side == "LONG" else -1

    @property
    def final_stop(self) -> float | None:
        """묶음의 최종 손절. 손절 없이 연 묶음이면 None."""
        stop = self.base.get("stop_loss")
        return float(stop) if stop else None

    @property
    def step(self) -> float:
        """
        단계 간격 = 손절 거리 1배 (1R 의 가격). 모르면 0.

        태그에 적힌 값을 먼저 쓴다. 태그에 없으면(간격을 적기 전에 연 묶음) 최종
        손절에서 거꾸로 읽는다 — 손절 = 진입가 ∓ (max_adds+1) 간격.
        """
        found = _STEP.search(str(self.base.get("comment", "")).strip())
        if found and self.point > 0:
            return int(found.group(1)) * self.point
        if self.final_stop is None:
            return 0.0
        return abs(float(self.base["entry_price"]) - self.final_stop) / (self.rules.max_adds + 1)

    @property
    def level(self) -> int:
        """
        지금까지 간 단계 — 열려 있는 추가분 중 **가장 높은 차수.** 개수로 세면
        중간 것이 사라졌을 때(1차는 닫히고 2차만 남음) 다음 주문이 이미 있는
        태그(m2)로 나가 매번 거부되고, 대응이 조용히 멈춘다.
        """
        return max((role(p)[1] for p in self.adds), default=0)

    @property
    def legs(self) -> tuple[dict, ...]:
        return (self.base, *self.adds)

    @property
    def volume(self) -> float:
        return sum(float(p["volume"]) for p in self.legs)

    @property
    def average(self) -> float:
        """묶음의 평균 단가 (수량 가중)."""
        return sum(float(p["volume"]) * float(p["entry_price"]) for p in self.legs) / self.volume

    def margin_return(self, price: float) -> float:
        """이 가격에서 묶음의 증거금 수익률 (0.07 = +7%)."""
        average = self.average
        return self.sign * (price - average) / average * self.rules.leverage

    def trail_stop(self, price: float) -> float | None:
        """
        이 가격에서 걸어야 할 트레일링 손절. 아직 최소수익에 못 미쳤으면 None.

        **지금 가격 기준이다** — 더 좋았던 때의 손절은 이미 브로커에 걸려 있다.
        부르는 쪽이 그것보다 유리할 때만 옮기면 "가장 좋았던 자리"가 기억된다.
        """
        rules = self.rules
        if not rules.trailing:
            return None
        gain = self.margin_return(price)
        if gain < rules.trail_start:
            return None
        return self.average * (1 + self.sign * (gain - rules.trail_gap) / rules.leverage)

    def reached(self, price: float) -> bool:
        """가격이 다음 추가 단계에 닿았는가."""
        if self.rules.margin_adds:
            return self.margin_return(price) <= -self.rules.add_gap + 1e-9
        trigger = float(self.base["entry_price"]) - self.sign * (self.level + 1) * self.step
        # 단계 가격은 나눗셈으로 나온다. 정확히 닿은 가격이 소수 오차로 빠지지 않게.
        return self.sign * (trigger - price) >= -1e-9

    def tag(self, suffix: str) -> str:
        return str(self.base["comment"]).strip()[:-len(BASE)] + suffix

    def next_volume(self, volume_step: float) -> float:
        return round_step(float(self.base["volume"]) * self.rules.multiplier ** (self.level + 1),
                          volume_step)

    def target(self, reward_ratio: float, added: tuple[float, float]) -> float:
        """
        (수량, 가격)을 추가한 뒤의 묶음 목표가 — **처음 노렸던 수익 금액**이 나는 가격.

        첫 진입은 손절 거리의 reward_ratio 배를 노렸다. 묶음이 커진 뒤에도 같은
        돈을 벌면 되므로, 평균 단가에서 그 거리를 (첫 수량 / 전체 수량)만큼만 간다.

        추가가 breakeven_after 회에 이르면 수익을 노리지 않는다 — **평균 단가에서
        닫는다.** 진입가에는 이미 스프레드가 들어 있으므로 평균 단가가 곧 본전이다.
        """
        fills = [(float(p["volume"]), float(p["entry_price"])) for p in self.legs] + [added]
        total = sum(v for v, _ in fills)
        average = sum(v * price for v, price in fills) / total
        after = self.rules.breakeven_after
        if after and self.level + 1 >= after:
            return average
        return average + self.sign * reward_ratio * self.step * float(self.base["volume"]) / total


def basket_of(held: list[dict], rule: Rules, point: float = 0.0) -> Basket | None:
    """
    이 종목에 들고 있는 것에서 묶음을 읽는다. 대응할 묶음이 아니면 None —
    기능이 꺼져 있거나, 첫 진입 표식이 없거나(예전 포지션), 단계 간격을 알 수
    없다(태그에도 없고 손절도 없다).
    """
    if not rule.enabled:
        return None
    bases = [p for p in held if role(p) == ("base", 0)]
    if len(bases) != 1:
        return None
    base = bases[0]
    if not base.get("entry_price"):
        return None
    adds = sorted((p for p in held if (role(p) or ("", 0))[0] == "add"
                   and p["side"] == base["side"]), key=lambda p: role(p)[1])
    hedges = [p for p in held if role(p) == ("hedge", 0) and p["side"] != base["side"]]
    basket = Basket(base, tuple(adds), hedges[0] if hedges else None, rule, point)
    return basket if basket.step > 0 else None
