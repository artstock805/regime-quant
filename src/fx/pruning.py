"""
성적 부진 전략 자동 제외 — 실거래에서 잃는 전략을 투표에서 뺀다.

전략은 백테스트로 거르지 않고 데모에 바로 올려 본다. 그 대신 **실제 성적이 나쁘면
내린다.** 기준은 둘 다 채워야 한다.

    건수   그 전략이 찬성한 진입이 min_trades 건 이상 청산됐다
    손익   그 거래들의 실현손익 합이 마이너스다 (수수료·스왑 포함)

**건수는 진입으로 센다.** 분할 진입으로 다리가 여럿인 묶음도 한 번의 판단이다 —
다리마다 세면 물린 묶음 하나가 서너 건으로 불어난다. 손익은 다리를 모두 더한다.

**찬성한 전략 모두에 붙인다.** 진입은 투표가 정하므로 한 거래가 여러 전략의 성적에
들어간다. 그래서 전략별 합은 계좌 손익과 맞지 않는다 — 거래 종합 화면의 전략별
성적(가장 세게 민 전략 하나에만 붙인다)과도 다른 숫자다.

**다 닫힌 진입만 센다.** 묶음의 다리 하나만 먼저 닫힌 것을 세면, 아직 열려 있는
나머지가 회복하기 전의 숫자로 전략을 내리게 된다.

뺀 전략은 **파일에 남긴다.** 성적에서 매번 다시 계산하면, 기록이 조회 기간 밖으로
밀려난 순간 전략이 조용히 돌아온다. **다시 쓰려면 파일의 그 항목에 `"keep": true`
를 넣는다** — 항목을 지우면 같은 과거 성적으로 다음 바퀴에 다시 빠진다.
이미 열려 있는 포지션은 건드리지 않는다 — 새 투표에서만 빠진다.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_FILE = "runs/fx_pruned.json"
# 역행 대응의 역할 표식 (src/fx/defense.py). 떼면 묶음의 다리들이 같은 이름이 된다.
_ROLE = re.compile(r"(?:m\d|h)$")
# 두 군의 루프와 화면 요청이 같은 파일을 읽고 쓴다
_lock = threading.Lock()


@dataclass(frozen=True)
class Rules:
    enabled: bool = False
    min_trades: int = 10


def rules(cfg) -> Rules:
    return Rules(enabled=bool(cfg.get("fx.prune.enabled", False)),
                 min_trades=max(int(cfg.get("fx.prune.min_trades", 10)), 1))


def path(cfg) -> Path:
    return Path(str(cfg.get("fx.prune.file", DEFAULT_FILE)))


def entry_key(trade: dict) -> str:
    """이 거래가 속한 진입. 같은 묶음의 다리는 같은 값이다."""
    comment = str(trade.get("comment") or "").strip()
    return _ROLE.sub("", comment) if comment else f"#{trade.get('position_id')}"


def records(trades: Iterable[dict], still_open: Iterable[str] = ()) -> dict[str, dict]:
    """
    전략별 실거래 성적 {이름: {strategy, korean, trades(진입 수), net}}.
    still_open 은 아직 다리가 열려 있는 진입(entry_key)들 — 세지 않는다.
    """
    unfinished = set(still_open)
    entries: dict[str, set[str]] = {}
    out: dict[str, dict] = {}
    for trade in trades:
        if entry_key(trade) in unfinished:
            continue
        for vote in trade.get("strategies") or []:
            name = str(vote["strategy"])
            row = out.setdefault(name, {"strategy": name,
                                        "korean": str(vote.get("korean") or name),
                                        "trades": 0, "net": 0.0})
            row["net"] += float(trade.get("profit") or 0.0)
            entries.setdefault(name, set()).add(entry_key(trade))
    for name, row in out.items():
        row["trades"] = len(entries[name])
        row["net"] = round(row["net"], 2)
    return out


def banned(listed: dict[str, dict]) -> set[str]:
    """투표에서 빠지는 이름들. 사람이 다시 켠 것(keep)은 빠지지 않는다."""
    return {name for name, row in listed.items() if not row.get("keep")}


def losers(record: dict[str, dict], rule: Rules, skip: Iterable[str] = ()) -> list[dict]:
    """기준에 걸린 전략. 이미 파일에 있는 것(skip)은 다시 알리지 않는다."""
    gone = set(skip)
    return sorted((row for name, row in record.items()
                   if name not in gone and row["trades"] >= rule.min_trades and row["net"] < 0),
                  key=lambda row: row["strategy"])


def _read(file: Path) -> dict[str, dict]:
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(name): row for name, row in data.items() if isinstance(row, dict)}


def load(file: Path) -> dict[str, dict]:
    """뺀 전략들 {이름: 뺄 때의 성적}. 파일이 없거나 깨졌으면 빈 것."""
    with _lock:
        return _read(file)


def add(file: Path, rows: list[dict], at: str) -> dict[str, dict]:
    """
    뺀 전략을 파일에 더한다. 이미 있는 항목은 그대로 둔다 (사람이 넣은 keep 을
    덮어쓰지 않는다). 돌려주는 것은 더한 뒤의 전체.

    **임시 파일에 쓰고 바꿔치기한다.** 쓰는 도중에 읽히면 빈 파일로 보여 뺀 전략이
    그 바퀴에 전부 되살아난다.
    """
    file = Path(file)
    with _lock:
        merged = {**{row["strategy"]: {**row, "at": at} for row in rows}, **_read(file)}
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(file.name + ".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, file)
    return merged
