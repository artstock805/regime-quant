"""
유튜브 전략.

여기서 지키려는 것은 세 가지다.

    · **자막에서 온 문자열이 코드로 실행되지 않는다.** 수식은 화이트리스트
      문법만 통과하고, 저장되는 것은 JSON 뿐이다.
    · **연구용 전략 풀은 그대로다.** build_all() 에 섞이면 검증 숫자가 조용히
      바뀐다. 유튜브 전략은 FX 엔진의 투표에만 들어간다.
    · **사람이 켜야 들어간다.** 새로 저장하거나 덮어쓴 전략은 꺼져 있다.

LLM 과 유튜브는 전부 가짜로 갈아 끼운다. 테스트가 네트워크를 타면 안 된다.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_candles
from src.config import Config
from src.fx import engine as eng
from src.strategies import all_strategies, build_all
from src.youtube import (PREFIX, YoutubeStrategy, enabled_strategies, indicators, pipeline,
                         spec, store)
from src.youtube.expr import ExpressionError, evaluate, names_in

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def raw_spec(**over) -> dict:
    base = {
        "strategy_name": "sma_trend",
        "target_market": "FOREX",
        "timeframe": "1h",
        "indicators_needed": [{"name": "SMA", "params": {"period": 3}}],
        "entry_conditions": {"long": "close > sma_3 and close > prev_close",
                             "short": "close < sma_3 and close < prev_close"},
        "exit_conditions": {"take_profit_pct": 0.02, "stop_loss_pct": 0.01,
                            "indicator_exit": "RSI 70 이상"},
        "quant_assumptions": ["테스트용 가정"],
    }
    return {**base, **over}


def bars(closes) -> pd.DataFrame:
    closes = np.asarray(closes, dtype="float64")
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="1h", tz="UTC")
    return pd.DataFrame({"open": closes, "high": closes + 1, "low": closes - 1,
                         "close": closes, "volume": np.full(len(closes), 100.0)},
                        index=idx)


@pytest.fixture
def cfg(tmp_path) -> Config:
    return Config({"youtube": {"dir": str(tmp_path / "yt")}})


# ─── 수식: 문법 밖은 실행되지 않는다 ─────────────────────────────

@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo x') > 0",
    "close.__class__ == 1",
    "open('x') > 1",
    "[c for c in close] > 1",
    "(close if 1 else 2) > 1",
    "'a' < 'b'",
    "close ** 99 > 1",
    "close[0] > 1",
])
def test_anything_outside_the_whitelist_is_rejected(expr):
    with pytest.raises(ExpressionError):
        names_in(expr)


@pytest.mark.parametrize("expr", [
    "close", "close + 1", "1", "True", "close and volume",   # 값 식 — 항상 참이 된다
    "1 > 0",                                                 # 변수가 없다 — 항상 참
    "abs() > 1", "max(close) > 1",                           # 함수 오용
])
def test_expressions_that_would_always_fire_are_rejected(expr):
    with pytest.raises(ExpressionError):
        names_in(expr)


def test_overlong_expressions_are_rejected():
    with pytest.raises(ExpressionError):
        names_in("+".join(["close"] * 5000) + " > 1")


def test_conditions_are_evaluated_per_bar():
    df = bars([1, 2, 3, 2, 5])
    cols = {"close": df["close"], "prev_close": df["close"].shift(1)}
    up = evaluate("close > prev_close", cols, df.index)
    assert up.tolist() == [False, True, True, False, True]
    both = evaluate("close > prev_close and not close > 4", cols, df.index)
    assert both.tolist() == [False, True, True, False, False]
    assert evaluate("max(close, prev_close) >= 3", cols, df.index).tolist() == \
        [False, False, True, True, True]


def test_warmup_bars_are_false_even_under_not():
    """`not (NaN > x)` 는 그대로 두면 참이다. 워밍업 구간이 통째로 진입 신호가 된다."""
    df = bars([1, 2, 3])
    cols = {"close": df["close"], "prev_close": df["close"].shift(1)}
    assert evaluate("not close > prev_close", cols, df.index).tolist() == \
        [False, False, False]


def test_division_by_zero_in_series_is_false_not_an_error():
    df = bars([1, 2, 3])
    cols = {"close": df["close"], "volume": df["volume"] * 0}
    assert not evaluate("close / volume < 1", cols, df.index).any()


def test_unknown_variables_are_an_error():
    df = bars([1, 2, 3])
    with pytest.raises(ExpressionError, match="mystery"):
        evaluate("close > mystery", {"close": df["close"]}, df.index)


# ─── 명세 검증 ───────────────────────────────────────────────────

def test_a_good_spec_passes_and_unknown_fields_are_dropped():
    out = spec.parse(json.dumps({**raw_spec(), "extra": "ignored"}))
    assert out["strategy_name"] == "sma_trend" and "extra" not in out


@pytest.mark.parametrize("name", ["../evil", "Has_Upper", "__init__", "for", "ab",
                                  "a/b", "a.b", "con\n", None, 3])
def test_the_name_cannot_carry_a_path(name):
    with pytest.raises(spec.SpecError):
        spec.normalize(raw_spec(strategy_name=name))


@pytest.mark.parametrize("expr, culprit", [
    ("close > ema_20", "ema_20"),
    ("abs > 1", "abs"),              # 함수 이름을 변수처럼 쓴 것도 모르는 변수다
])
def test_undeclared_variables_are_caught_before_saving(expr, culprit):
    bad = raw_spec(entry_conditions={"long": expr, "short": ""})
    with pytest.raises(spec.SpecError, match=culprit):
        spec.parse(json.dumps(bad))


def test_at_least_one_side_is_required():
    with pytest.raises(spec.SpecError, match="비어"):
        spec.parse(json.dumps(raw_spec(entry_conditions={"long": "", "short": " "})))


@pytest.mark.parametrize("indicator", [
    {"name": "ICHIMOKU"},
    {"name": "SMA", "params": {"period": 0}},
    {"name": "SMA", "params": {"period": 5000}},
    {"name": "SMA", "params": {"period": "20"}},
    {"name": "BBANDS", "params": {"std": float("inf")}},
    {"name": "BBANDS", "params": {"source": "volume"}},
])
def test_bad_indicators_are_rejected(indicator):
    with pytest.raises(spec.SpecError):
        spec.validate(spec.normalize(raw_spec(indicators_needed=[indicator])))


def test_non_finite_ratios_are_rejected():
    with pytest.raises(spec.SpecError):
        spec.normalize(raw_spec(exit_conditions={"take_profit_pct": float("nan")}))


def test_an_unsupported_timeframe_is_rejected():
    with pytest.raises(spec.SpecError):
        spec.normalize(raw_spec(timeframe="3h"))


# ─── 전략: 조건을 상태로 ─────────────────────────────────────────

def strategy(hold_bars: int = 2, **over) -> YoutubeStrategy:
    return YoutubeStrategy(spec.normalize(raw_spec(**over)), hold_bars=hold_bars)


def test_the_signal_follows_the_condition_then_holds():
    df = bars([10, 10, 10, 11, 12, 12, 12, 12, 12])
    out = strategy(hold_bars=2).generate(df, df)
    # 3·4번 봉에서 롱 조건이 참 → 마지막 참(4)에서 한 봉 더 유지하고 내려놓는다
    assert out["direction"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert out["strength"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]


def test_an_opposite_condition_flips_the_state():
    df = bars([10, 10, 10, 11, 12, 11, 10, 10, 10])
    out = strategy(hold_bars=3).generate(df, df)
    assert out["direction"].tolist() == [0, 0, 0, 1, 1, -1, -1, -1, -1]


def test_both_sides_true_on_one_bar_is_no_decision():
    df = bars([10, 11, 12, 13])
    same = {"long": "close > prev_close", "short": "close > prev_close"}
    out = strategy(entry_conditions=same).generate(df, df)
    assert (out["direction"] == 0).all()


def test_a_one_sided_strategy_never_goes_the_other_way():
    df = make_candles(500, "1h", derivatives=False)
    out = strategy(entry_conditions={"long": "close > sma_3", "short": ""}) \
        .generate(df, df)
    assert (out["direction"] >= 0).all() and (out["direction"] > 0).any()


def test_signals_never_look_ahead():
    """
    이 프로젝트에서 가장 중요한 성질. 봉 t 의 신호는 t 이후 봉이 무엇이든 같아야
    한다 — 뒤를 잘라 다시 계산했을 때 앞부분이 달라지면 미래를 본 것이다.
    """
    df = make_candles(600, "1h", derivatives=False)
    s = strategy(hold_bars=6, indicators_needed=[
        {"name": "EMA", "params": {"period": 20}}, {"name": "RSI"},
        {"name": "MACD"}, {"name": "STOCH"}, {"name": "BBANDS"},
        {"name": "ATR"}, {"name": "HIGHEST"}, {"name": "LOWEST"},
        {"name": "VOLUME_SMA"}],
        entry_conditions={
            "long": "close > prev_highest_20 - 2 * atr_14 and rsi_14 > 50 "
                    "and macd > macd_signal and volume > volume_sma_20",
            "short": "close < bb_lower_20 or (stoch_k_14 < stoch_d_14 and close < ema_20)"})
    full = s.generate(df, df)
    for cut in (200, 350, 599):
        part = s.generate(df.iloc[:cut], df.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut])


def test_it_declares_every_regime_and_needs_no_feature_columns():
    s = strategy()
    assert s.name == PREFIX + "sma_trend"
    assert len(s.regimes) == 4 and s.needs == ()


# ─── 저장소 ──────────────────────────────────────────────────────

def test_a_saved_strategy_starts_switched_off(cfg):
    record = store.save(raw_spec(), URL, cfg=cfg)
    assert record["enabled"] is False
    assert enabled_strategies(cfg) == []


def test_only_enabled_strategies_reach_the_engine_list(cfg):
    store.save(raw_spec(), URL, cfg=cfg)
    store.save(raw_spec(strategy_name="other_one"), URL, cfg=cfg)
    store.set_enabled("sma_trend", True, cfg)
    assert [s.name for s in enabled_strategies(cfg)] == ["yt_sma_trend"]
    store.set_enabled("sma_trend", False, cfg)
    assert enabled_strategies(cfg) == []


def test_overwriting_needs_consent_and_switches_it_off_again(cfg):
    store.save(raw_spec(), URL, cfg=cfg)
    store.set_enabled("sma_trend", True, cfg)
    with pytest.raises(store.StoreError, match="이미"):
        store.save(raw_spec(), URL, cfg=cfg)
    # 다시 분석하면 내용이 달라질 수 있다 — 켜진 채 바뀌면 안 된다
    assert store.save(raw_spec(), URL, overwrite=True, cfg=cfg)["enabled"] is False


def test_a_strategy_from_another_video_is_not_overwritten_by_a_name_clash(cfg):
    store.save(raw_spec(), URL, cfg=cfg)
    other = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
    with pytest.raises(store.StoreError, match="다른 영상"):
        store.save(raw_spec(), other, overwrite=True, cfg=cfg)
    store.save(raw_spec(), other, overwrite=True, allow_other_source=True, cfg=cfg)
    assert store.get("sma_trend", cfg)["source_url"] == other


def test_a_broken_file_is_skipped_not_fatal(cfg):
    store.save(raw_spec(), URL, cfg=cfg)
    folder = store.directory(cfg)
    (folder / "garbage.json").write_text("{not json", encoding="utf-8")
    hand_edited = json.loads((folder / "sma_trend.json").read_text(encoding="utf-8"))
    hand_edited["spec"]["entry_conditions"]["long"] = "__import__('os').system('x') > 0"
    hand_edited["spec"]["strategy_name"] = "tampered"
    hand_edited["enabled"] = True
    (folder / "tampered.json").write_text(json.dumps(hand_edited), encoding="utf-8")

    # ValueError 가 아닌 것으로 터지는 파일들 — 엔진이 매 바퀴 읽는 목록이라
    # 하나라도 새면 매매 루프 전체가 멈춘다
    (folder / "not_an_object.json").write_text("[]", encoding="utf-8")
    huge = json.loads((folder / "sma_trend.json").read_text(encoding="utf-8"))
    huge["spec"]["strategy_name"] = "huge_number"
    huge["spec"]["entry_conditions"]["long"] = "close > " + "9" * 400
    (folder / "huge_number.json").write_text(json.dumps(huge), encoding="utf-8")

    assert [r["spec"]["strategy_name"] for r in store.load_all(cfg)] == ["sma_trend"]
    assert not list(folder.glob("*.tmp"))
    with pytest.raises(store.StoreError):
        store.get("huge_number", cfg)


def test_a_huge_number_is_rejected_as_an_expression_error():
    df = bars([1, 2, 3])
    with pytest.raises(ExpressionError):
        evaluate("close > " + "9" * 400, {"close": df["close"]}, df.index)


def test_a_strategy_that_fails_at_runtime_abstains(caplog):
    """터진 전략 하나가 다른 전략의 판단과 포지션 관리를 막으면 안 된다."""
    s = strategy()
    df = bars([10, 11, 12, 13]).drop(columns=["volume"])      # 봉에 열이 빠졌다
    out = s.generate(df, df)
    assert (out["direction"] == 0).all() and (out["strength"] == 0).all()
    assert "기권" in caplog.text


@pytest.mark.parametrize("name", ["../x", "a/b", "..", ""])
def test_store_paths_cannot_escape_the_folder(cfg, name):
    for call in (lambda: store.get(name, cfg), lambda: store.delete(name, cfg),
                 lambda: store.set_enabled(name, True, cfg)):
        with pytest.raises(store.StoreError):
            call()


def test_delete_removes_the_file(cfg):
    store.save(raw_spec(), URL, cfg=cfg)
    store.delete("sma_trend", cfg)
    assert store.load_all(cfg) == []


# ─── 연구용 풀과 엔진 ────────────────────────────────────────────

def test_the_research_pool_is_untouched(cfg):
    """검증 숫자(129종목 7,496거래)가 나온 풀이다. 유튜브 전략이 섞이면 안 된다."""
    before = sorted(all_strategies())
    store.save(raw_spec(), URL, cfg=cfg)
    store.set_enabled("sma_trend", True, cfg)
    enabled_strategies(cfg)
    assert sorted(all_strategies()) == before
    assert not any(s.name.startswith(PREFIX) for s in build_all())


def trader_with(cfg_raw: dict, tmp_path) -> eng.FxTrader:
    from src.execution.journal import Journal
    return eng.FxTrader(cfg=Config(cfg_raw), journal=Journal(tmp_path / "j.jsonl"))


def test_the_engine_votes_with_enabled_youtube_strategies(tmp_path):
    raw = {"youtube": {"dir": str(tmp_path / "yt")}}
    cfg = Config(raw)
    store.save(raw_spec(), URL, cfg=cfg)
    t = trader_with(raw, tmp_path)
    assert "yt_sma_trend" not in {s.name for s in t.strategies()}

    store.set_enabled("sma_trend", True, cfg)
    names = {s.name for s in t.strategies()}      # 재시작 없이 다음 호출에 반영
    assert "yt_sma_trend" in names
    assert names - {"yt_sma_trend"}, "기존 전략이 밀려나면 안 된다"


def test_the_denylist_beats_the_toggle(tmp_path):
    raw = {"youtube": {"dir": str(tmp_path / "yt")},
           "fx": {"exclude_strategies": ["yt_sma_trend"]}}
    cfg = Config(raw)
    store.save(raw_spec(), URL, cfg=cfg)
    store.set_enabled("sma_trend", True, cfg)
    assert "yt_sma_trend" not in {s.name for s in trader_with(raw, tmp_path).strategies()}


def test_the_allowlist_does_not_silently_drop_an_enabled_strategy(tmp_path):
    raw = {"youtube": {"dir": str(tmp_path / "yt")},
           "fx": {"strategies": ["donchian_breakout"]}}
    cfg = Config(raw)
    store.save(raw_spec(), URL, cfg=cfg)
    store.set_enabled("sma_trend", True, cfg)
    assert {s.name for s in trader_with(raw, tmp_path).strategies()} == \
        {"donchian_breakout", "yt_sma_trend"}


def test_a_youtube_strategy_runs_through_the_real_signal_path(tmp_path):
    """가짜 신호가 아니라 진짜 signal_for 로 한 번 돌린다 — 배선이 맞는지."""
    from src.indicators import compute_all
    from src.live.signals import signal_for
    from src.config import load_config

    df = make_candles(1200, "1h", start="2025-01-01", seed=3, derivatives=False)
    strats = [s for s in build_all() if s.name == "donchian_breakout"] + [strategy()]
    sig = signal_for(load_config(use_local=False), "EURUSD", interval="1h",
                     use_derivatives=False, strategies=strats,
                     bars=df, feats=compute_all(df))
    vote = next(v for v in sig.votes if v.strategy == "yt_sma_trend")
    assert vote.korean.startswith("유튜브")
    assert vote.direction in (-1, 0, 1) and 0.0 <= vote.weight <= 1.0


# ─── 파이프라인 ──────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    URL, "https://youtu.be/dQw4w9WgXcQ?t=10",
    "https://m.youtube.com/watch?list=PL1&v=dQw4w9WgXcQ",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
])
def test_youtube_urls_are_recognised(url):
    assert pipeline.video_id(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [
    "https://example.com/watch?v=dQw4w9WgXcQ",       # 남의 서버
    "http://127.0.0.1:8787/watch?v=dQw4w9WgXcQ",     # 내부 주소
    "https://youtube.com.evil.io/watch?v=dQw4w9WgXcQ",
    "file:///etc/passwd", "not a url", "https://youtu.be/short", "",
])
def test_only_youtube_is_ever_contacted(url):
    with pytest.raises(pipeline.PipelineError):
        pipeline.video_id(url)


@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(pipeline, "fetch_captions", lambda vid, log: "자막 내용")
    answers: list[str] = []
    prompts: list[str] = []

    def llm(system, user, cfg):
        prompts.append(user)
        return answers.pop(0) if len(answers) > 1 else answers[0]

    monkeypatch.setattr(pipeline, "llm_json", llm)
    return answers, prompts


def test_the_pipeline_saves_a_disabled_strategy(cfg, fake_llm):
    fake_llm[0].append(json.dumps(raw_spec()))
    record = pipeline.run(URL, cfg=cfg)
    assert record["enabled"] is False and record["source_url"] == URL
    assert store.get("sma_trend", cfg)["spec"]["entry_conditions"]["long"]


def test_a_rejected_answer_is_fed_back_once(cfg, fake_llm):
    answers, prompts = fake_llm
    answers += [json.dumps(raw_spec(entry_conditions={"long": "close > ema_20",
                                                      "short": ""})),
                json.dumps(raw_spec())]
    pipeline.run(URL, cfg=cfg)
    assert len(prompts) == 2 and "ema_20" in prompts[1]


def test_nothing_is_saved_when_the_llm_never_gets_it_right(cfg, fake_llm):
    fake_llm[0].append("{not json")
    with pytest.raises(pipeline.PipelineError):
        pipeline.run(URL, cfg=cfg)
    assert store.load_all(cfg) == []


def test_a_malicious_answer_cannot_become_a_strategy(cfg, fake_llm):
    evil = raw_spec(strategy_name="../../evil",
                    entry_conditions={"long": "__import__('os').system('x') > 0",
                                      "short": ""})
    fake_llm[0].append(json.dumps(evil))
    with pytest.raises(pipeline.PipelineError):
        pipeline.run(URL, cfg=cfg)
    assert not store.directory(cfg).exists() or not list(store.directory(cfg).iterdir())


def test_a_given_name_replaces_the_llm_name(cfg, fake_llm):
    fake_llm[0].append(json.dumps(raw_spec(strategy_name="llm_chosen")))
    record = pipeline.run(URL, name="my_pick", cfg=cfg)
    assert record["spec"]["strategy_name"] == "my_pick"
    assert [r["spec"]["strategy_name"] for r in store.load_all(cfg)] == ["my_pick"]
    with pytest.raises(pipeline.PipelineError):
        pipeline.run(URL, name="../evil", cfg=cfg)


def test_it_stops_before_the_network_without_a_key(cfg, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "fetch_captions",
                        lambda *a: pytest.fail("키가 없는데 네트워크를 탔다"))
    with pytest.raises(pipeline.PipelineError, match="API_KEY"):
        pipeline.run(URL, cfg=cfg)


def test_no_captions_falls_back_to_audio_and_cleans_up(cfg, monkeypatch):
    seen = {}

    def fake_download(vid, folder):
        audio = folder / "audio.m4a"
        audio.write_bytes(b"fake")
        seen["audio"] = audio
        return audio

    monkeypatch.setattr(pipeline, "fetch_captions", lambda vid, log: None)
    monkeypatch.setattr(pipeline, "download_audio", fake_download)
    monkeypatch.setattr(pipeline, "transcribe",
                        lambda path, cfg: "전사문" if path.exists() else "")
    assert pipeline.transcript("dQw4w9WgXcQ", cfg, lambda m: None) == "전사문"
    assert not seen["audio"].exists() and not seen["audio"].parent.exists()


# ─── API ─────────────────────────────────────────────────────────

@pytest.fixture
def client(cfg, monkeypatch, fake_llm):
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.server import youtube_api

    monkeypatch.setattr(youtube_api, "load_config", lambda: cfg)
    # 대입하면 자동 검증이 걸린다 — 테스트에서 진짜 자식 프로세스를 띄우지 않는다
    monkeypatch.setattr(youtube_api.validation, "enqueue", lambda name, cfg_: None)
    app = FastAPI()
    app.include_router(youtube_api.router)
    fake_llm[0].append(json.dumps(raw_spec()))
    return TestClient(app)


def test_the_card_flow_extract_enable_disable_delete(client):
    assert client.get("/api/youtube/strategies").json()["strategies"] == []

    made = client.post("/api/youtube/extract", json={"url": URL}).json()
    assert made["strategy_name"] == "sma_trend" and made["enabled"] is False
    assert made["engine_name"] == "yt_sma_trend"

    on = client.post("/api/youtube/strategies/sma_trend/enable", json={"on": True}).json()
    assert on["enabled"] is True
    listed = client.get("/api/youtube/strategies").json()
    assert listed["llm_ready"] is True
    assert [s["enabled"] for s in listed["strategies"]] == [True]

    off = client.post("/api/youtube/strategies/sma_trend/enable", json={"on": False}).json()
    assert off["enabled"] is False

    assert client.delete("/api/youtube/strategies/sma_trend").json() == \
        {"deleted": "sma_trend"}
    assert client.get("/api/youtube/strategies").json()["strategies"] == []


def test_the_api_reports_failures_as_messages(client):
    assert client.post("/api/youtube/extract",
                       json={"url": "https://example.com/x"}).status_code == 400
    client.post("/api/youtube/extract", json={"url": URL})
    again = client.post("/api/youtube/extract", json={"url": URL})
    assert again.status_code == 400 and "이미" in again.json()["detail"]
    assert client.post("/api/youtube/strategies/nope/enable",
                       json={"on": True}).status_code == 404
    assert client.delete("/api/youtube/strategies/nope").status_code == 404
    assert client.post("/api/youtube/strategies/..%2Fx/enable",
                       json={"on": True}).status_code in (404, 405)


def test_another_web_page_cannot_switch_a_strategy_on(client, cfg):
    """
    브라우저에 열린 남의 페이지가 보낼 수 있는 것은 본문 없는 POST·폼·text/plain 이다
    (사전 요청 없이 나가는 "단순 요청"). 그걸로 전략이 켜지면 사람이 본 적 없는
    규칙이 투표에 들어간다. JSON 본문이 아니면 거부해야 한다.
    """
    store.save(raw_spec(), URL, cfg=cfg)
    path = "/api/youtube/strategies/sma_trend/enable"
    for attempt in (client.post(path), client.post(path + "?on=true"),
                    client.post(path, data={"on": "true"}),
                    client.post(path, content='{"on": true}',
                                headers={"Content-Type": "text/plain"})):
        assert attempt.status_code == 422
    assert store.get("sma_trend", cfg)["enabled"] is False


def test_the_screen_is_told_how_each_timeframe_is_handled(client, cfg):
    for name, tf in [("four_hour", "4h"), ("one_hour", "1h"),
                     ("five_min", "5m"), ("unspoken", None)]:
        store.save(raw_spec(strategy_name=name, timeframe=tf), URL, cfg=cfg)
    store.save(raw_spec(strategy_name="one_min", timeframe="1m"), URL, cfg=cfg)
    rows = client.get("/api/youtube/strategies").json()["strategies"]
    modes = {s["strategy_name"]: s["timeframe_mode"] for s in rows}
    assert modes == {"four_hour": "resampled", "one_hour": "same",
                     "five_min": "unsupported", "one_min": "unsupported",
                     "unspoken": "same"}
    # 기본 군의 봉으로 계산할 수 없는 것 중 5분 이상은 단기 군으로 간다. 1분봉은 갈 곳이 없다.
    groups = {s["strategy_name"]: s["group"] for s in rows}
    assert groups == {"four_hour": "main", "one_hour": "main", "unspoken": "main",
                      "five_min": "short", "one_min": None}


# ─── 영상이 말한 시간봉으로 계산한다 ─────────────────────────────

RISING = {"long": "close > prev_close", "short": ""}


def on_4h(hold_bars: int = 1) -> YoutubeStrategy:
    return strategy(hold_bars=hold_bars, timeframe="4h", indicators_needed=[],
                    entry_conditions=RISING)


def test_a_four_hour_strategy_is_judged_on_four_hour_bars():
    # 1시간봉 12개 = 4시간봉 3개 (종가 10 → 20 → 30)
    df = bars([10, 10, 10, 10,   11, 12, 13, 20,   21, 22, 23, 30])
    out = on_4h().generate(df, df)
    # 두 번째 4시간봉은 07시 봉이 닫혀야 완성된다 → 거기서부터 롱.
    # 1시간봉으로 봤다면 04시부터 매 봉 롱이었을 것이다.
    assert out["direction"].tolist() == [0] * 7 + [1] * 5
    one_hour = strategy(hold_bars=1, timeframe="1h", indicators_needed=[],
                        entry_conditions=RISING).generate(df, df)
    assert one_hour["direction"].tolist() == [0, 0, 0, 0] + [1] * 8


def test_an_unfinished_higher_bar_is_not_used():
    """
    두 번째 4시간봉이 아직 세 시간치뿐이다. 그 봉의 '종가'는 아직 없다 —
    지금까지의 값으로 판단하면 봉이 닫힐 때 답이 바뀐다.
    """
    df = bars([10, 10, 10, 10,   11, 12, 13])
    assert (on_4h().generate(df, df)["direction"] == 0).all()


def test_the_hold_is_counted_in_the_videos_bars():
    # 4시간봉 종가 10 → 20 → 20 → 20: 두 번째 봉에서만 조건이 참
    df = bars([10] * 4 + [11, 12, 13, 20] + [20] * 8)
    out = on_4h(hold_bars=2).generate(df, df)
    # 4시간봉 두 개(8시간) 동안 유지한다. 1시간봉 두 개가 아니다.
    assert out["direction"].tolist() == [0] * 7 + [1] * 8 + [0]


@pytest.mark.parametrize("timeframe", ["4h", "1d"])
def test_higher_timeframe_signals_never_look_ahead(timeframe):
    """뒤를 잘라 다시 계산해도 앞부분이 같아야 한다 — 묶는 과정에서 미래가 새면 안 된다."""
    df = make_candles(900, "1h", derivatives=False)
    s = strategy(hold_bars=3, timeframe=timeframe, indicators_needed=[
        {"name": "EMA", "params": {"period": 5}}, {"name": "RSI", "params": {"period": 5}}],
        entry_conditions={"long": "close > ema_5 and rsi_5 > 55",
                          "short": "close < ema_5 and rsi_5 < 45"})
    full = s.generate(df, df)
    assert (full["direction"] != 0).any()
    for cut in (301, 502, 643, 899):                    # 긴 봉 중간에서 자른다
        part = s.generate(df.iloc[:cut], df.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut])


def test_a_video_that_names_no_timeframe_uses_the_engine_bars():
    df = make_candles(400, "1h", derivatives=False)
    unspoken = strategy(timeframe=None).generate(df, df)
    one_hour = strategy(timeframe="1h").generate(df, df)
    pd.testing.assert_frame_equal(unspoken, one_hour)
    assert spec.normalize(raw_spec(timeframe=None))["timeframe"] is None


def test_a_shorter_timeframe_than_the_bars_stays_silent():
    """1시간봉으로는 5분봉 조건을 계산할 수 없다. 엉뚱한 봉으로 답하지 않는다."""
    df = make_candles(400, "1h", derivatives=False)
    out = strategy(timeframe="5m", entry_conditions=RISING).generate(df, df)
    assert (out["direction"] == 0).all()


def test_the_engine_leaves_out_strategies_it_cannot_compute(tmp_path):
    raw = {"youtube": {"dir": str(tmp_path / "yt")}, "fx": {"interval": "1h"}}
    cfg = Config(raw)
    for name, tf in [("five_min", "5m"), ("four_hour", "4h"), ("unspoken", None)]:
        store.save(raw_spec(strategy_name=name, timeframe=tf), URL, cfg=cfg)
        store.set_enabled(name, True, cfg)
    names = {s.name for s in trader_with(raw, tmp_path).strategies()}
    assert {"yt_four_hour", "yt_unspoken"} <= names
    assert "yt_five_min" not in names

    # 엔진 봉을 낮추면 들어온다
    low = {**raw, "fx": {"interval": "5m"}}
    assert "yt_five_min" in {s.name for s in trader_with(low, tmp_path).strategies()}


# ─── 과거 검증 ───────────────────────────────────────────────────

from src.youtube import validation  # noqa: E402


def history(symbol, interval, count):
    """가짜 과거 봉. MT5 봉처럼 spread 열이 있다."""
    df = make_candles(1500, "1h", seed=sum(map(ord, symbol)), derivatives=False)
    return df[["open", "high", "low", "close", "volume", "spread"]]


def validated(cfg, **over) -> dict:
    return validation.run(spec.normalize(raw_spec(**over)), cfg,
                          symbols=[("EURUSD", "EURUSD"), ("GBPUSD", "GBPUSD")],
                          fetch=history, point=lambda name: 0.00001)


@pytest.fixture
def vcfg(tmp_path) -> Config:
    from src.config import load_config
    raw = dict(load_config(use_local=False).raw)
    raw["youtube"] = {"dir": str(tmp_path / "yt"),
                      "validation_status": str(tmp_path / "status.json")}
    return Config(raw)


def test_validation_reports_net_and_gross_and_years(vcfg):
    out = validated(vcfg)
    assert out["interval"] == "1h" and out["pairs"] == 2 and out["pairs_failed"] == []
    assert out["trades"] > validation.MIN_TRADES
    assert out["net_r"] < out["gross_r"], "비용을 빼면 반드시 더 나빠야 한다"
    assert out["verdict"] in {"양의우위", "음의우위", "판정불가", "표본부족"}
    assert 0 <= out["positive_pairs"] <= 2 and 0 <= out["win_rate"] <= 1
    assert sum(y["trades"] for y in out["by_year"]) == out["trades"]
    assert out["from"] < out["to"]
    json.dumps(out)                                   # 파일에 그대로 쓸 수 있어야 한다


def test_too_few_trades_is_not_judged(vcfg):
    """몇 건의 평균은 우연이다. 숫자를 내지 않는다."""
    never = {"long": "close > sma_3 * 100", "short": ""}
    out = validated(vcfg, entry_conditions=never)
    assert out["verdict"] == "거래부족" and out["net_r"] is None and out["trades"] == 0


def test_a_pair_without_history_is_skipped_and_reported(vcfg):
    def flaky(symbol, interval, count):
        if symbol == "GBPUSD":
            raise RuntimeError("no data")
        return history(symbol, interval, count)

    out = validation.run(spec.normalize(raw_spec()), vcfg,
                         symbols=[("EURUSD", "EURUSD"), ("GBPUSD", "GBPUSD")],
                         fetch=flaky, point=lambda name: 0.00001)
    assert out["pairs"] == 1 and out["pairs_failed"] == ["GBPUSD"]
    with pytest.raises(validation.ValidationError):
        validation.run(spec.normalize(raw_spec()), vcfg, symbols=[("GBPUSD", "GBPUSD")],
                       fetch=flaky, point=lambda name: 0.00001)


@pytest.mark.parametrize("timeframe, expected", [("1h", "1h"), ("4h", "1h"), ("1d", "1h"),
                                                 (None, "1h"), ("15m", "15m"), ("5m", "5m")])
def test_validation_uses_the_bars_the_engine_would_use(vcfg, timeframe, expected):
    """기본 군 전략은 엔진 봉(묶어서 계산), 단기 군 전략은 자기 시간봉."""
    assert validation.interval_for(spec.normalize(raw_spec(timeframe=timeframe)), vcfg) == expected


def test_a_one_minute_strategy_cannot_be_validated(vcfg):
    with pytest.raises(validation.ValidationError):
        validation.interval_for(spec.normalize(raw_spec(timeframe="1m")), vcfg)


def test_a_result_survives_toggling_but_not_a_rewrite(vcfg):
    record = store.save(raw_spec(), URL, cfg=vcfg)
    result = {"net_r": 0.05, "spec_created_at": record["created_at"]}
    assert store.set_validation("sma_trend", result, vcfg) is True
    store.set_enabled("sma_trend", True, vcfg)
    assert store.get("sma_trend", vcfg)["validation"]["net_r"] == 0.05

    # 다시 분석해 덮어쓰면 규칙이 달라질 수 있다 — 옛 성적표를 달고 있으면 안 된다
    store.save(raw_spec(), URL, overwrite=True, cfg=vcfg)
    assert store.get("sma_trend", vcfg)["validation"] is None


def test_a_result_for_an_older_version_of_the_strategy_is_discarded(vcfg):
    """검증은 몇 분 걸린다. 그 사이 전략이 바뀌었으면 그 결과는 옛 전략의 것이다."""
    store.save(raw_spec(), URL, cfg=vcfg)
    stale = {"net_r": 0.9, "spec_created_at": "2020-01-01T00:00:00+00:00"}
    assert store.set_validation("sma_trend", stale, vcfg) is False
    assert store.get("sma_trend", vcfg)["validation"] is None


def test_the_child_process_entry_saves_the_result(vcfg, monkeypatch):
    store.save(raw_spec(), URL, cfg=vcfg)
    monkeypatch.setattr(validation, "load_config", lambda: vcfg)
    real_run = validation.run
    monkeypatch.setattr(validation, "run", lambda spec_, cfg, progress=None: real_run(
        spec_, cfg, symbols=[("EURUSD", "EURUSD")], fetch=history,
        point=lambda name: 0.00001, progress=progress))

    assert validation.main(["sma_trend"]) == 0
    done = validation.read_status(vcfg)
    assert done["state"] == "done"
    # 통과하지 못했으면 보관함으로 옮겨져 있다 — 어느 쪽이든 결과는 전략과 함께 있다
    where = store.load_archived(vcfg) if done["archived"] else store.load_all(vcfg)
    saved = where[0]["validation"]
    assert saved["pairs"] == 1 and saved["trades"] > 0
    passed = saved["net_r"] is not None and saved["net_r"] >= 0
    assert done["archived"] is (not passed)
    assert len(store.load_all(vcfg)) + len(store.load_archived(vcfg)) == 1

    assert validation.main(["nope"]) == 1
    assert validation.read_status(vcfg)["state"] == "failed"


def _verdicts(monkeypatch, trades_by_timeframe):
    """시간봉마다 정해 둔 거래 수로 답하는 가짜 검증. 30건 미만이면 판정이 없다."""
    asked = []

    def fake_run(spec_, cfg, progress=None):
        asked.append(spec_["timeframe"])
        trades = trades_by_timeframe.get(spec_["timeframe"], 0)
        return {"trades": trades, "net_r": 0.04 if trades >= 30 else None,
                "interval": validation.interval_for(spec_, cfg), "pairs": 1}

    monkeypatch.setattr(validation, "run", fake_run)
    return asked


def test_a_strategy_without_a_timeframe_is_retried_on_other_bars(vcfg, monkeypatch):
    """영상이 봉을 말하지 않았고 1시간봉에서 거래가 없으면 다른 봉으로 내려간다."""
    spec_ = {**raw_spec(), "timeframe": None}
    asked = _verdicts(monkeypatch, {"15m": 400, "5m": 9000})

    result, chosen = validation.run_with_fallback(store.normalize(spec_), vcfg)
    assert asked == [None, "1d", "30m", "15m"]        # 처음 판정이 난 봉에서 멈춘다
    assert chosen == "15m" and result["timeframe_chosen"] == "15m"
    assert [t["timeframe"] for t in result["tried"]] == ["1h", "1d", "30m", "15m"]


def test_no_retry_when_the_video_named_a_timeframe_or_the_first_run_judged(vcfg, monkeypatch):
    asked = _verdicts(monkeypatch, {None: 500})
    named = store.normalize({**raw_spec(), "timeframe": "4h"})
    assert validation.run_with_fallback(named, vcfg)[1] is None     # 영상이 말한 봉만
    unnamed = store.normalize({**raw_spec(), "timeframe": None})
    result, chosen = validation.run_with_fallback(unnamed, vcfg)
    assert chosen is None and "tried" not in result                # 1시간봉에서 판정
    assert asked == ["4h", None]


def test_all_bars_without_a_verdict_leaves_the_timeframe_alone(vcfg, monkeypatch):
    _verdicts(monkeypatch, {})
    result, chosen = validation.run_with_fallback(
        store.normalize({**raw_spec(), "timeframe": None}), vcfg)
    assert chosen is None and result["net_r"] is None
    assert len(result["tried"]) == 5


def test_the_bar_found_by_validation_becomes_the_strategys_timeframe(vcfg, monkeypatch):
    """엔진은 검증한 봉으로 전략을 돌려야 한다 — 30분 이하면 단기 군이다."""
    from src.youtube.strategy import strategy_group
    store.save({**raw_spec(), "timeframe": None}, URL, cfg=vcfg)
    monkeypatch.setattr(validation, "load_config", lambda: vcfg)
    _verdicts(monkeypatch, {"30m": 200})

    assert validation.main(["sma_trend"]) == 0
    saved = store.get("sma_trend", vcfg)
    assert saved["spec"]["timeframe"] == "30m"
    assert saved["validation"]["timeframe_chosen"] == "30m"
    assert strategy_group(saved["spec"]["timeframe"], "1h") == "short"


@pytest.mark.parametrize("trades, net_r, kept", [
    (500, 0.04, True),       # 통과 — 목록에 남아 켤 수 있다
    (500, -0.04, False),     # 손실
    (0, None, False),        # 거래가 없어 판정 불가
    (12, None, False),       # 거래가 너무 적어 판정 불가
])
def test_only_a_strategy_that_passed_stays_on_the_list(vcfg, monkeypatch, trades, net_r, kept):
    """통과하지 못했으면 이유가 무엇이든 켤 수 없다. 목록에는 켤 수 있는 것만 둔다."""
    store.save(raw_spec(), URL, cfg=vcfg)
    monkeypatch.setattr(validation, "load_config", lambda: vcfg)
    monkeypatch.setattr(validation, "run", lambda spec_, cfg, progress=None: {
        "trades": trades, "net_r": net_r, "interval": "1h", "pairs": 28})

    assert validation.main(["sma_trend"]) == 0
    assert [r["spec"]["strategy_name"] for r in store.load_all(vcfg)] == (["sma_trend"] if kept else [])
    assert len(store.load_archived(vcfg)) == (0 if kept else 1)
    done = validation.read_status(vcfg)
    assert done["archived"] is (not kept) and done["trades"] == trades


def test_a_strategy_that_cannot_be_validated_is_archived_on_arrival(client, cfg, monkeypatch):
    """1분봉처럼 검증할 길이 없는 전략. 통과할 수 없으니 목록에 둘 이유가 없다."""
    from src.server import youtube_api

    def cannot(name, cfg_):
        raise validation.ValidationError("1m봉 전략은 검증할 수 없습니다")

    monkeypatch.setattr(youtube_api.validation, "enqueue", cannot)
    made = client.post("/api/youtube/extract", json={"url": URL}).json()
    assert made["archived"] is True and made["validation_queued"] is False
    listed = client.get("/api/youtube/strategies").json()
    assert listed["strategies"] == []
    assert [a["strategy_name"] for a in listed["archived"]] == ["sma_trend"]


def test_only_one_validation_runs_at_a_time(vcfg, monkeypatch):
    class Alive:
        def poll(self):
            return None

    store.save(raw_spec(), URL, cfg=vcfg)
    spawned = []
    monkeypatch.setattr(validation, "_process", None)
    monkeypatch.setattr(validation, "spawn", lambda name: spawned.append(name) or Alive())

    assert validation.start("sma_trend", vcfg)["state"] == "running"
    with pytest.raises(validation.ValidationError, match="이미"):
        validation.start("sma_trend", vcfg)
    assert spawned == ["sma_trend"]
    assert validation.status(vcfg)["state"] == "running"


def test_queued_validations_run_one_after_another(vcfg, monkeypatch):
    import threading
    import time

    class Child:
        def __init__(self):
            self.finished = threading.Event()

        def poll(self):
            return 0 if self.finished.is_set() else None

        def wait(self):
            self.finished.wait(5)

    store.save(raw_spec(), URL, cfg=vcfg)
    store.save({**raw_spec(), "strategy_name": "sma_other"}, URL, cfg=vcfg)
    children, names = [], []

    def spawn(name):
        names.append(name)
        children.append(Child())
        return children[-1]

    monkeypatch.setattr(validation, "_process", None)
    monkeypatch.setattr(validation, "_drainer", None)
    monkeypatch.setattr(validation, "_queue", [])
    monkeypatch.setattr(validation, "spawn", spawn)

    def wait_for(condition):
        for _ in range(200):
            if condition():
                return True
            time.sleep(0.01)
        return False

    validation.enqueue("sma_trend", vcfg)
    validation.enqueue("sma_other", vcfg)
    assert wait_for(lambda: names == ["sma_trend"])
    assert validation.queued() == ["sma_other"]          # 앞의 것이 끝나길 기다린다

    children[0].finished.set()
    assert wait_for(lambda: names == ["sma_trend", "sma_other"])
    assert validation.queued() == []
    children[1].finished.set()
    assert wait_for(lambda: validation._drainer is None)


def test_extracting_a_strategy_queues_its_validation(client, monkeypatch):
    from src.server import youtube_api
    queued = []
    monkeypatch.setattr(youtube_api.validation, "enqueue",
                        lambda name, cfg_: queued.append(name))
    made = client.post("/api/youtube/extract", json={"url": URL}).json()
    assert queued == ["sma_trend"] and made["validation_queued"] is True
    assert client.get("/api/youtube/strategies").json()["validation_queue"] == []


def test_a_dead_process_is_not_reported_as_running_forever(vcfg, monkeypatch):
    monkeypatch.setattr(validation, "_process", None)
    validation.write_status(vcfg, name="sma_trend", state="running", done=3, total=28)
    seen = validation.status(vcfg)
    assert seen["state"] == "failed" and "끝났습니다" in seen["error"]


def test_the_validate_endpoint_needs_a_json_body(client, cfg, monkeypatch):
    from src.server import youtube_api
    started = []
    monkeypatch.setattr(youtube_api.validation, "start",
                        lambda name, cfg_: started.append(name) or {"state": "running"})
    monkeypatch.setattr(youtube_api.validation, "status", lambda cfg_: {"state": "idle"})
    store.save(raw_spec(), URL, cfg=cfg)
    path = "/api/youtube/strategies/sma_trend/validate"

    assert client.post(path).status_code == 422               # 다른 출처가 보낼 수 있는 형태
    assert client.post(path, data={"confirm": "true"}).status_code == 422
    assert started == []
    assert client.post(path, json={"confirm": True}).json() == {"state": "running"}
    assert started == ["sma_trend"]

    listed = client.get("/api/youtube/strategies").json()
    assert listed["validation_job"] == {"state": "idle"}
    assert listed["strategies"][0]["validation"] is None


# ─── 과거 검증에서 손실이면 켤 수 없다 ───────────────────────────

def judged(cfg, net_r, name="sma_trend", **spec_over) -> None:
    record = store.save(raw_spec(strategy_name=name, **spec_over), URL, cfg=cfg)
    result = {"net_r": net_r, "verdict": "x", "spec_created_at": record["created_at"]}
    assert store.set_validation(name, result, cfg) is True


@pytest.mark.parametrize("net_r, blocked", [(-0.001, True), (-0.12, True), (0.0, False),
                                            (0.03, False), (None, False)])
def test_only_a_loss_after_costs_blocks_a_strategy(vcfg, net_r, blocked):
    """판정하지 못한 것(None)과 검증하지 않은 것은 막지 않는다 — 모르는 것과 나쁜 것은 다르다."""
    judged(vcfg, net_r)
    # vcfg 에는 require_validation 이 없다 — 손실 차단만 보는 경우다
    assert store.blocked_by_validation(store.get("sma_trend", vcfg), vcfg) is blocked
    store.save(raw_spec(strategy_name="unjudged"), URL, cfg=vcfg)
    assert store.blocked_by_validation(store.get("unjudged", vcfg), vcfg) is False


def test_a_losing_strategy_cannot_be_switched_on(vcfg):
    judged(vcfg, -0.12)
    with pytest.raises(store.BlockedError, match="손실"):
        store.set_enabled("sma_trend", True, vcfg)
    assert store.get("sma_trend", vcfg)["enabled"] is False
    store.set_enabled("sma_trend", False, vcfg)          # 끄는 것은 언제나 된다


def test_a_strategy_that_was_on_is_switched_off_when_it_turns_out_to_lose(vcfg):
    record = store.save(raw_spec(), URL, cfg=vcfg)
    store.set_enabled("sma_trend", True, vcfg)
    store.set_validation("sma_trend", {"net_r": -0.05,
                                       "spec_created_at": record["created_at"]}, vcfg)
    assert store.get("sma_trend", vcfg)["enabled"] is False
    assert enabled_strategies(vcfg) == []


def test_a_passing_result_leaves_the_switch_alone(vcfg):
    record = store.save(raw_spec(), URL, cfg=vcfg)
    store.set_enabled("sma_trend", True, vcfg)
    store.set_validation("sma_trend", {"net_r": 0.04,
                                       "spec_created_at": record["created_at"]}, vcfg)
    assert [s.name for s in enabled_strategies(vcfg)] == ["yt_sma_trend"]


def test_the_engine_ignores_a_blocked_strategy_even_if_the_file_says_enabled(vcfg):
    """이 규칙이 생기기 전에 켜 둔 전략, 손으로 고친 파일."""
    judged(vcfg, -0.12)
    judged(vcfg, -0.2, name="quarter", timeframe="15m")
    for name in ("sma_trend", "quarter"):
        path = store.directory(vcfg) / f"{name}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["enabled"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")
    from src.youtube import short_strategies
    assert enabled_strategies(vcfg) == [] and short_strategies(vcfg) == []


def test_rewriting_the_strategy_lifts_the_block(vcfg):
    judged(vcfg, -0.12)
    store.save(raw_spec(), URL, overwrite=True, cfg=vcfg)   # 규칙이 달라졌을 수 있다
    assert store.set_enabled("sma_trend", True, vcfg)["enabled"] is True


def test_the_api_refuses_and_reports_the_block(client, cfg):
    judged(cfg, -0.12)
    refused = client.post("/api/youtube/strategies/sma_trend/enable", json={"on": True})
    assert refused.status_code == 409 and "손실" in refused.json()["detail"]
    row = client.get("/api/youtube/strategies").json()["strategies"][0]
    assert row["blocked"] is True and row["enabled"] is False
    assert client.post("/api/youtube/strategies/sma_trend/enable",
                       json={"on": False}).status_code == 200


# ─── 손실로 검증된 전략은 보관함으로 ─────────────────────────────

def test_an_archived_strategy_leaves_the_list_and_the_vote(vcfg):
    judged(vcfg, -0.12)
    judged(vcfg, 0.05, name="keeper")
    store.archive("sma_trend", vcfg)

    assert [r["spec"]["strategy_name"] for r in store.load_all(vcfg)] == ["keeper"]
    shelved = store.load_archived(vcfg)
    assert [r["spec"]["strategy_name"] for r in shelved] == ["sma_trend"]
    assert shelved[0]["validation"]["net_r"] == -0.12, "성적표는 함께 옮겨진다"
    assert shelved[0]["enabled"] is False
    assert (store.archive_directory(vcfg) / "sma_trend.json").exists()
    with pytest.raises(store.StoreError):
        store.set_enabled("sma_trend", True, vcfg)        # 목록에 없는 전략은 켤 수 없다


def test_an_archived_name_can_be_used_again(vcfg):
    """같은 영상을 다시 분석하면 LLM 이 같은 이름을 지을 수 있다. 보관본이 막으면 안 된다."""
    judged(vcfg, -0.12)
    store.archive("sma_trend", vcfg)
    store.save(raw_spec(), URL, cfg=vcfg)
    assert len(store.load_all(vcfg)) == 1 and len(store.load_archived(vcfg)) == 1
    record = store.get("sma_trend", vcfg)
    store.set_validation("sma_trend", {"net_r": -0.3,
                                       "spec_created_at": record["created_at"]}, vcfg)
    store.archive("sma_trend", vcfg)                      # 옛 보관본을 덮어쓴다
    assert [r["validation"]["net_r"] for r in store.load_archived(vcfg)] == [-0.3]


def test_the_list_keeps_archived_strategies_apart(client, cfg):
    judged(cfg, -0.12)
    judged(cfg, 0.05, name="keeper")
    store.archive("sma_trend", cfg)
    body = client.get("/api/youtube/strategies").json()
    assert [s["strategy_name"] for s in body["strategies"]] == ["keeper"]
    # 보관함은 규칙·검증 성적·영상 주소를 함께 보여 준다
    kept = body["archived"]
    assert [a["strategy_name"] for a in kept] == ["sma_trend"]
    assert kept[0]["source_url"] == URL and kept[0]["validation"]["net_r"] == -0.12
    assert kept[0]["entry_conditions"]["long"] and kept[0]["enabled"] is False


# ─── 검증을 통과해야 켤 수 있다 ──────────────────────────────────

@pytest.fixture
def strict(vcfg) -> Config:
    raw = dict(vcfg.raw)
    raw["youtube"] = {**raw["youtube"], "require_validation": True}
    return Config(raw)


def test_the_committed_config_requires_validation():
    from src.config import load_config
    assert load_config(use_local=False).get("youtube.require_validation") is True


def test_an_unvalidated_strategy_cannot_be_switched_on(strict):
    store.save(raw_spec(), URL, cfg=strict)
    with pytest.raises(store.BlockedError, match="검증"):
        store.set_enabled("sma_trend", True, strict)
    assert store.get("sma_trend", strict)["enabled"] is False


@pytest.mark.parametrize("net_r, allowed", [(0.0, True), (0.04, True), (-0.01, False),
                                            (None, False)])
def test_only_a_passing_result_unlocks_the_switch(strict, net_r, allowed):
    """검증을 돌렸다는 것과 통과했다는 것은 다르다. 판정이 없으면(None) 근거도 없다."""
    judged(strict, net_r)
    if allowed:
        assert store.set_enabled("sma_trend", True, strict)["enabled"] is True
        assert [s.name for s in enabled_strategies(strict)] == ["yt_sma_trend"]
    else:
        with pytest.raises(store.BlockedError):
            store.set_enabled("sma_trend", True, strict)


def test_the_engine_leaves_out_unvalidated_strategies_already_marked_enabled(strict, vcfg):
    """이 규칙 이전에 켜 둔 전략은 파일에 enabled 로 남아 있다."""
    store.save(raw_spec(), URL, cfg=vcfg)
    store.set_enabled("sma_trend", True, vcfg)            # 규칙이 없던 때
    assert [s.name for s in enabled_strategies(vcfg)] == ["yt_sma_trend"]
    assert enabled_strategies(strict) == []               # 규칙이 생긴 뒤


def test_the_reason_says_which_kind_of_block(strict):
    store.save(raw_spec(), URL, cfg=strict)
    assert "하지 않았습니다" in store.block_reason(store.get("sma_trend", strict), strict)
    judged(strict, None, name="thin")
    assert "판정할 수 없습니다" in store.block_reason(store.get("thin", strict), strict)
    judged(strict, -0.1, name="loser")
    assert "손실" in store.block_reason(store.get("loser", strict), strict)
    judged(strict, 0.1, name="winner")
    assert store.block_reason(store.get("winner", strict), strict) is None


def test_a_daily_strategy_asks_for_enough_hourly_bars_to_warm_up():
    """일봉 200일선을 1시간봉으로 받으면 200일치(여유 포함)가 필요하다."""
    spec = {"strategy_name": "slow", "timeframe": "1d",
            "indicators_needed": [{"name": "SMA", "params": {"period": 200}},
                                  {"name": "RSI", "params": {"period": 2}}]}
    assert YoutubeStrategy(spec).warmup_bars("1h") == 220 * 24
    assert YoutubeStrategy({**spec, "timeframe": "1h"}).warmup_bars("1h") == 220
    assert YoutubeStrategy({**spec, "indicators_needed": []}).warmup_bars("1h") == 0


def test_training_reuses_signals_made_from_the_full_history():
    """학습 구간만 잘라 다시 계산하면 긴 지표의 예열이 끊긴다 — 전체 봉의 신호를 그대로 쓴다."""
    from src.live.signals import _WithHistory
    index = pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC")
    full = pd.DataFrame({"direction": [0, 0, 1, 1, 0, -1], "strength": 1.0}, index=index)
    wrapped = _WithHistory(YoutubeStrategy(
        {"strategy_name": "slow", "timeframe": "1d", "indicators_needed": []}), full)

    got = wrapped.generate(pd.DataFrame(index=index[3:]), pd.DataFrame(index=index[3:]))

    assert wrapped.name == "yt_slow" and list(got["direction"]) == [1, 0, -1]


def test_a_strategy_the_user_forced_on_skips_the_validation_block(strict):
    """youtube.force_enabled 에 적은 전략만 손실 검증이어도 켤 수 있다. 다른 전략은 그대로 막힌다."""
    raw = dict(strict.raw)
    raw["youtube"] = {**raw["youtube"], "force_enabled": ["loser"]}
    forced = Config(raw)
    judged(forced, -0.1, name="loser")
    judged(forced, -0.1, name="other")

    assert store.block_reason(store.get("loser", forced), forced) is None
    assert store.set_enabled("loser", True, forced)["enabled"] is True
    assert [s.name for s in enabled_strategies(forced)] == ["yt_loser"]
    with pytest.raises(store.BlockedError):
        store.set_enabled("other", True, forced)


# ─── 영상이 말하지 않은 방향은 만들지 않는다 ─────────────────────

def test_a_long_only_video_stays_long_only():
    """롱만 설명한 영상에서 숏을 뒤집어 만들면 그건 영상의 전략이 아니다."""
    one_sided = raw_spec(entry_conditions={"long": "close > sma_3", "short": ""})
    out = spec.parse(json.dumps(one_sided))
    assert out["entry_conditions"] == {"long": "close > sma_3", "short": ""}

    df = make_candles(400, "1h", derivatives=False)
    signals = YoutubeStrategy(out).generate(df, df)
    assert (signals["direction"] >= 0).all()


def test_the_prompt_forbids_inventing_the_other_side():
    prompt = pipeline.SYSTEM_PROMPT
    assert "전혀 언급하지 않으면" in prompt and "지어내거나 뒤집어 만들지 않는다" in prompt
    assert "언급했을 때만 대칭으로" in prompt


def test_the_main_app_serves_the_youtube_routes():
    from src.server.app import app
    assert {"/api/youtube/strategies", "/api/youtube/extract"} <= set(app.openapi()["paths"])


# ─── 통과 기준을 최근 구간으로 본다 (youtube.pass_recent_days) ────

def _ledger(old_r: float, new_r: float, n_old: int = 200, n_new: int = 100) -> pd.DataFrame:
    """2020년에 n_old 건, 2026년에 n_new 건. net 과 gross 가 같은 장부."""
    when = (list(pd.date_range("2020-01-01", periods=n_old, freq="D", tz="UTC"))
            + list(pd.date_range("2026-01-01", periods=n_new, freq="D", tz="UTC")))
    one = pd.DataFrame({"symbol": "EURUSD", "exit_time": when,
                        "r": [old_r] * n_old + [new_r] * n_new})
    return pd.concat([one.assign(mode="net"), one.assign(mode="gross")], ignore_index=True)


UNTIL = pd.Timestamp("2026-06-01", tz="UTC")


def test_the_recent_window_decides_instead_of_the_whole_history():
    out = validation.summarise(_ledger(-0.5, 0.2), recent_days=730, until=UNTIL)

    assert out["net_r"] < 0, "전체 기간은 손실이다"
    assert out["judged_r"] == 0.2 and out["recent"]["net_r"] == 0.2
    assert out["recent"]["trades"] == 100 and out["recent"]["days"] == 730
    assert out["recent"]["from"] == "2024-06-01" and out["recent"]["win_rate"] == 1.0


def test_a_good_history_does_not_save_a_losing_recent_window():
    out = validation.summarise(_ledger(0.5, -0.2), recent_days=730, until=UNTIL)
    assert out["net_r"] > 0 and out["judged_r"] == -0.2


def test_too_few_recent_trades_is_not_judged():
    out = validation.summarise(_ledger(0.5, 0.2, n_new=validation.MIN_TRADES - 1),
                               recent_days=730, until=UNTIL)
    assert out["net_r"] > 0 and out["judged_r"] is None
    assert out["recent"]["net_r"] is None and out["recent"]["trades"] == validation.MIN_TRADES - 1


def test_without_a_recent_window_the_whole_history_decides():
    out = validation.summarise(_ledger(-0.5, 0.2))
    assert out["recent"] is None and out["judged_r"] == out["net_r"] < 0


def test_the_committed_config_judges_the_last_two_years():
    from src.config import load_config
    assert load_config(use_local=False).get("youtube.pass_recent_days") == 730


def test_a_validation_run_reports_the_recent_window(vcfg):
    raw = dict(vcfg.raw)
    raw["youtube"] = {**raw["youtube"], "pass_recent_days": 30}
    out = validated(Config(raw))

    assert out["recent"]["days"] == 30 and 0 < out["recent"]["trades"] < out["trades"]
    assert out["judged_r"] == out["recent"]["net_r"]
    assert validated(vcfg)["recent"] is None, "설정이 없으면 예전처럼 전체 기간만 본다"


@pytest.mark.parametrize("net_r, judged, blocked", [(-0.05, 0.03, False), (0.05, -0.03, True)])
def test_the_block_follows_the_recent_window_when_there_is_one(strict, net_r, judged, blocked):
    record = store.save(raw_spec(), URL, cfg=strict)
    result = {"net_r": net_r, "judged_r": judged, "trades": 900, "verdict": "x",
              "recent": {"days": 730, "from": "2024-06-01", "trades": 100, "net_r": judged},
              "spec_created_at": record["created_at"]}
    assert store.set_validation("sma_trend", result, strict) is True

    reason = store.block_reason(store.get("sma_trend", strict), strict)

    assert (reason is not None) is blocked
    if blocked:
        assert "최근 2년 검증" in reason and "-0.030R" in reason


def test_too_few_recent_trades_blocks_with_the_recent_count(strict):
    record = store.save(raw_spec(), URL, cfg=strict)
    result = {"net_r": 0.05, "judged_r": None, "trades": 900, "verdict": "x",
              "recent": {"days": 730, "from": "2024-06-01", "trades": 7, "net_r": None},
              "spec_created_at": record["created_at"]}
    store.set_validation("sma_trend", result, strict)

    assert "7건" in store.block_reason(store.get("sma_trend", strict), strict)


@pytest.mark.parametrize("judged, kept", [(0.02, True), (-0.02, False), (None, False)])
def test_the_list_keeps_what_passed_the_recent_window(vcfg, monkeypatch, judged, kept):
    """전체 기간이 손실이어도 최근 구간이 플러스면 목록에 남는다. 반대면 보관함으로 간다."""
    store.save(raw_spec(), URL, cfg=vcfg)
    monkeypatch.setattr(validation, "load_config", lambda: vcfg)
    monkeypatch.setattr(validation, "run", lambda spec_, cfg, progress=None: {
        "trades": 900, "net_r": -0.04 if kept else 0.04, "judged_r": judged,
        "interval": "1h", "pairs": 28})

    assert validation.main(["sma_trend"]) == 0
    assert len(store.load_all(vcfg)) == (1 if kept else 0)
    assert validation.read_status(vcfg)["net_r"] == judged


@pytest.mark.parametrize("auto, judged, enabled", [(True, 0.02, True), (True, -0.02, False),
                                                   (False, 0.02, False)])
def test_a_strategy_that_passes_is_switched_on_when_asked(vcfg, monkeypatch, auto, judged, enabled):
    """youtube.auto_enable_passed 가 켜져 있으면 통과한 전략은 바로 투표에 들어간다."""
    raw = dict(vcfg.raw)
    raw["youtube"] = {**raw["youtube"], "auto_enable_passed": auto, "require_validation": True}
    cfg = Config(raw)
    store.save(raw_spec(), URL, cfg=cfg)
    monkeypatch.setattr(validation, "load_config", lambda: cfg)
    monkeypatch.setattr(validation, "run", lambda spec_, c, progress=None: {
        "trades": 900, "net_r": judged, "judged_r": judged, "interval": "1h", "pairs": 28})

    assert validation.main(["sma_trend"]) == 0

    assert [s.name for s in enabled_strategies(cfg)] == (["yt_sma_trend"] if enabled else [])
    assert validation.read_status(cfg)["enabled"] is enabled


def test_the_committed_config_switches_on_what_passes():
    from src.config import load_config
    assert load_config(use_local=False).get("youtube.auto_enable_passed") is True


# ─── UT Bot 추적 손절선 (트레이딩뷰 Renewal_V 재구성 지표의 매수/매도 신호) ───


def ut_bars(closes) -> pd.DataFrame:
    """고가·저가가 종가 ±0.5 인 봉. True Range = max(1, |종가 변화| + 0.5)."""
    frame = bars(closes)
    return frame.assign(high=frame["close"] + 0.5, low=frame["close"] - 0.5)


def test_the_ut_trail_only_rises_while_price_stays_above_it():
    cols = indicators.columns(ut_bars([10.0, 10.4, 10.8, 10.6, 10.9]),
                              [{"name": "UT_BOT", "params": {"period": 1, "mult": 2}}])

    trail = cols["ut_trail_1"].to_numpy()

    # 손절폭 = 2 × TR(1.0) = 2. 종가 − 2 가 직전 선보다 낮으면 선은 내려가지 않는다.
    assert trail.tolist() == pytest.approx([8.0, 8.4, 8.8, 8.8, 8.9])


def test_the_ut_trail_flips_above_price_when_the_close_breaks_it():
    cols = indicators.columns(ut_bars([10.0, 10.4, 8.0, 7.9, 8.3, 10.5]),
                              [{"name": "UT_BOT", "params": {"period": 1, "mult": 2}}])

    trail = cols["ut_trail_1"].to_numpy()

    # 8.0 이 선(8.4)을 깨면 선은 종가 + 2×TR(2.9) 로 넘어가고, 그 뒤로는 내려가기만 한다.
    # 10.5 가 선(9.9)을 넘으면 다시 종가 − 2×TR(2.7) 로 내려온다.
    assert trail.tolist() == pytest.approx([8.0, 8.4, 13.8, 9.9, 9.9, 5.1])


@pytest.mark.parametrize("params", [{"period": 0}, {"period": 1, "mult": 0},
                                    {"period": 1, "mult": 51}])
def test_bad_ut_bot_parameters_are_rejected(params):
    with pytest.raises(indicators.IndicatorError):
        indicators.columns(ut_bars([10.0, 10.4, 10.8]),
                           [{"name": "UT_BOT", "params": params}])


def test_a_ut_buy_signal_needs_the_trend_to_agree():
    """Renewal_V 재구성: UT Bot 매수 신호 + DaebuTrend 상승(CCI ≥ 0 ⇔ 종가 ≥ 평균)."""
    renewal = spec.normalize(raw_spec(
        strategy_name="renewal_v",
        indicators_needed=[{"name": "UT_BOT", "params": {"period": 1, "mult": 2}},
                           {"name": "SMA", "params": {"period": 3}}],
        entry_conditions={
            "long": "close > ut_trail_1 and prev_close <= prev_ut_trail_1 and close >= sma_3",
            "short": "close < ut_trail_1 and prev_close >= prev_ut_trail_1 and close < sma_3"}))
    frame = ut_bars([10.0, 10.4, 8.0, 7.9, 8.3, 10.5, 10.6, 8.0])

    signal = YoutubeStrategy(renewal, hold_bars=1).generate(frame, None)["direction"]

    # 10.5 가 선(9.9)을 위로 넘고 3봉 평균 위 → 매수. 8.0 두 번은 선을 깨고 평균 아래 → 매도.
    assert signal.tolist() == [0, 0, -1, 0, 0, 1, 0, -1]


def test_the_prompt_lists_every_supported_indicator_variable():
    assert "UT_BOT" in pipeline.SYSTEM_PROMPT and "ut_trail_N" in pipeline.SYSTEM_PROMPT


# ─── 지지·저항 박스 (Renewal_V 재구성 지표의 오더블록) ───────────────


def box_bars(rows) -> pd.DataFrame:
    """(고가, 저가, 종가) 로 만든 봉. 시가는 종가와 같다."""
    high, low, close = (np.asarray(col, dtype="float64") for col in zip(*rows))
    idx = pd.date_range("2026-01-01", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": np.full(len(rows), 100.0)}, index=idx)


def nan_then(leading: int, *values: float) -> list[float]:
    return [np.nan] * leading + list(values)


def test_a_support_box_appears_when_the_close_breaks_a_swing_high():
    frame = box_bars([(10, 9, 9.5), (9, 7, 8), (10, 8, 9), (11, 9, 10), (13, 10, 12),
                      (12, 10.5, 11), (11.5, 10, 10.5), (12, 9.5, 11.5), (14, 11, 13.5),
                      (13, 9, 9.2), (13, 9, 12.5)])

    cols = indicators.columns(frame, [{"name": "ORDER_BLOCK", "params": {"period": 2}}])

    # 스윙 고점 13(4번 봉)을 8번 봉 종가 13.5 가 넘는다. 그 사이 저가가 가장 낮은
    # 7번 봉(12~9.5)이 지지 박스다. 9번 봉 몸통이 9.5 아래로 내려가면 박스는 깨진다.
    assert cols["ob_sup_top_2"].tolist() == pytest.approx(nan_then(8, 12, np.nan, np.nan),
                                                          nan_ok=True)
    assert cols["ob_sup_btm_2"].tolist() == pytest.approx(nan_then(8, 9.5, np.nan, np.nan),
                                                          nan_ok=True)
    assert cols["ob_res_top_2"].isna().all()


def test_a_resistance_box_appears_when_the_close_breaks_a_swing_low():
    frame = box_bars([(10, 9, 9.5), (9, 7, 8), (10, 8, 9), (11, 9, 10), (10, 8.5, 9),
                      (9, 6, 6.5), (12, 6, 11.5), (11.5, 8, 8.5)])

    cols = indicators.columns(frame, [{"name": "ORDER_BLOCK", "params": {"period": 2}}])

    # 스윙 저점 7(1번 봉)을 5번 봉 종가 6.5 가 깬다. 그 사이 고가가 가장 높은
    # 3번 봉(11~9)이 저항 박스다. 6번 봉 몸통이 11 위로 올라가면 박스는 깨진다.
    assert cols["ob_res_top_2"].tolist() == pytest.approx(nan_then(5, 11, np.nan, np.nan),
                                                          nan_ok=True)
    assert cols["ob_res_btm_2"].tolist() == pytest.approx(nan_then(5, 9, np.nan, np.nan),
                                                          nan_ok=True)
    # 6번 봉은 스윙 고점 11(3번 봉)도 넘으므로 5번 봉(9~6)이 새 지지 박스가 된다.
    assert cols["ob_sup_top_2"].tolist() == pytest.approx(nan_then(6, 9, 9), nan_ok=True)
    assert cols["ob_sup_btm_2"].tolist() == pytest.approx(nan_then(6, 6, 6), nan_ok=True)


def test_order_blocks_never_look_at_later_bars():
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 1, 400))
    frame = box_bars(list(zip(close + rng.random(400), close - rng.random(400), close)))
    wanted = [{"name": "ORDER_BLOCK", "params": {"period": 5}}]

    full = pd.DataFrame(indicators.columns(frame, wanted)).filter(like="ob_")

    assert full.notna().any().all()             # 박스가 실제로 생겨야 의미가 있다
    for cut in (60, 211, 399):
        part = pd.DataFrame(indicators.columns(frame.iloc[:cut], wanted)).filter(like="ob_")
        pd.testing.assert_frame_equal(part, full.iloc[:cut])


@pytest.mark.parametrize("period", [0, 1, 1001])
def test_bad_order_block_periods_are_rejected(period):
    with pytest.raises(indicators.IndicatorError):
        indicators.columns(box_bars([(10, 9, 9.5)] * 5),
                           [{"name": "ORDER_BLOCK", "params": {"period": period}}])


def test_the_prompt_lists_the_order_block_variables():
    assert "ORDER_BLOCK" in pipeline.SYSTEM_PROMPT and "ob_sup_top_N" in pipeline.SYSTEM_PROMPT


def test_bollinger_bands_can_be_built_on_the_open():
    """시가 기준 밴드는 열 이름에 기준이 들어가 종가 기준 밴드와 함께 쓸 수 있다."""
    import numpy as np
    import pandas as pd
    from src.youtube import indicators
    rng = np.random.default_rng(3)
    close = pd.Series(100 + rng.normal(0, 1, 60).cumsum())
    df = pd.DataFrame({"open": close.shift(1).fillna(100.0), "high": close + 1,
                       "low": close - 1, "close": close, "volume": 1.0})

    cols = indicators.columns(df, [
        {"name": "BBANDS", "params": {"period": 20, "std": 2}},
        {"name": "BBANDS", "params": {"period": 4, "std": 4, "source": "open"}}])

    window = df["open"].iloc[-4:]
    assert cols["bb_lower_open_4"].iloc[-1] == pytest.approx(
        window.mean() - 4 * window.std(ddof=0))
    assert cols["bb_upper_open_4"].iloc[-1] == pytest.approx(
        window.mean() + 4 * window.std(ddof=0))
    assert "bb_lower_20" in cols and "bb_mid_open_4" in cols


def test_a_spec_may_name_the_price_a_band_is_built_on():
    band = {"name": "BBANDS", "params": {"period": 4, "std": 4, "source": "open"}}
    checked = spec.normalize(raw_spec(
        indicators_needed=[band],
        entry_conditions={"long": "low <= bb_lower_open_4", "short": "high >= bb_upper_open_4"}))
    spec.validate(checked)
    assert checked["indicators_needed"][0]["params"]["source"] == "open"
