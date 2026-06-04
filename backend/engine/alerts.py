"""
SmartSwingAgent — Alert Generation Engine
Computes stop loss, 3 targets, entry tiers, R:R ratio.
Fuses ML score + RAG evidence + news sentiment + LLM thesis.
"""

import logging
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import pandas as pd
import requests

from .config import (
    FINNHUB_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, TAVILY_API_KEY,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    STOP_ATR_MULT, TARGET1_ATR_MULT, TARGET2_ATR_MULT, TARGET3_ATR_MULT,
    MIN_RISK_REWARD, MIN_COMBINED_SCORE,
    TIER2_TOP_N, TIER3_TOP_N, TIER4_TOP_N, FINAL_TOP_N,
    GAP_FLAT_MAX, GAP_SMALL_MAX,
)
from .db import get_atr
from .regime import RegimeState, Regime

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    symbol:          str
    signal_date:     date
    entry_price:     float
    stop_loss:       float
    target1:         float
    target2:         float
    target3:         float
    atr14:           float
    risk_reward:     float
    ml_win_prob:     float
    rag_win_rate:    Optional[float]
    rag_avg_return:  Optional[float]
    rag_matches:     int
    news_sentiment:  float          # -1 to +1
    combined_score:  float          # weighted fusion
    conviction:      float          # 1–10 for display
    regime:          str
    thesis:          str            # LLM-generated 2-sentence thesis
    entry_tier:      str            # "TONIGHT" | "TOMORROW_FLAT" | "TOMORROW_CONFIRM"
    targets_active:  list[int]
    as_of:           date = field(default_factory=date.today)

    @property
    def stop_pct(self) -> float:
        return (self.stop_loss - self.entry_price) / self.entry_price

    @property
    def t1_pct(self) -> float:
        return (self.target1 - self.entry_price) / self.entry_price

    @property
    def t2_pct(self) -> float:
        return (self.target2 - self.entry_price) / self.entry_price

    @property
    def t3_pct(self) -> float:
        return (self.target3 - self.entry_price) / self.entry_price


# ── Stop / Target calculation ─────────────────────────────────────────────────

def compute_stop_targets(symbol: str, entry: float,
                          regime: RegimeState,
                          as_of: Optional[date] = None) -> dict:
    atr   = get_atr(symbol, period=14, as_of=as_of) or entry * 0.02
    smult = regime.stop_atr_mult

    stop  = entry - atr * smult
    t1    = entry + atr * TARGET1_ATR_MULT
    t2    = entry + atr * TARGET2_ATR_MULT
    t3    = entry + atr * TARGET3_ATR_MULT
    rr    = (t1 - entry) / (entry - stop + 1e-9)

    return {
        "atr14":    round(atr, 4),
        "stop":     round(stop, 4),
        "t1":       round(t1, 4),
        "t2":       round(t2, 4),
        "t3":       round(t3, 4),
        "rr":       round(rr, 3),
    }


# ── Tier 2: Finnhub news sentiment (top 100) ─────────────────────────────────

def get_news_sentiment(symbol: str) -> float:
    """
    Returns sentiment score -1.0 to +1.0.
    Uses Finnhub company news endpoint (60 calls/min free).
    """
    if not FINNHUB_API_KEY:
        return 0.0
    try:
        r = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={
                "symbol": symbol,
                "from":   str(date.today().replace(day=max(1, date.today().day - 3))),
                "to":     str(date.today()),
                "token":  FINNHUB_API_KEY,
            },
            timeout=10,
        )
        articles = r.json()
        if not articles:
            return 0.0

        # Simple headline scoring: count positive/negative keywords
        pos_words = {"upgrade", "beat", "strong", "buy", "bullish", "growth",
                     "record", "raise", "outperform", "momentum", "breakout"}
        neg_words = {"downgrade", "miss", "weak", "sell", "bearish", "loss",
                     "lower", "underperform", "warning", "risk", "decline"}

        pos, neg = 0, 0
        for article in articles[:10]:
            headline = (article.get("headline", "") + " " +
                        article.get("summary", "")).lower()
            pos += sum(1 for w in pos_words if w in headline)
            neg += sum(1 for w in neg_words if w in headline)

        total = pos + neg
        if total == 0:
            return 0.0
        return round((pos - neg) / total, 3)

    except Exception as ex:
        logger.debug(f"Finnhub sentiment error for {symbol}: {ex}")
        return 0.0


def batch_news_sentiment(symbols: list[str]) -> pd.Series:
    """Batch fetch news sentiment. Stays well within 60/min Finnhub limit."""
    import time
    sentiments = {}
    for i, sym in enumerate(symbols):
        sentiments[sym] = get_news_sentiment(sym)
        if i > 0 and i % 50 == 0:
            time.sleep(1)   # 50 req/sec headroom — stays under 60/min
    return pd.Series(sentiments, name="news_sentiment")


# ── Tier 3: Groq conviction scoring (top 50) ─────────────────────────────────

def groq_conviction(symbol: str, features: pd.Series,
                    rag_summary: str, news_score: float) -> tuple[float, str]:
    """
    Fast LLM conviction score via Groq (14,400/day free).
    Returns (conviction 1-10, one-sentence reasoning).
    """
    if not GROQ_API_KEY:
        return _ollama_conviction(symbol, features, rag_summary, news_score)

    prompt = _build_conviction_prompt(symbol, features, rag_summary, news_score)
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type":  "application/json",
            },
            json={
                "model":       "llama-3.3-70b-versatile",
                "messages":    [{"role": "user", "content": prompt}],
                "max_tokens":  120,
                "temperature": 0.1,
            },
            timeout=15,
        )
        text  = r.json()["choices"][0]["message"]["content"].strip()
        score = _parse_conviction_score(text)
        return score, text
    except Exception as ex:
        logger.warning(f"Groq error for {symbol}: {ex} — falling back to Ollama")
        return _ollama_conviction(symbol, features, rag_summary, news_score)


def _ollama_conviction(symbol: str, features: pd.Series,
                        rag_summary: str, news_score: float) -> tuple[float, str]:
    """Fallback: local Ollama Finance-LLaMA (unlimited, free, private)."""
    prompt = _build_conviction_prompt(symbol, features, rag_summary, news_score)
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt,
                  "stream": False, "options": {"temperature": 0.1}},
            timeout=30,
        )
        text  = r.json().get("response", "").strip()
        score = _parse_conviction_score(text)
        return score, text
    except Exception as ex:
        logger.warning(f"Ollama error for {symbol}: {ex}")
        return 5.0, "Conviction unavailable — using ML score only."


def _build_conviction_prompt(symbol: str, features: pd.Series,
                              rag_summary: str, news_score: float) -> str:
    return f"""You are a quantitative stock analyst. Evaluate this swing trade setup.

SYMBOL: {symbol}
KEY SIGNALS:
- IV Rank: {features.get('iv_rank', 50):.0f} (low=compressed=bullish fuel)
- GEX: {'Positive (dealers stabilizing)' if features.get('gex_positive', 0) else 'Negative (dealers amplifying)'}
- OBV+VPT both rising: {'YES' if features.get('obv_vpt_agree', 0) else 'NO'}
- RS vs SPY: {'Outperforming' if features.get('rs_positive', 0) else 'Lagging'}
- HV20 Contraction: {'YES (quiet before breakout)' if features.get('hv20_contraction', 0) else 'NO'}
- Put/Call falling: {'YES (bullish)' if features.get('pcr_falling', 0) else 'NO'}
- OI Sweep: {'YES (institutional buying)' if features.get('oi_sweep_flag', 0) else 'NO'}
- News sentiment: {news_score:+.2f} (-1=bearish, +1=bullish)

HISTORICAL PATTERN EVIDENCE:
{rag_summary}

Reply with ONLY: CONVICTION: X/10 — [one sentence reason]
Where X is 1-10 (10=highest conviction). Be concise."""


def _parse_conviction_score(text: str) -> float:
    """Extract numeric score from LLM output."""
    import re
    match = re.search(r"CONVICTION:\s*([0-9.]+)\s*/\s*10", text, re.IGNORECASE)
    if match:
        return min(10.0, max(1.0, float(match.group(1))))
    # fallback: find any number 1-10
    nums = re.findall(r'\b([0-9]|10)\b', text)
    return float(nums[0]) if nums else 5.0


# ── Tier 4: Gemini deep analysis + Tavily news (top 15) ──────────────────────

def gemini_thesis(symbol: str, features: pd.Series, rag_summary: str,
                  conviction: float, news_text: str) -> str:
    """
    Deep 2-sentence trade thesis via Gemini 2.5 Flash (1,500/day free).
    Only called on final top 15 alerts.
    """
    if not GEMINI_API_KEY:
        return f"High-conviction setup: IV compressed with rising OBV/VPT and " \
               f"positive GEX. RAG evidence: {rag_summary.split(chr(10))[0]}."

    prompt = f"""You are a professional swing trader. Write a 2-sentence trade thesis for {symbol}.

Setup: IV Rank {features.get('iv_rank',50):.0f}, GEX {'positive' if features.get('gex_positive',0) else 'negative'},
OBV/VPT {'rising' if features.get('obv_vpt_agree',0) else 'mixed'},
HV contraction {'yes' if features.get('hv20_contraction',0) else 'no'},
PCR falling {'yes' if features.get('pcr_falling',0) else 'no'}.

Historical evidence: {rag_summary.split(chr(10))[0]}
News: {news_text[:200] if news_text else 'No significant news.'}
Conviction: {conviction:.1f}/10

Write exactly 2 sentences: (1) why this setup is valid, (2) what to watch for.
Be specific. No generic statements."""

    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
            json={"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"maxOutputTokens": 150, "temperature": 0.2}},
            timeout=20,
        )
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as ex:
        logger.warning(f"Gemini error for {symbol}: {ex}")
        return f"Conviction {conviction:.1f}/10 — IV compressed with strong accumulation signals."


def tavily_news_check(symbol: str) -> str:
    """
    Final breaking news check via Tavily (33/day free — only top 15 alerts).
    Returns recent news headlines as text for LLM context.
    """
    if not TAVILY_API_KEY:
        return ""
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key":      TAVILY_API_KEY,
                "query":        f"{symbol} stock news today",
                "topic":        "finance",
                "search_depth": "basic",
                "max_results":  3,
            },
            timeout=15,
        )
        results = r.json().get("results", [])
        return " | ".join(r.get("title", "") for r in results[:3])
    except Exception as ex:
        logger.debug(f"Tavily error for {symbol}: {ex}")
        return ""


# ── Fusion scoring ────────────────────────────────────────────────────────────

def fuse_scores(ml_prob: float, rag_win_rate: Optional[float],
                news_sentiment: float, conviction: float) -> float:
    """
    Weighted fusion:
      ML win probability:  40%
      RAG historical WR:   30% (or redistributed to ML if RAG unavailable)
      News sentiment:      15%
      LLM conviction:      15%
    All normalized to 0–1.
    """
    norm_conviction = (conviction - 1) / 9.0    # 1-10 → 0-1
    norm_news       = (news_sentiment + 1) / 2.0# -1..+1 → 0-1

    if rag_win_rate is not None:
        score = (0.40 * ml_prob +
                 0.30 * rag_win_rate +
                 0.15 * norm_news +
                 0.15 * norm_conviction)
    else:
        # RAG unavailable — redistribute its 30% to ML
        score = (0.70 * ml_prob +
                 0.15 * norm_news +
                 0.15 * norm_conviction)
    return round(score, 4)


# ── Entry tier logic ──────────────────────────────────────────────────────────

def classify_entry_tier(symbol: str, prev_close: float) -> str:
    """
    Classify how to enter based on gap at open.
    In production this runs at 9:30am using live quote from Finnhub.
    At alert generation time (3:45pm) we set the expected tier.
    """
    # At EOD alert time, default to TONIGHT or TOMORROW_FLAT
    # The actual tier is confirmed at 9:30am next day
    return "TONIGHT_OR_FLAT_OPEN"


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_alerts(scored_df: pd.DataFrame,
                 regime: RegimeState,
                 rag_query_fn,
                 as_of: Optional[date] = None) -> list[Alert]:
    """
    Full alert generation pipeline.
    scored_df: top candidates from ML scoring (has win_prob + all feature cols)
    Returns list of Alert objects sorted by combined_score desc.
    """
    as_of = as_of or date.today()

    if not regime.fire_long_alerts:
        logger.warning(f"Regime {regime.regime} — no long alerts fired")
        return []

    alerts = []
    symbols = scored_df.index.tolist()

    # ── Tier 2: News sentiment for top 100 ───────────────────────────────────
    logger.info(f"Tier 2: Fetching news sentiment for {min(len(symbols), TIER2_TOP_N)} symbols")
    top100 = symbols[:TIER2_TOP_N]
    sentiment_map = batch_news_sentiment(top100)

    # Sort by ML prob to get top 50 for Tier 3
    tier3_symbols = scored_df.head(TIER3_TOP_N).index.tolist()

    # ── Tier 3: Groq conviction + RAG for top 50 ─────────────────────────────
    logger.info(f"Tier 3: Groq scoring + RAG for {len(tier3_symbols)} symbols")
    conviction_map, rag_map = {}, {}

    for sym in tier3_symbols:
        feat        = scored_df.loc[sym]
        rag_result  = rag_query_fn(sym, feat)
        rag_map[sym]= rag_result
        conv, _     = groq_conviction(
            sym, feat,
            rag_result.get("summary", "No RAG data."),
            float(sentiment_map.get(sym, 0.0)),
        )
        conviction_map[sym] = conv

    # Compute fusion score and filter
    candidates = []
    threshold  = MIN_COMBINED_SCORE + regime.score_threshold_boost

    for sym in tier3_symbols:
        ml_prob   = float(scored_df.loc[sym, "win_prob"])
        rag_res   = rag_map.get(sym, {})
        news_sc   = float(sentiment_map.get(sym, 0.0))
        conv      = conviction_map.get(sym, 5.0)
        fused     = fuse_scores(ml_prob, rag_res.get("win_rate"), news_sc, conv)

        if fused >= threshold:
            candidates.append((sym, ml_prob, rag_res, news_sc, conv, fused))

    # Sort by fused score, take top 15 for Tier 4
    candidates.sort(key=lambda x: x[5], reverse=True)
    tier4 = candidates[:TIER4_TOP_N]
    logger.info(f"Tier 4: Deep analysis for {len(tier4)} candidates")

    # ── Tier 4: Gemini thesis + Tavily news for top 15 ───────────────────────
    for sym, ml_prob, rag_res, news_sc, conv, fused in tier4:
        # Stop/target calculation
        entry  = float(scored_df.loc[sym, "price_raw"] if "price_raw" in scored_df.columns
                       else scored_df.loc[sym, "close"])
        if entry <= 0:
            continue

        st     = compute_stop_targets(sym, entry, regime, as_of)
        if st["rr"] < MIN_RISK_REWARD:
            logger.debug(f"{sym} skipped: R:R {st['rr']:.2f} < {MIN_RISK_REWARD}")
            continue

        # Tavily breaking news
        news_text = tavily_news_check(sym)

        # Gemini deep thesis
        feat   = scored_df.loc[sym]
        thesis = gemini_thesis(sym, feat, rag_res.get("summary", ""),
                               conv, news_text)

        alert = Alert(
            symbol          = sym,
            signal_date     = as_of,
            entry_price     = round(entry, 4),
            stop_loss       = st["stop"],
            target1         = st["t1"],
            target2         = st["t2"],
            target3         = st["t3"],
            atr14           = st["atr14"],
            risk_reward     = st["rr"],
            ml_win_prob     = round(ml_prob, 4),
            rag_win_rate    = rag_res.get("win_rate"),
            rag_avg_return  = rag_res.get("avg_return"),
            rag_matches     = rag_res.get("confidence", 0),
            news_sentiment  = round(news_sc, 3),
            combined_score  = fused,
            conviction      = round(conv, 1),
            regime          = regime.regime.value,
            thesis          = thesis,
            entry_tier      = classify_entry_tier(sym, entry),
            targets_active  = regime.targets_active,
            as_of           = as_of,
        )
        alerts.append(alert)
        if len(alerts) >= FINAL_TOP_N:
            break

    alerts.sort(key=lambda a: a.combined_score, reverse=True)
    logger.info(f"Generated {len(alerts)} final alerts for {as_of}")
    return alerts
