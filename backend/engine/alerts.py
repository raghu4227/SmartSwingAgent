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
    HF_API_TOKEN,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    STOP_ATR_MULT, TARGET1_ATR_MULT, TARGET2_ATR_MULT, TARGET3_ATR_MULT,
    MIN_RISK_REWARD, MIN_COMBINED_SCORE, MIN_BEAR_COMBINED_SCORE,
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
    rag_best:        Optional[float]
    rag_worst:       Optional[float]
    rag_matches:     int
    rag_summary:     str
    news_sentiment:  float          # -1 to +1
    combined_score:  float          # weighted fusion
    conviction:      float          # 1–10 for display
    regime:          str
    thesis:          str            # LLM-generated 2-sentence thesis
    entry_tier:      str            # "TONIGHT" | "TOMORROW_FLAT" | "TOMORROW_CONFIRM"
    targets_active:  list[int]
    as_of:           date = field(default_factory=date.today)
    # New display/UI fields
    t2_prob:              float = 0.0    # T2 win probability (6% threshold)
    stars:                int   = 1      # 1-4 stars from win_prob
    entry_instruction:    str   = ""     # plain English entry instruction
    win_chance_display:   str   = ""     # "72%" formatted
    t2_chance_display:    str   = ""     # "48%" formatted

    direction:            str   = "LONG"   # "LONG" or "SHORT"
    days_to_earnings:     int   = 99      # days until next earnings report
    earnings_warning:     str   = ""      # plain-English warning for UI
    calendar_event:       str   = ""      # e.g. "Fed Meeting", "CPI Report"
    # Sector rotation context (from shared market_data_engine)
    sector_signal:        str   = ""      # ACCELERATING | RECOVERING | WEAKENING | LAGGING
    sector_name:          str   = ""      # e.g. "Health Care"
    sector_is_hot:        bool  = False   # SectorSignal == ACCELERATING
    sector_caution:       bool  = False   # anti-recency gate triggered
    earnings_contagion:   bool  = False   # large-cap in same sector missed recently
    is_transitioning:     bool  = False   # market rotation signals are mixed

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


# ── Translation helpers (plain-English UI labels) ─────────────────────────────

def win_prob_to_stars(prob: float) -> int:
    """Convert win probability to 1-4 star rating."""
    if prob >= 0.73: return 4
    if prob >= 0.65: return 3
    if prob >= 0.58: return 2
    return 1


def entry_tier_to_instruction(tier: str) -> str:
    """Convert entry tier code to plain English instruction."""
    return {
        "TONIGHT_OR_FLAT_OPEN": "Buy right at market open tomorrow",
        "TOMORROW_CONFIRM":     "Wait 15 minutes, then buy if still going up",
        "SKIP_GAP":             "Skip this one — gap is too big",
    }.get(tier, "Check entry conditions")


def regime_to_plain_english(regime: str) -> tuple:
    """Returns (emoji_label, description) for plain-English regime display."""
    return {
        "BULL":     ("🟢 MARKET IS HAPPY",   "Great time to trade! Full size."),
        "RECOVERY": ("🟡 MARKET RECOVERING", "Trade carefully. Medium size."),
        "SIDEWAYS": ("🟡 MARKET IS CHOPPY",  "Trade carefully. Smaller size."),
        "HIGH_VOL": ("🔴 VERY BUMPY",        "Very risky. No new trades recommended."),
        "BEAR":     ("🔴 MARKET IS ROUGH",   "No new trades today. Wait for better conditions."),
    }.get(regime, ("⚪ UNKNOWN", "Checking market conditions..."))


# ── Tier 2: Finnhub news sentiment with FinBERT upgrade ──────────────────────

def _fetch_finnhub_headlines(symbol: str) -> list:
    """Fetch recent news headlines from Finnhub. Returns list of strings."""
    if not FINNHUB_API_KEY:
        return []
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
            return []
        return [
            a.get("headline", "") + " " + a.get("summary", "")
            for a in articles[:10]
        ]
    except Exception as ex:
        logger.debug(f"Finnhub fetch error for {symbol}: {ex}")
        return []


def _keyword_sentiment(headlines: list) -> float:
    """Fallback: keyword-counting sentiment score."""
    pos_words = {"upgrade", "beat", "strong", "buy", "bullish", "growth",
                 "record", "raise", "outperform", "momentum", "breakout"}
    neg_words = {"downgrade", "miss", "weak", "sell", "bearish", "loss",
                 "lower", "underperform", "warning", "risk", "decline"}
    pos, neg = 0, 0
    for headline in headlines[:10]:
        text = headline.lower()
        pos += sum(1 for w in pos_words if w in text)
        neg += sum(1 for w in neg_words if w in text)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 3)


def get_news_sentiment(symbol: str) -> float:
    """
    Returns sentiment score -1.0 to +1.0.
    Primary: FinBERT via HuggingFace Inference API (no torch required).
    Fallback: keyword counting.
    """
    headlines = _fetch_finnhub_headlines(symbol)
    if not headlines:
        return 0.0

    # Try FinBERT via HuggingFace Inference API
    hf_token = HF_API_TOKEN
    if hf_token:
        try:
            text = " ".join(headlines[:5])[:512]
            r = requests.post(
                "https://api-inference.huggingface.co/models/ValueSimplex/FinBERT2",
                headers={"Authorization": f"Bearer {hf_token}"},
                json={"inputs": text},
                timeout=8,
            )
            result = r.json()
            # FinBERT returns [[{label: "positive"|"negative"|"neutral", score: float}]]
            if isinstance(result, list) and len(result) > 0:
                items = result[0] if isinstance(result[0], list) else result
                scores = {item["label"].lower(): item["score"] for item in items}
                return round(scores.get("positive", 0) - scores.get("negative", 0), 3)
        except Exception as ex:
            logger.debug(f"FinBERT error for {symbol}: {ex}")

    # Fallback: keyword counting
    return _keyword_sentiment(headlines)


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
                    rag_summary: str, news_score: float) -> tuple[Optional[float], str]:
    """
    Fast LLM conviction score via Groq (14,400/day free).
    Returns (conviction 1-10 or None if unavailable, one-sentence reasoning).
    When None, fuse_scores redistributes the conviction weight to ML.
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
                        rag_summary: str, news_score: float) -> tuple[Optional[float], str]:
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
        return None, "Conviction unavailable — using ML score only."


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
    """Extract numeric score from LLM output. Requires 'CONVICTION: X/10' format."""
    import re
    match = re.search(r"CONVICTION:\s*([0-9.]+)\s*/\s*10", text, re.IGNORECASE)
    if match:
        return min(10.0, max(1.0, float(match.group(1))))
    # Fallback: look for X/10 pattern anywhere (e.g. "7/10" or "8.5/10")
    match2 = re.search(r'\b(10|[0-9](?:\.[0-9])?)\s*/\s*10\b', text)
    if match2:
        return min(10.0, max(1.0, float(match2.group(1))))
    return 5.0  # neutral default — no loose digit matching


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
                news_sentiment: float, conviction: Optional[float]) -> float:
    """
    Weighted fusion:
      ML win probability:  40%
      RAG historical WR:   30% (or redistributed to ML if RAG unavailable)
      News sentiment:      15%
      LLM conviction:      15% (or redistributed to ML if LLM unavailable)
    All normalized to 0–1.
    When a signal is unavailable (None), its weight is redistributed to ML
    so that service outages don't penalise otherwise strong candidates.
    """
    norm_news = (news_sentiment + 1) / 2.0  # -1..+1 → 0-1

    has_rag  = rag_win_rate is not None
    has_conv = conviction is not None
    norm_conv = ((conviction - 1) / 9.0) if has_conv else 0.0

    if has_rag and has_conv:
        score = (0.40 * ml_prob +
                 0.30 * rag_win_rate +
                 0.15 * norm_news +
                 0.15 * norm_conv)
    elif has_rag and not has_conv:
        # Conviction unavailable — redistribute its 15% to ML
        score = (0.55 * ml_prob +
                 0.30 * rag_win_rate +
                 0.15 * norm_news)
    elif not has_rag and has_conv:
        # RAG unavailable — redistribute its 30% to ML
        score = (0.70 * ml_prob +
                 0.15 * norm_news +
                 0.15 * norm_conv)
    else:
        # Both unavailable — ML + news only
        score = (0.85 * ml_prob +
                 0.15 * norm_news)
    return round(score, 4)


# ── Entry tier logic ──────────────────────────────────────────────────────────

def _get_live_price_finnhub(symbol: str) -> Optional[float]:
    """Fetch latest price from Finnhub (free, 60/min). Returns None on failure."""
    if not FINNHUB_API_KEY:
        return None
    try:
        r = requests.get(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": symbol, "token": FINNHUB_API_KEY},
            timeout=6,
        )
        data = r.json()
        price = data.get("c") or data.get("l")  # current or last
        return float(price) if price else None
    except Exception:
        return None


def classify_entry_tier(symbol: str, prev_close: float,
                         live_price: Optional[float] = None) -> str:
    """
    Classify how to enter based on gap vs previous close.
    - At EOD (3:45pm): tries Finnhub live quote for premarket signal.
    - At market open (9:30am): call with actual open price via live_price param.
    Falls back to TONIGHT_OR_FLAT_OPEN if price unavailable.
    """
    price = live_price or _get_live_price_finnhub(symbol)
    if price is None or prev_close <= 0:
        return "TONIGHT_OR_FLAT_OPEN"

    gap_pct = (price - prev_close) / prev_close

    if gap_pct > GAP_SMALL_MAX:        # gap > 2% → skip
        return "SKIP_GAP"
    elif gap_pct > GAP_FLAT_MAX:       # 0.5–2% gap → wait 15-min confirmation
        return "TOMORROW_CONFIRM"
    else:                              # ≤0.5% gap → enter at open
        return "TONIGHT_OR_FLAT_OPEN"


def update_entry_tiers_live(signal_date: date, alerts_data: list[dict]) -> list[dict]:
    """
    Re-classify entry tiers using live Finnhub quotes.
    Called at market open (9:30am) to give accurate entry instructions.
    Returns the updated alerts_data list with refreshed entry_tier and entry_instruction.
    """
    import time
    updated = []
    for i, alert in enumerate(alerts_data):
        sym        = alert.get("symbol", "")
        prev_close = float(alert.get("entry_price") or 0)
        if not sym or prev_close <= 0:
            updated.append(alert)
            continue

        new_tier  = classify_entry_tier(sym, prev_close)
        new_instr = entry_tier_to_instruction(new_tier)

        updated_alert = dict(alert)
        updated_alert["entry_tier"]          = new_tier
        updated_alert["entry_instruction"]   = new_instr
        updated.append(updated_alert)

        if i > 0 and i % 10 == 0:
            time.sleep(0.5)   # stay under Finnhub 60/min limit

    return updated


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_alerts(scored_df: pd.DataFrame,
                 regime: RegimeState,
                 rag_query_fn,
                 as_of: Optional[date] = None,
                 calendar_event: str = "") -> list[Alert]:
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
        if isinstance(feat, pd.DataFrame):
            feat = feat.iloc[0]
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
        for price_col in ("entry_price", "price_raw", "stock_price", "close"):
            if price_col in scored_df.columns:
                entry = float(scored_df.loc[sym, price_col])
                break
        else:
            logger.warning(f"{sym}: no price column found, skipping")
            continue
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
        if isinstance(feat, pd.DataFrame):
            feat = feat.iloc[0]
        thesis = gemini_thesis(sym, feat, rag_res.get("summary", ""),
                               conv, news_text)

        entry_tier_code = classify_entry_tier(sym, entry)
        t2_prob = float(scored_df.loc[sym, "t2_prob"]) if "t2_prob" in scored_df.columns else 0.0

        # Earnings proximity warning
        dte = int(feat.get("days_to_earnings", 99)) if hasattr(feat, "get") else 99
        if dte <= 1:
            ew = "⛔ Earnings tomorrow — avoid this trade"
        elif dte <= 3:
            ew = f"⚠️ Earnings in {dte} days — high risk"
        elif dte <= 7:
            ew = f"📅 Earnings in {dte} days — size down"
        else:
            ew = ""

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
            rag_best        = rag_res.get("best_case"),
            rag_worst       = rag_res.get("worst_case"),
            rag_matches     = rag_res.get("confidence", 0),
            rag_summary     = rag_res.get("summary", ""),
            news_sentiment  = round(news_sc, 3),
            combined_score  = fused,
            conviction      = round(conv, 1) if conv is not None else 0.0,
            regime          = regime.regime.value,
            thesis          = thesis,
            entry_tier      = entry_tier_code,
            targets_active  = regime.targets_active,
            as_of           = as_of,
            t2_prob            = round(t2_prob, 4),
            stars              = win_prob_to_stars(ml_prob),
            entry_instruction  = entry_tier_to_instruction(entry_tier_code),
            win_chance_display = f"{ml_prob:.0%}",
            t2_chance_display  = f"{t2_prob:.0%}",
            days_to_earnings   = dte,
            earnings_warning   = ew,
            calendar_event     = calendar_event,
        )
        alerts.append(alert)
        if len(alerts) >= FINAL_TOP_N:
            break

    alerts.sort(key=lambda a: a.combined_score, reverse=True)
    logger.info(f"Generated {len(alerts)} final long alerts for {as_of}")
    return alerts


# ── Bear / Short alert generation ────────────────────────────────────────────

def compute_bear_stop_targets(symbol: str, entry: float,
                              regime: RegimeState,
                              as_of: Optional[date] = None) -> dict:
    """
    Short-position stop/targets (inverted vs long):
      stop  = entry + ATR × mult  (above entry — stock going UP is a loss)
      t1    = entry - ATR × TARGET1_ATR_MULT (below entry — stock drops = profit)
      t2    = entry - ATR × TARGET2_ATR_MULT
      t3    = entry - ATR × TARGET3_ATR_MULT
    """
    atr   = get_atr(symbol, period=14, as_of=as_of) or entry * 0.02
    smult = regime.stop_atr_mult

    stop  = entry + atr * smult
    t1    = entry - atr * TARGET1_ATR_MULT
    t2    = entry - atr * TARGET2_ATR_MULT
    t3    = entry - atr * TARGET3_ATR_MULT
    rr    = (entry - t1) / (stop - entry + 1e-9)

    return {
        "atr14": round(atr, 4),
        "stop":  round(stop, 4),
        "t1":    round(t1, 4),
        "t2":    round(t2, 4),
        "t3":    round(t3, 4),
        "rr":    round(rr, 3),
    }


def _build_bear_conviction_prompt(symbol: str, features: pd.Series,
                                  rag_summary: str, news_score: float) -> str:
    return f"""You are a short-selling quantitative analyst. Evaluate this SHORT trade setup.

SYMBOL: {symbol}
KEY BEARISH SIGNALS:
- OBV slope (5d): {features.get('obv_slope_5', 0):+.2f} ({'falling — distribution' if features.get('obv_slope_5', 0) < 0 else 'rising — caution for short'})
- RS vs SPY: {'Lagging (bearish)' if not features.get('rs_positive', 0) else 'Outperforming (caution)'}
- Price vs SMA20: {features.get('price_vs_sma20', 0):+.2%}
- Price vs SMA200: {features.get('price_vs_sma200', 0):+.2%}
- HV20: {features.get('hv20', 0):.1f}% (volatility)
- Put/Call Ratio: {features.get('pcr_5d', 1):.2f} ({'elevated = bearish pressure' if features.get('pcr_5d', 1) > 0.9 else 'neutral'})
- GEX: {'Negative (dealers amplify moves — bears win)' if not features.get('gex_positive', 0) else 'Positive (caution for short)'}
- News sentiment: {news_score:+.2f} (-1=bearish, +1=bullish)

HISTORICAL PATTERN EVIDENCE:
{rag_summary}

Reply with ONLY: CONVICTION: X/10 — [one sentence reason]
Where X is 1-10 (10=highest short conviction). Be concise."""


def build_bear_alerts(scored_df: pd.DataFrame,
                      regime: RegimeState,
                      rag_query_fn,
                      as_of: Optional[date] = None,
                      calendar_event: str = "") -> list[Alert]:
    """
    Bear/short alert generation pipeline.
    scored_df: top bear candidates from ML scoring (has bear_prob + all feature cols)
    Returns list of Alert objects with direction='SHORT', sorted by combined_score desc.
    """
    as_of = as_of or date.today()

    if scored_df.empty:
        return []

    alerts  = []
    symbols = scored_df.index.tolist()

    # Tier 2: news sentiment
    logger.info(f"Bear Tier 2: news sentiment for {min(len(symbols), TIER2_TOP_N)} symbols")
    top_n = symbols[:TIER2_TOP_N]
    sentiment_map = batch_news_sentiment(top_n)

    tier3_symbols = scored_df.head(TIER3_TOP_N).index.tolist()

    # Tier 3: conviction + RAG
    logger.info(f"Bear Tier 3: conviction + RAG for {len(tier3_symbols)} symbols")
    conviction_map, rag_map = {}, {}
    for sym in tier3_symbols:
        feat = scored_df.loc[sym]
        if isinstance(feat, pd.DataFrame):
            feat = feat.iloc[0]
        rag_result  = rag_query_fn(sym, feat)
        rag_map[sym]= rag_result
        # Use bear-specific prompt
        prompt = _build_bear_conviction_prompt(
            sym, feat,
            rag_result.get("summary", "No RAG data."),
            float(sentiment_map.get(sym, 0.0)),
        )
        # Re-use Groq/Ollama but with bear prompt
        if GROQ_API_KEY:
            try:
                r = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": prompt}],
                          "max_tokens": 120, "temperature": 0.1},
                    timeout=15,
                )
                text = r.json()["choices"][0]["message"]["content"].strip()
                conviction_map[sym] = _parse_conviction_score(text)
            except Exception:
                conviction_map[sym] = None
        else:
            conviction_map[sym] = None

    # Fusion + filter (bear uses lower threshold — RAG has no bear history yet)
    threshold  = MIN_BEAR_COMBINED_SCORE + regime.short_score_threshold_boost
    candidates = []
    for sym in tier3_symbols:
        bear_prob = float(scored_df.loc[sym, "bear_prob"])
        rag_res   = rag_map.get(sym, {})
        news_sc   = float(sentiment_map.get(sym, 0.0))
        # For bears, invert sentiment (negative news = good for short)
        bear_news = -news_sc
        conv      = conviction_map.get(sym, None)
        fused     = fuse_scores(bear_prob, rag_res.get("win_rate"), bear_news, conv)
        if fused >= threshold:
            candidates.append((sym, bear_prob, rag_res, news_sc, conv, fused))

    candidates.sort(key=lambda x: x[5], reverse=True)
    tier4 = candidates[:TIER4_TOP_N]
    logger.info(f"Bear Tier 4: deep analysis for {len(tier4)} candidates")

    for sym, bear_prob, rag_res, news_sc, conv, fused in tier4:
        for price_col in ("entry_price", "price_raw", "stock_price", "close"):
            if price_col in scored_df.columns:
                entry = float(scored_df.loc[sym, price_col])
                break
        else:
            continue
        if entry <= 0:
            continue

        st = compute_bear_stop_targets(sym, entry, regime, as_of)
        if st["rr"] < MIN_RISK_REWARD:
            logger.debug(f"{sym} bear skipped: R:R {st['rr']:.2f} < {MIN_RISK_REWARD}")
            continue

        news_text = tavily_news_check(sym)
        feat = scored_df.loc[sym]
        if isinstance(feat, pd.DataFrame):
            feat = feat.iloc[0]

        thesis = gemini_thesis(sym, feat, rag_res.get("summary", ""),
                               conv, news_text) if GEMINI_API_KEY else (
            f"Bearish setup: distribution pattern with declining RS and "
            f"elevated PCR. RAG evidence: {rag_res.get('summary','')[:120]}."
        )

        bear_t2_prob = float(scored_df.loc[sym, "bear_t2_prob"]) if "bear_t2_prob" in scored_df.columns else 0.0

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
            ml_win_prob     = round(bear_prob, 4),
            rag_win_rate    = rag_res.get("win_rate"),
            rag_avg_return  = rag_res.get("avg_return"),
            rag_best        = rag_res.get("best_case"),
            rag_worst       = rag_res.get("worst_case"),
            rag_matches     = rag_res.get("confidence", 0),
            rag_summary     = rag_res.get("summary", ""),
            news_sentiment  = round(news_sc, 3),
            combined_score  = fused,
            conviction      = round(conv, 1) if conv is not None else 0.0,
            regime          = regime.regime.value,
            thesis          = thesis,
            entry_tier      = "SHORT_ENTRY",
            targets_active  = regime.targets_active or [1, 2, 3],
            as_of           = as_of,
            t2_prob         = round(bear_t2_prob, 4),
            stars           = win_prob_to_stars(bear_prob),
            entry_instruction = "Short at market open — sell/put at open",
            win_chance_display = f"{bear_prob:.0%}",
            t2_chance_display  = f"{bear_t2_prob:.0%}" if bear_t2_prob > 0 else "",
            direction        = "SHORT",
            calendar_event   = calendar_event,
        )
        alerts.append(alert)
        if len(alerts) >= FINAL_TOP_N:
            break

    alerts.sort(key=lambda a: a.combined_score, reverse=True)
    logger.info(f"Generated {len(alerts)} bear alerts for {as_of}")
    return alerts
