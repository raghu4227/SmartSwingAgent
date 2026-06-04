"""
SmartSwingAgent — Central Configuration
All constants, connection strings, API keys, and thresholds in one place.
"""

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).resolve().parents[2]
DATA_DIR        = ROOT_DIR / "data"
CHROMA_DIR      = DATA_DIR / "chroma_db"
MODELS_DIR      = DATA_DIR / "ml_models"
LOGS_DIR        = ROOT_DIR / "logs"

for d in [CHROMA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── SQL Server ────────────────────────────────────────────────────────────────
SQL_SERVER   = os.getenv("SQL_SERVER",   "DESKTOP-5E7KI9I")
SQL_DATABASE = os.getenv("SQL_DATABASE", "Options")
SQL_CONN_STR = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SQL_SERVER};"
    f"DATABASE={SQL_DATABASE};"
    "Trusted_Connection=yes;"
    "TrustServerCertificate=yes;"
)

# ── API Keys (set via .env or environment) ────────────────────────────────────
FINNHUB_API_KEY  = os.getenv("FINNHUB_API_KEY",  "")   # finnhub.io — free, 60/min
GROQ_API_KEY     = os.getenv("GROQ_API_KEY",     "")   # groq.com   — free, 14,400/day
GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY",   "")   # Google AI  — free, 1,500/day
TAVILY_API_KEY   = os.getenv("TAVILY_API_KEY",   "")   # tavily.com — free, 1,000/month

# ── Ollama (local, unlimited) ─────────────────────────────────────────────────
OLLAMA_BASE_URL  = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL",    "finance-llama3:latest")

# ── Universe filters ──────────────────────────────────────────────────────────
MIN_STOCK_PRICE    = 10.0     # skip penny stocks
MIN_AVG_VOLUME     = 500_000  # minimum avg daily volume
MAX_SYMBOLS        = 500      # total universe cap
PRICE_HISTORY_DAYS = 60       # days of history required before scoring

# ── Scoring thresholds ────────────────────────────────────────────────────────
MIN_ML_WIN_PROB    = 0.60     # LightGBM minimum win probability to pass
MIN_RAG_WIN_RATE   = 0.55     # RAG historical pattern minimum win rate
MIN_RISK_REWARD    = 2.0      # minimum R:R ratio
MIN_COMBINED_SCORE = 0.65     # weighted fusion score minimum

# ── ATR-based stop/target multipliers ────────────────────────────────────────
STOP_ATR_MULT   = 1.5   # stop = entry - (ATR14 × 1.5)
TARGET1_ATR_MULT = 2.0  # T1   = entry + (ATR14 × 2.0)  — 33% exit
TARGET2_ATR_MULT = 3.5  # T2   = entry + (ATR14 × 3.5)  — 33% exit
TARGET3_ATR_MULT = 5.5  # T3   = entry + (ATR14 × 5.5)  — 34% exit

# ── Swing trade hold window ───────────────────────────────────────────────────
HOLD_DAYS_MAX   = 10    # time-stop: exit after 10 trading days regardless

# ── Tiered entry gap rules ────────────────────────────────────────────────────
GAP_FLAT_MAX    = 0.005  # ≤0.5%  → enter at market open
GAP_SMALL_MAX   = 0.020  # 0.5–2% → wait 15-min candle confirm
# >2% gap         → skip trade entirely

# ── Regime detection thresholds ──────────────────────────────────────────────
VIX_LOW          = 20   # below = calm market
VIX_HIGH         = 25   # above = halt all long alerts
ADX_TRENDING     = 25   # above = trending (momentum valid)
ADX_CHOPPY       = 20   # below = choppy (reduce position)

# ── Alert tiers (how many stocks per stage) ──────────────────────────────────
TIER2_TOP_N  = 100   # Finnhub news sentiment
TIER3_TOP_N  = 50    # Groq conviction scoring
TIER4_TOP_N  = 15    # Gemini deep analysis + Tavily news
FINAL_TOP_N  = 10    # published alerts to dashboard

# ── RAG settings ─────────────────────────────────────────────────────────────
RAG_TOP_K           = 10    # retrieve 10 most similar historical patterns
RAG_MIN_MATCHES     = 5     # skip alert if fewer than 5 similar patterns found
EMBED_MODEL         = "all-MiniLM-L6-v2"  # local sentence-transformer model
CHROMA_COLLECTION   = "swing_patterns"

# ── Scheduler windows (24h format, ET) ───────────────────────────────────────
PREMARKET_RUN_HOUR    = 6   # 6:00am ET — overnight news fetch
EOD_RUN_HOUR          = 15  # 3:45pm ET — main signal pipeline
EOD_RUN_MINUTE        = 45
AFTERMARKET_RUN_HOUR  = 16  # 4:30pm ET — deep analysis + Tavily
BACKFILL_RUN_HOUR     = 21  # 9:00pm ET — re-embed + ML retrain
