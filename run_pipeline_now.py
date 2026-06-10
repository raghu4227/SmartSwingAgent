"""Run today's pipeline and print results."""
from backend.engine.pipeline import run_pipeline

print("Running pipeline for today...", flush=True)
result = run_pipeline()

alerts = result.get("alerts", [])
bear   = result.get("bear_alerts", [])
regime = result.get("regime", "")
stale  = result.get("stale", False)

print(f"Regime: {regime}  |  Stale: {stale}")
print(f"LONG alerts: {len(alerts)}  |  SHORT alerts: {len(bear)}")
print()
for a in alerts:
    rag = f"{a['rag_win_rate']:.0%}" if a.get("rag_win_rate") else "NULL"
    print(f"  LONG  {a['symbol']:6s}  entry={a['entry_price']:.2f}  score={a['combined_score']:.3f}  rag={rag}  stars={a.get('stars',0)}")
for a in bear:
    rag = f"{a['rag_win_rate']:.0%}" if a.get("rag_win_rate") else "NULL"
    print(f"  SHORT {a['symbol']:6s}  entry={a['entry_price']:.2f}  score={a['combined_score']:.3f}  rag={rag}")
