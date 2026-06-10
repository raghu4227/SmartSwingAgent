/**
 * MyTrades — active trade tracker with discipline reminders.
 * Reads from useActiveTrades localStorage state.
 */
export default function MyTrades({ trades, openTrades, markT1Hit, markStopped, closeTrade, removeTrade }) {
  if (openTrades.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-48 text-center text-gray-500">
        <div className="text-4xl mb-3">📭</div>
        <p className="font-semibold text-gray-300">No open trades</p>
        <p className="text-sm mt-1">Go to Today's Picks and add trades to track here.</p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <h2 className="font-bold text-xl">
        📊 My Open Trades
        <span className="ml-2 text-sm font-normal text-gray-400">({openTrades.length})</span>
      </h2>

      {openTrades.map((trade) => (
        <TradeCard
          key={trade.id}
          trade={trade}
          onT1Hit={() => markT1Hit(trade.id)}
          onStopped={() => markStopped(trade.id)}
          onClose={() => closeTrade(trade.id)}
          onRemove={() => removeTrade(trade.id)}
        />
      ))}
    </div>
  );
}

function TradeCard({ trade, onT1Hit, onStopped, onClose, onRemove }) {
  const { symbol, entryPrice, shares, stopPrice, t1, t2, t3, entryDate, status, partialExited } = trade;

  const stopDist    = entryPrice - stopPrice;
  const t1Pct       = t1 ? ((t1 - entryPrice) / entryPrice * 100).toFixed(1) : null;
  const stopPct     = ((stopPrice - entryPrice) / entryPrice * 100).toFixed(1);
  const stopWarning = stopDist > 0 && stopDist < 0.015 * entryPrice; // within 1.5% of stop

  // Progress bar geometry
  const low  = stopPrice * 0.995;
  const high = (t3 ?? t2 ?? t1 ?? entryPrice * 1.1) * 1.005;
  const span = high - low;
  const pct  = (v) => Math.max(0, Math.min(100, ((v - low) / span) * 100));

  return (
    <div className={`bg-panel border rounded-xl overflow-hidden transition-colors
      ${status === "t1_hit" ? "border-bull/60" : stopWarning ? "border-warn/60" : "border-border"}`}>

      {/* Header */}
      <div className="px-4 py-3 flex items-center justify-between border-b border-border">
        <div>
          <span className="font-bold text-lg text-white">{symbol}</span>
          <span className="ml-2 text-xs text-gray-400">
            Entered ${entryPrice?.toFixed(2)} on {entryDate}
          </span>
          {partialExited && (
            <span className="ml-2 text-xs bg-bull/20 text-bull px-1.5 py-0.5 rounded">
              40% exited at T1
            </span>
          )}
        </div>
        <div className="text-sm text-gray-400">
          {shares} shares
        </div>
      </div>

      {/* Progress bar */}
      <div className="px-4 py-3 border-b border-border">
        <div className="relative h-3 bg-surface rounded-full">
          <div className="absolute h-full bg-gradient-to-r from-bear/40 via-warn/30 to-bull/60 rounded-full w-full" />
          <div className="absolute top-[-3px] h-5 w-0.5 bg-bear rounded" style={{ left: `${pct(stopPrice)}%` }} />
          <div className="absolute top-[-3px] h-5 w-0.5 bg-white rounded" style={{ left: `${pct(entryPrice)}%` }} />
          {[t1, t2, t3].filter(Boolean).map((g, i) => (
            <div key={i} className="absolute top-[-3px] h-5 w-0.5 bg-accent rounded" style={{ left: `${pct(g)}%` }} />
          ))}
        </div>
        <div className="flex justify-between text-xs text-gray-500 mt-1">
          <span className="text-bear">STOP ${stopPrice?.toFixed(2)}</span>
          <span>ENTRY ${entryPrice?.toFixed(2)}</span>
          {t1 && <span className="text-accent">G1 ${t1?.toFixed(2)}</span>}
          {t2 && <span className="text-accent">G2 ${t2?.toFixed(2)}</span>}
          {t3 && <span className="text-accent">G3 ${t3?.toFixed(2)}</span>}
        </div>
      </div>

      {/* Stop reminder */}
      <div className={`px-4 py-2 text-sm border-b border-border
        ${stopWarning ? "bg-warn/10 text-warn" : "text-gray-400"}`}>
        {stopWarning
          ? `⚠️ Getting closer to your stop. Stay calm.`
          : `🛑 If it drops to $${stopPrice?.toFixed(2)} → GET OUT. No exceptions.`}
      </div>

      {/* Actions */}
      <div className="px-4 py-3 flex flex-wrap gap-2">
        {!partialExited && t1 && (
          <button onClick={onT1Hit}
            className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-bull/20 text-bull border border-bull/40 hover:bg-bull/30">
            ✅ HIT GOAL 1 — Take 40%
          </button>
        )}
        <button onClick={onStopped}
          className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-bear/20 text-bear border border-bear/40 hover:bg-bear/30">
          ❌ STOPPED OUT — Close All
        </button>
        <button onClick={onClose}
          className="px-3 py-1.5 text-xs font-semibold rounded-lg border border-border text-gray-400 hover:text-white hover:border-gray-400">
          📤 Close Manually
        </button>
        <button onClick={onRemove}
          className="px-3 py-1.5 text-xs rounded-lg text-gray-600 hover:text-gray-400 ml-auto">
          ✕ Remove
        </button>
      </div>
    </div>
  );
}
