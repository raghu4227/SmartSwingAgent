/**
 * SectorWeather — horizontal strip showing how each market sector is doing.
 * Plain-English labels so anyone can understand at a glance.
 */

const SIGNAL_DISPLAY = {
  "ACCELERATING": { label: "🔥 ON FIRE",        color: "text-bull",    bg: "bg-bull/10 border-bull/30"  },
  "RECOVERING":   { label: "✅ PICKING UP",      color: "text-green-400", bg: "bg-green-400/10 border-green-400/30" },
  "WEAKENING":    { label: "❄️ COOLING DOWN",    color: "text-warn",    bg: "bg-warn/10 border-warn/30"  },
  "LAGGING":      { label: "⬇️ FALLING BEHIND",  color: "text-bear",    bg: "bg-bear/10 border-bear/30"  },
};

const FALLBACK_DISPLAY = { label: "— No Data", color: "text-gray-500", bg: "bg-panel border-border" };

export default function SectorWeather({ sectors, isTransitioning, isValueRotating, onRefresh, refreshing }) {
  if (!sectors || sectors.length === 0) return null;

  return (
    <div className="space-y-2">
      {/* Transition warning */}
      {isTransitioning && (
        <div className="bg-warn/10 border border-warn/30 rounded-xl px-4 py-2.5 text-xs text-warn flex items-center gap-2">
          ⚠️ <span><strong>Market is CHANGING</strong> — signals are mixed. Using smaller trade sizes today.</span>
        </div>
      )}
      {isValueRotating && !isTransitioning && (
        <div className="bg-yellow-500/10 border border-yellow-500/30 rounded-xl px-4 py-2.5 text-xs text-yellow-400 flex items-center gap-2">
          💡 <span><strong>Value stocks are taking the lead</strong> — fewer tech/telecom picks today.</span>
        </div>
      )}

      {/* Strip */}
      <div className="bg-panel border border-border rounded-xl p-3">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-gray-400">🌤 HOW EACH SECTOR IS DOING</span>
          {onRefresh && (
            <button
              onClick={onRefresh}
              disabled={refreshing}
              className="text-xs text-gray-500 hover:text-accent transition-colors flex items-center gap-1 disabled:opacity-40"
            >
              {refreshing ? (
                <span className="w-3 h-3 border border-accent border-t-transparent rounded-full animate-spin inline-block" />
              ) : "↻"} Update
            </button>
          )}
        </div>

        <div className="flex gap-2 overflow-x-auto pb-1 scrollbar-hide">
          {sectors.map((s) => {
            const disp = SIGNAL_DISPLAY[s.signal] || FALLBACK_DISPLAY;
            return (
              <div
                key={s.etf}
                className={`flex-shrink-0 border rounded-lg px-2.5 py-2 text-center min-w-[80px] ${disp.bg}`}
                title={`${s.sector}: ${s.signal || "No data"} | RS vs SPY: ${s.rs_20d > 0 ? "+" : ""}${s.rs_20d}%`}
              >
                <div className="text-base">{s.emoji}</div>
                <div className="text-xs font-semibold text-white mt-0.5 leading-tight">{s.sector}</div>
                <div className={`text-[10px] font-medium mt-0.5 leading-tight ${disp.color}`}>
                  {disp.label}
                </div>
                {s.dry_up && (
                  <div className="text-[9px] text-warn mt-0.5" title="Volume has dried up — possible breakout brewing">
                    📉 vol quiet
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
