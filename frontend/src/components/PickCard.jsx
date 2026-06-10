/**
 * PickCard — beginner-friendly alert card.
 * Every number has a plain-English explanation next to it.
 */
import { useState, useEffect } from "react";

const BASE = "/api";

function entryTierToInstruction(tier, isShort) {
  if (isShort) {
    return {
      "TONIGHT_OR_FLAT_OPEN": "Short sell right at market open tomorrow",
      "TOMORROW_CONFIRM":     "Wait 15 minutes after open — only short if price is still dropping",
      "SKIP_GAP":             "Skip this one — the price jumped too much overnight",
      "BACKFILL":             "Short near the open — make sure price is still below your entry",
    }[tier] || "Short near market open — confirm price is still going down";
  }
  return {
    "TONIGHT_OR_FLAT_OPEN": "Buy right at market open tomorrow",
    "TOMORROW_CONFIRM":     "Wait 15 minutes after open — only buy if price is still going up",
    "SKIP_GAP":             "Skip this one — the price jumped too much overnight",
    "BACKFILL":             "Buy near the open — make sure price is still above your entry",
  }[tier] || "Buy near market open — confirm price is still holding up";
}

function pct(v) {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

function Stars({ count }) {
  return (
    <span title={`${count} out of 4 stars — higher = better setup`}>
      {Array.from({ length: 4 }).map((_, i) => (
        <span key={i} className={i < count ? "text-yellow-400 text-lg" : "text-gray-700 text-lg"}>★</span>
      ))}
    </span>
  );
}

function ProgressBar({ stop, entry, t1, t2, t3, isShort }) {
  const low  = isShort ? (t3 ?? t1) * 0.995 : stop  * 0.995;
  const high = isShort ? stop        * 1.005 : (t3 ?? t1) * 1.005;
  const span = high - low;
  if (span <= 0) return null;
  const pos = (v) => Math.max(0, Math.min(100, ((v - low) / span) * 100));

  return (
    <div className="relative h-3 bg-surface rounded-full overflow-visible my-3">
      <div className={`absolute h-full rounded-full ${
        isShort ? "bg-gradient-to-r from-bull/60 via-bear/30 to-bear/50"
                : "bg-gradient-to-r from-bear/50 via-bull/30 to-bull/60"
      }`} style={{ left: 0, right: 0 }} />
      <div className="absolute top-[-4px] h-5 w-0.5 bg-bear" style={{ left: `${pos(stop)}%` }}
           title={`🛑 EXIT if price hits $${stop?.toFixed(2)}`} />
      <div className="absolute top-[-4px] h-5 w-1 bg-white rounded" style={{ left: `${pos(entry)}%` }}
           title={`📍 Your entry price: $${entry?.toFixed(2)}`} />
      {[t1, t2, t3].map((g, i) => g ? (
        <div key={i} className="absolute top-[-4px] h-5 w-0.5 bg-accent"
             style={{ left: `${pos(g)}%` }}
             title={`🎯 Goal ${i + 1}: $${g?.toFixed(2)}`} />
      ) : null)}
      {/* Labels */}
      <div className="flex justify-between text-[9px] text-gray-500 mt-3">
        <span className="text-bear">🛑 Exit</span>
        <span className="text-white">📍 Buy</span>
        <span className="text-accent">🎯 Goals →</span>
      </div>
    </div>
  );
}

function PastPatterns({ symbol, date, ragWinRate, ragAvgReturn, ragBest, ragWorst, ragMatches }) {
  const [matches, setMatches]       = useState(null);
  const [loadingRows, setLoadingRows] = useState(false);
  const [expanded, setExpanded]     = useState(false);

  const count      = ragMatches ?? 0;
  const hasWinRate = ragWinRate  !== null && ragWinRate  !== undefined;
  const hasAvgRet  = ragAvgReturn !== null && ragAvgReturn !== undefined;

  if (!count) return null;

  function loadMatches() {
    if (matches !== null || loadingRows) return;
    setLoadingRows(true);
    setExpanded(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    const d = date ? String(date).slice(0, 10) : "";
    fetch(`${BASE}/rag/similar?symbol=${symbol}${d ? `&date=${d}` : ""}`,
          { signal: controller.signal })
      .then(r => r.json())
      .then(json => setMatches((json.matches ?? []).slice(0, 6)))
      .catch(() => setMatches([]))
      .finally(() => { clearTimeout(timer); setLoadingRows(false); });
  }

  return (
    <div className="px-4 py-3 border-b border-border">
      <div className="text-xs font-bold text-gray-400 mb-2 flex items-center gap-2">
        📚 WHAT HAPPENED IN SIMILAR PAST TRADES
        <span className="text-gray-600 font-normal">({count} trades found that look like this one)</span>
      </div>

      {/* Summary row */}
      <div className="flex flex-wrap gap-3 mb-2 text-xs">
        <div className="bg-surface rounded px-2 py-1">
          <span className="text-gray-400">Won: </span>
          <span className={`font-bold ${hasWinRate && ragWinRate >= 0.55 ? "text-bull" : "text-bear"}`}>
            {hasWinRate ? `${Math.round(ragWinRate * 100)}%` : "—"}
          </span>
          <span className="text-gray-600 ml-1">of the time</span>
        </div>
        <div className="bg-surface rounded px-2 py-1">
          <span className="text-gray-400">Avg gain: </span>
          <span className={`font-bold ${hasAvgRet && ragAvgReturn >= 0 ? "text-bull" : "text-bear"}`}>
            {hasAvgRet ? pct(ragAvgReturn) : "—"}
          </span>
        </div>
        {ragBest != null && (
          <div className="bg-surface rounded px-2 py-1">
            <span className="text-gray-400">Best: </span>
            <span className="font-bold text-bull">{pct(ragBest)}</span>
          </div>
        )}
        {ragWorst != null && (
          <div className="bg-surface rounded px-2 py-1">
            <span className="text-gray-400">Worst: </span>
            <span className="font-bold text-bear">{pct(ragWorst)}</span>
          </div>
        )}
        <button
          onClick={expanded ? () => setExpanded(false) : loadMatches}
          className="text-gray-600 hover:text-accent text-[10px] underline ml-auto"
        >
          {expanded ? "hide" : "see trades ▼"}
        </button>
      </div>

      {/* Match rows — lazy loaded */}
      {expanded && (
        loadingRows ? (
          <div className="flex items-center gap-2 text-xs text-gray-500 mt-1">
            <div className="w-3 h-3 border border-accent border-t-transparent rounded-full animate-spin" />
            Loading similar trades…
          </div>
        ) : matches && matches.length > 0 ? (
          <div className="space-y-1 mt-2">
            <div className="grid grid-cols-5 text-[10px] text-gray-600 mb-1">
              <span>Stock</span><span>Date</span><span>Result</span><span className="text-right">Change</span><span className="text-right">Match %</span>
            </div>
            {matches.map((m, i) => {
              const isWin = m.win_label === true || m.win_label === 1;
              return (
                <div key={i} className="grid grid-cols-5 text-xs items-center">
                  <span className="font-bold text-white">{m.symbol}</span>
                  <span className="text-gray-500">{String(m.date).slice(0, 10)}</span>
                  <span className={`font-semibold ${isWin ? "text-bull" : "text-bear"}`}>
                    {isWin ? "🏆 Won" : "❌ Lost"}
                  </span>
                  <span className={`text-right font-mono ${(m.forward_return ?? 0) >= 0 ? "text-bull" : "text-bear"}`}>
                    {m.forward_return != null ? pct(m.forward_return) : "—"}
                  </span>
                  <span className="text-right text-gray-600">
                    {m.similarity !== undefined ? `${Math.round(m.similarity * 100)}%` : ""}
                  </span>
                </div>
              );
            })}
          </div>
        ) : null
      )}
    </div>
  );
}

export default function PickCard({ alert, sharesFor, onAddTrade, onViewDetails }) {
  const [added, setAdded] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const isShort = alert.direction === "SHORT";
  const entry   = alert.entry_price;
  const stop    = alert.stop_loss ?? alert.stop_price;
  const t1      = alert.target1   ?? alert.t1_price;
  const t2      = alert.target2   ?? alert.t2_price;
  const t3      = alert.target3   ?? alert.t3_price;
  const stars   = alert.stars     ?? 2;
  const winPct  = alert.win_chance_display || `${Math.round((alert.ml_win_prob ?? 0) * 100)}%`;

  const t2ProbVal = alert.t2_prob ?? 0;
  const t2Pct     = t2ProbVal > 0
    ? (alert.t2_chance_display || `${Math.round(t2ProbVal * 100)}%`)
    : null;

  const instr = (alert.entry_instruction && alert.entry_instruction !== "Check entry conditions")
    ? alert.entry_instruction
    : entryTierToInstruction(alert.entry_tier, isShort);

  const thesis    = alert.llm_thesis || alert.thesis || "";
  const alertDate = alert.signal_date || alert.as_of || null;

  // For longs: stop < entry. For shorts: stop > entry. sharesFor handles both via isShort flag.
  const pos = sharesFor ? sharesFor(entry, stop, { t1, t2, t3 }, isShort) : null;
  const stopDist = entry && stop ? Math.abs(entry - stop) : 0;
  const stopPct  = entry > 0 ? ((stopDist / entry) * 100).toFixed(1) : "—";
  const goalRet  = (price) => isShort
    ? (((entry - price) / entry) * 100).toFixed(1)
    : (((price - entry) / entry) * 100).toFixed(1);

  const accentColor = isShort ? "text-bear" : "text-bull";
  const addBtnClass = isShort
    ? "bg-bear/20 text-bear border border-bear/40 hover:bg-bear/30"
    : "bg-bull/20 text-bull border border-bull/40 hover:bg-bull/30";

  const sectorHot     = alert.sector_is_hot;
  const sectorCaution = alert.sector_caution;
  const sectorName    = alert.sector_name || "";
  const sectorSignal  = alert.sector_signal || "";

  return (
    <div className={`bg-panel border rounded-xl overflow-hidden transition-colors
      ${isShort ? "border-bear/30 hover:border-bear/50" : "border-border hover:border-accent/40"}`}>

      {/* ── Header ─────────────────────────────────────────────── */}
      <div className={`px-4 py-3 border-b border-border ${isShort ? "bg-bear/10" : ""}`}>
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              {isShort && (
                <span className="text-xs font-bold text-bear bg-bear/20 px-1.5 py-0.5 rounded">
                  🐻 SHORT — betting it goes DOWN
                </span>
              )}
              <span className={`font-bold text-xl ${accentColor}`}>{alert.symbol}</span>
              <Stars count={stars} />
            </div>
            <div className="text-xs text-gray-400 mt-0.5">
              {stars === 4 ? "Excellent setup — all signals agree" :
               stars === 3 ? "Good setup — most signals agree" :
               stars === 2 ? "Decent setup — some signals agree" :
               "Weak setup — proceed with caution"}
            </div>
          </div>
          <div className="text-right shrink-0">
            <div className={`text-3xl font-bold ${accentColor}`}>{winPct}</div>
            <div className="text-[10px] text-gray-500 leading-tight">chance of<br/>winning</div>
          </div>
        </div>

        {/* Sector badge — always shown */}
        <div className="mt-2 flex items-center gap-2 flex-wrap">
          {(() => {
            const sigLabel = {
              "ACCELERATING": { icon: "🚀", label: "Accelerating",  cls: "text-bull border-bull/30 bg-bull/10" },
              "RECOVERING":   { icon: "📈", label: "Recovering",    cls: "text-green-400 border-green-400/30 bg-green-400/10" },
              "WEAKENING":    { icon: "📉", label: "Weakening",     cls: "text-warn border-warn/30 bg-warn/10" },
              "LAGGING":      { icon: "🐢", label: "Lagging",       cls: "text-bear border-bear/30 bg-bear/10" },
            }[sectorSignal] || { icon: "📊", label: sectorSignal || "—", cls: "text-gray-400 border-gray-600/30 bg-surface" };
            const displayName = sectorName || "Unknown sector";
            const rs = alert.sector_rs_20d ?? alert.rs_20d ?? null;
            return (
              <span className={`text-[10px] px-2 py-0.5 rounded-full border font-medium flex items-center gap-1 ${sectorHot ? "text-bull border-bull/30 bg-bull/10" : sectorCaution ? "text-bear border-bear/30 bg-bear/10" : sigLabel.cls}`}>
                🏢 {displayName}
                {sectorSignal && <span className="opacity-80">· {sigLabel.icon} {sigLabel.label}</span>}
                {rs !== null && <span className="opacity-60 ml-0.5">(RS {rs > 0 ? "+" : ""}{rs}%)</span>}
                {sectorHot && <span className="ml-1">🔥</span>}
                {sectorCaution && <span className="ml-1">⚠️</span>}
              </span>
            );
          })()}
          {alert.is_transitioning && (
            <span className="text-[10px] text-warn border border-warn/30 bg-warn/10 px-2 py-0.5 rounded-full">
              ⚠️ market changing — use smaller size
            </span>
          )}
          {alert.earnings_warning && (
            <span className={`text-[10px] px-2 py-0.5 rounded-full border font-semibold
              ${alert.days_to_earnings <= 3
                ? "text-bear border-bear/40 bg-bear/10"
                : "text-warn border-warn/40 bg-warn/10"}`}>
              {alert.earnings_warning}
            </span>
          )}
          {alert.calendar_event && (
            <span className="text-[10px] text-warn border border-warn/30 bg-warn/10 px-2 py-0.5 rounded-full">
              📅 {alert.calendar_event} this week — smaller size
            </span>
          )}
        </div>
      </div>

      {/* ── Entry / Stop / How to enter ───────────────────────── */}
      <div className="px-4 py-3 border-b border-border space-y-2 text-sm">
        <div className="flex justify-between items-start">
          <div>
            <span className="text-gray-400">{isShort ? "📉 SELL SHORT AT:" : "📈 BUY AT:"}</span>
            <div className="text-[10px] text-gray-600">{isShort ? "open a short position at this price" : "buy the stock at this price"}</div>
          </div>
          <span className="font-mono font-bold text-white text-lg">${entry?.toFixed(2)}</span>
        </div>

        <div className="flex justify-between items-start">
          <div>
            <span className="text-gray-400">🛑 {isShort ? "BUY BACK TO EXIT IF PRICE RISES TO:" : "EXIT IMMEDIATELY IF PRICE DROPS TO:"}</span>
            <div className="text-[10px] text-gray-600">
              this is your safety net — {isShort ? "loss is capped if price rises" : "cuts your loss if it goes wrong"}
            </div>
          </div>
          <div className="text-right">
            <span className="font-mono text-bear font-bold">${stop?.toFixed(2)}</span>
            <div className="text-[10px] text-bear">({isShort ? "+" : "-"}{stopPct}% from entry)</div>
          </div>
        </div>

        <div className="bg-accent/10 border border-accent/20 rounded-lg px-3 py-2 mt-1">
          <div className="text-xs font-bold text-accent mb-0.5">⚡ WHEN TO ENTER:</div>
          <div className="text-xs text-white">{instr}</div>
        </div>
      </div>

      {/* ── Price map ─────────────────────────────────────────── */}
      <div className="px-4 pt-2 pb-1 border-b border-border">
        <div className="text-xs text-gray-500 mb-1">Price map — where stop, entry and goals are:</div>
        <ProgressBar stop={stop} entry={entry} t1={t1} t2={t2} t3={t3} isShort={isShort} />
      </div>

      {/* ── Goals ─────────────────────────────────────────────── */}
      <div className="px-4 py-3 border-b border-border text-sm">
        <div className="font-bold text-gray-200 mb-2">
          🎯 PROFIT GOALS {isShort ? <span className="text-xs font-normal text-gray-400">(price needs to fall to)</span> : <span className="text-xs font-normal text-gray-400">(price needs to rise to)</span>}
        </div>
        <div className="space-y-1.5 text-xs">
          {[
            { n: 1, price: t1, tip: "Take some profit here — sell 40% of shares", extra: t2Pct ? `(${t2Pct} chance of reaching Goal 2)` : null },
            { n: 2, price: t2, tip: "Take more profit here — sell another 40%" },
            { n: 3, price: t3, tip: "Let the rest ride to this final target" },
          ].map(({ n, price, tip, extra }) => price ? (
            <div key={n} className="flex items-center justify-between bg-surface rounded px-2 py-1.5">
              <div>
                <span className="font-bold text-accent">Goal {n}:</span>
                <span className="font-mono font-bold text-white ml-1">${price?.toFixed(2)}</span>
                <span className={`ml-1 text-xs ${isShort ? "text-bear" : "text-green-400"}`}>
                  ({isShort ? "-" : "+"}{goalRet(price)}%)
                </span>
                {extra && <span className="ml-2 text-gray-500">{extra}</span>}
              </div>
              <span className="text-gray-600 text-[10px] text-right max-w-[120px] leading-tight">{tip}</span>
            </div>
          ) : null)}
        </div>
      </div>

      {/* ── Past patterns ─────────────────────────────────────── */}
      <PastPatterns
        symbol={alert.symbol}
        date={alertDate}
        ragWinRate={alert.rag_win_rate}
        ragAvgReturn={alert.rag_avg_return}
        ragBest={alert.rag_best}
        ragWorst={alert.rag_worst}
        ragMatches={alert.rag_matches}
      />

      {/* ── Position size ─────────────────────────────────────── */}
      {pos && pos.shares > 0 && (
        <div className={`px-4 py-3 border-b border-border ${isShort ? "bg-bear/5" : "bg-accent/5"}`}>
          <div className="font-bold text-gray-200 mb-2">💰 YOUR TRADE SIZE</div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="bg-surface rounded px-2 py-1.5">
              <div className="text-gray-400">{isShort ? "Shares to short" : "Shares to buy"}</div>
              <div className={`text-lg font-bold ${accentColor}`}>{pos.shares}</div>
            </div>
            <div className="bg-surface rounded px-2 py-1.5">
              <div className="text-gray-400">Max I can lose</div>
              <div className="text-lg font-bold text-bear">${pos.riskDollars}</div>
            </div>
            <div className="bg-surface rounded px-2 py-1.5">
              <div className="text-gray-400">Win at Goal 1</div>
              <div className="text-lg font-bold text-bull">+${pos.t1Gain}</div>
            </div>
            <div className="bg-surface rounded px-2 py-1.5">
              <div className="text-gray-400">Risk : Reward</div>
              <div className="text-lg font-bold text-accent">
                1 : {(() => {
                  // Prefer backend-stored value, then calculate from actual prices
                  if (alert.risk_reward) return Number(alert.risk_reward).toFixed(1);
                  if (t1 && entry && stop && (entry - stop) > 0)
                    return ((t1 - entry) / (entry - stop)).toFixed(1);
                  if (pos.riskDollars > 0) return (pos.t1Gain / pos.riskDollars).toFixed(1);
                  return "—";
                })()}
              </div>
            </div>
          </div>
          <p className="text-[10px] text-gray-600 mt-2">
            Based on your account settings. If this trade hits the stop price, you lose ${pos.riskDollars}. That's OK — stick to the plan.
          </p>
        </div>
      )}

      {/* ── Why this trade ─────────────────────────────────────── */}
      {thesis && (
        <div className="px-4 py-3 border-b border-border">
          <div className="font-bold text-gray-400 text-xs mb-1">💬 WHY THIS TRADE:</div>
          {expanded
            ? <p className="text-xs text-gray-300 leading-relaxed">{thesis}</p>
            : <p className="text-xs text-gray-300 leading-relaxed line-clamp-2">{thesis}</p>
          }
          {thesis.length > 150 && (
            <button onClick={() => setExpanded(v => !v)}
                    className="text-xs text-accent hover:underline mt-1">
              {expanded ? "Show less" : "Read more"}
            </button>
          )}
        </div>
      )}

      {/* ── Actions ─────────────────────────────────────────────── */}
      <div className="px-4 py-3 flex gap-2">
        <button
          onClick={() => { if (onAddTrade && pos?.shares > 0) { onAddTrade(alert, pos.shares); setAdded(true); } }}
          disabled={added || !pos || pos.shares === 0}
          className={`flex-1 py-2 rounded-lg text-sm font-semibold transition-colors ${addBtnClass} disabled:opacity-40 disabled:cursor-not-allowed`}
        >
          {added ? "✅ Added to My Trades!" : isShort ? "🔴 Track This Short Trade" : "💚 Track This Trade"}
        </button>
        {onViewDetails && (
          <button
            onClick={() => onViewDetails(alert)}
            className="px-4 py-2 rounded-lg text-sm border border-border text-gray-400
                       hover:text-white hover:border-gray-400 transition-colors"
          >
            🔍 Full Details
          </button>
        )}
      </div>
    </div>
  );
}
