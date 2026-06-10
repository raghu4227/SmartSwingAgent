/**
 * Scorecard — History tab: server AlertHistory + local trade stats + RAG More Info.
 */
import { useState, useEffect } from "react";
import { useFetch } from "../hooks/useApi";

const BASE = "/api";

function pct(v) {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(1)}%`;
}
function dollar(v) {
  if (v === null || v === undefined) return "—";
  return `$${Number(v).toFixed(2)}`;
}

// win_label comes from DB as Python bool → JSON true/false or int 1/0
function isWinLabel(v) {
  return v === 1 || v === true || v === "1";
}

export default function Scorecard({ closedTrades, disciplineScore }) {
  const [direction, setDirection]   = useState("LONG");   // "LONG" | "SHORT"
  const { data: histData }   = useFetch("/history/winrate");
  const [histAlerts, setHistAlerts] = useState(null);
  useEffect(() => {
    setHistAlerts(null);
    fetch(`${BASE}/history?days=400&direction=${direction}`)
      .then(r => r.json())
      .then(d => setHistAlerts(d))
      .catch(() => setHistAlerts({ alerts: [] }));
  }, [direction]);
  const [showAll, setShowAll]       = useState(true);
  const [premiumFirst, setPremiumFirst] = useState(true);
  const [ragSymbol, setRagSymbol]   = useState(null); // { symbol, date }
  const [ragData, setRagData]       = useState(null);
  const [ragLoading, setRagLoading] = useState(false);

  // ── Server trades ────────────────────────────────────────────────
  const serverTrades = histAlerts?.alerts ?? [];
  const pendingCount = serverTrades.filter(
    (t) => t.win_label === null || t.win_label === undefined
  ).length;

  // Premium tier: score 0.65–0.72 + RAG ≥ 60% + R/R ≥ 2.0 + not BEAR/HIGH_VOL
  function isPremium(t) {
    const score  = t.ml_win_prob ?? 0;
    const rag    = t.rag_win_rate ?? 0;
    const rr     = t.risk_reward ?? 0;
    const regime = t.regime ?? "";
    return score >= 0.65 && score <= 0.72
        && rag >= 0.60
        && rr >= 2.0
        && regime !== "BEAR"
        && regime !== "HIGH_VOL";
  }

  const sorted = premiumFirst
    ? [...serverTrades].sort((a, b) => (isPremium(b) ? 1 : 0) - (isPremium(a) ? 1 : 0))
    : serverTrades;
  const displayList = showAll ? sorted : sorted.slice(0, 50);

  // ── Local trades ─────────────────────────────────────────────────
  const localWins   = closedTrades.filter((t) => t.status !== "stopped").length;
  const localTotal  = closedTrades.length;
  const localWinPct = localTotal > 0 ? Math.round((localWins / localTotal) * 100) : null;

  // ── RAG More Info ─────────────────────────────────────────────────
  async function openRag(symbol, date) {
    setRagSymbol({ symbol, date });
    setRagData(null);
    setRagLoading(true);
    try {
      const res = await fetch(`${BASE}/rag/similar?symbol=${symbol}&date=${date}`);
      const json = await res.json();
      setRagData(json);
    } catch {
      setRagData({ error: "Failed to load RAG patterns." });
    } finally {
      setRagLoading(false);
    }
  }

  const [statsTab, setStatsTab] = useState("combined"); // "combined"|"long"|"short"

  // Pick the right stats slice based on tab
  const statsSlice = statsTab === "long"  ? histData?.long
                   : statsTab === "short" ? histData?.short
                   : histData;
  const stats = statsSlice;

  return (
    <div className="space-y-6">
      {/* ── Overall Stats ──────────────────────────────────────────── */}
      <div className="bg-panel border border-border rounded-xl p-5">
        <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
          <h2 className="font-bold text-xl">🏆 TRADE HISTORY</h2>
          {/* Long / Short / Combined toggle */}
          {histData && (histData.long?.with_outcomes > 0 || histData.short?.with_outcomes > 0) && (
            <div className="flex items-center gap-1 bg-surface border border-border rounded-lg p-0.5 text-xs">
              <button
                onClick={() => setStatsTab("combined")}
                className={`px-3 py-1 rounded transition-colors ${statsTab === "combined" ? "bg-white/10 text-white font-semibold" : "text-gray-400 hover:text-white"}`}
              >All</button>
              <button
                onClick={() => setStatsTab("long")}
                className={`px-3 py-1 rounded transition-colors ${statsTab === "long" ? "bg-bull/20 text-bull font-semibold" : "text-gray-400 hover:text-white"}`}
              >📈 Long</button>
              <button
                onClick={() => setStatsTab("short")}
                className={`px-3 py-1 rounded transition-colors ${statsTab === "short" ? "bg-bear/20 text-bear font-semibold" : "text-gray-400 hover:text-white"}`}
              >🐻 Short</button>
            </div>
          )}
        </div>
        {!stats || stats.total_alerts === 0 ? (
          <div className="text-gray-500 text-sm text-center py-8">
            {statsTab === "short" ? "No short history yet — run backfill first." : "No history yet — run the backfill script first."}
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
            <StatBox label="Win Rate"
                     value={pct(stats.win_rate)}
                     sub={`${stats.wins}W / ${(stats.with_outcomes - stats.wins)}L`}
                     color={(stats.win_rate ?? 0) >= 0.55 ? "text-bull" : "text-bear"} />
            <StatBox label="Avg 10d Return"
                     value={pct(stats.avg_return_10d)}
                     color={(stats.avg_return_10d ?? 0) >= 0 ? "text-bull" : "text-bear"} />
            <StatBox label="Total Signals" value={stats.total_alerts} color="text-white" />
            <StatBox label="Avg ML Prob"
                     value={pct(stats.avg_ml_prob)}
                     color="text-accent" />
            <StatBox label="Avg Risk:Reward"
                     value={`${(stats.avg_risk_reward ?? 0).toFixed(2)}x`}
                     color="text-white" />
            <StatBox label="Target Hit Rate"
                     value={pct(stats.target_hit_rate)}
                     color="text-white" />
          </div>
        )}
      </div>

      {/* ── By Regime ──────────────────────────────────────────────── */}
      {stats && (stats.by_regime?.BULL?.trades > 0 || stats.by_regime?.SIDEWAYS?.trades > 0) && (
        <div className="bg-panel border border-border rounded-xl p-5">
          <h3 className="font-semibold text-sm text-gray-400 mb-3">BY MARKET CONDITION</h3>
          <div className="space-y-2">
            {Object.entries(stats.by_regime ?? {}).map(([regime, r]) => {
              if (!r.trades) return null;
              const wr = Math.round((r.win_rate ?? 0) * 100);
              return (
                <div key={regime} className="flex items-center gap-3">
                  <span className="text-sm font-medium text-gray-300 w-24">{regime}</span>
                  <div className="flex-1 h-2 bg-surface rounded-full overflow-hidden">
                    <div className="h-full bg-bull rounded-full" style={{ width: `${wr}%` }} />
                  </div>
                  <span className="text-sm font-bold text-bull">{wr}%</span>
                  <span className="text-xs text-gray-500">({r.trades})</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ── Local trades ───────────────────────────────────────────── */}
      {localTotal > 0 && (
        <div className="bg-panel border border-border rounded-xl p-5">
          <h3 className="font-semibold text-sm text-gray-400 mb-3">MY PERSONAL TRADES</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 mb-3">
            <StatBox label="Win Rate" value={localWinPct !== null ? `${localWinPct}%` : "—"}
                     color={localWinPct >= 55 ? "text-bull" : "text-bear"} />
            <StatBox label="Total" value={localTotal} color="text-white" />
            {disciplineScore !== null && (
              <StatBox label="Discipline" value={`${disciplineScore}%`}
                       color={disciplineScore >= 80 ? "text-bull" : disciplineScore >= 60 ? "text-warn" : "text-bear"} />
            )}
          </div>
        </div>
      )}

      {/* ── Alert History Table ─────────────────────────────────────── */}
      <div className="bg-panel border border-border rounded-xl overflow-hidden">
        {/* Direction toggle */}
        <div className="px-4 py-3 border-b border-border flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2 flex-wrap">
            <div className="flex items-center gap-1 bg-surface border border-border rounded-lg p-0.5">
              <button
                onClick={() => { setDirection("LONG"); }}
                className={`text-xs px-3 py-1 rounded transition-colors ${direction === "LONG" ? "bg-bull/20 text-bull font-semibold" : "text-gray-400 hover:text-white"}`}
              >
                📈 Long History
              </button>
              <button
                onClick={() => { setDirection("SHORT"); }}
                className={`text-xs px-3 py-1 rounded transition-colors ${direction === "SHORT" ? "bg-bear/20 text-bear font-semibold" : "text-gray-400 hover:text-white"}`}
              >
                🐻 Short History
              </button>
            </div>
            {/* Premium-first sort toggle */}
            <button
              onClick={() => setPremiumFirst(v => !v)}
              title="Sort premium-tier trades (Score 0.65–0.72 · RAG ≥60% · R/R ≥2.0) to the top"
              className={`text-xs px-3 py-1.5 rounded-lg border transition-colors
                ${premiumFirst
                  ? "border-bull/50 bg-bull/15 text-bull font-semibold"
                  : "border-border text-gray-500 hover:text-gray-300"}`}
            >
              ⭐ Premium first
            </button>
          </div>
          <div className="flex items-center gap-3">
            {/* Premium count badge */}
            {premiumFirst && serverTrades.length > 0 && (() => {
              const n = serverTrades.filter(isPremium).length;
              return n > 0 ? (
                <span className="text-xs text-bull bg-bull/10 border border-bull/30 rounded-full px-2 py-0.5">
                  {n} premium
                </span>
              ) : null;
            })()}
            <span className="font-semibold text-sm text-gray-300">
              {serverTrades.length} {direction === "SHORT" ? "short" : "long"} signals
              {pendingCount > 0 ? ` · ${pendingCount} pending` : ""}
            </span>
            {serverTrades.length > 50 && (
              <button onClick={() => setShowAll(v => !v)}
                      className="text-xs text-accent hover:underline">
                {showAll ? "Show less" : `Show all ${serverTrades.length}`}
              </button>
            )}
          </div>
        </div>
        {/* Premium tier legend */}
        <div className="px-4 py-2 bg-bull/5 border-b border-bull/20 text-xs text-bull/80 flex items-center gap-1.5">
          <span className="text-bull font-bold">★</span>
          <span>Green rows = Premium tier: Score 0.65–0.72 · RAG ≥ 60% · R/R ≥ 2.0× · Not BEAR/HIGH_VOL</span>
        </div>

        {serverTrades.length === 0 ? (
          <div className="px-4 py-8 text-center text-sm text-gray-500">
            No {direction === "SHORT" ? "short" : "long"} signals yet.
            {direction === "SHORT" && " Run Backfill & Reload to populate bear history."}
          </div>
        ) : (
          <>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-border text-gray-500">
                  <th className="px-3 py-2 text-left">Date</th>
                  <th className="px-3 py-2 text-left">Symbol</th>
                  <th className="px-3 py-2 text-left">Regime</th>
                  <th className="px-3 py-2 text-right">Entry</th>
                  <th className="px-3 py-2 text-right">Stop</th>
                  <th className="px-3 py-2 text-right">T1</th>
                  <th className="px-3 py-2 text-right">T2</th>
                  <th className="px-3 py-2 text-right">T3</th>
                  <th className="px-3 py-2 text-right">AI Conf</th>
                  <th className="px-3 py-2 text-right" title="RAG history win rate — % of similar past setups that won">History %</th>
                  <th className="px-3 py-2 text-right">R/R</th>
                  <th className="px-3 py-2 text-left">Result</th>
                  <th className="px-3 py-2 text-right">Return</th>
                  <th className="px-3 py-2 text-center">Patterns</th>
                </tr>
              </thead>
              <tbody>
                {displayList.map((t, i) => {
                  const isPending = t.win_label === null || t.win_label === undefined;
                  const win = !isPending && isWinLabel(t.win_label);
                  const ret = t.forward_return_10d;
                  const dt  = String(t.signal_date).slice(0, 10);
                  const isShortRow = (t.direction ?? "LONG") === "SHORT";
                  const premium = isPremium(t);
                  const rag = t.rag_win_rate;
                  const ragPct = rag !== null && rag !== undefined ? Math.round(rag * 100) : null;
                  const rr  = t.risk_reward;
                  // Repeat badge: symbol appeared in an earlier row of the full list
                  const isRepeat = serverTrades.slice(0, serverTrades.indexOf(t)).some(
                    r => r.symbol === t.symbol
                  );
                  // Consecutive: prior row (by date) for same symbol within 2 calendar days
                  const prevSame = serverTrades.find(
                    (r, j) => j < serverTrades.indexOf(t) && r.symbol === t.symbol
                  );
                  const isConsecutive = prevSame && (() => {
                    const d1 = new Date(String(prevSame.signal_date).slice(0, 10));
                    const d2 = new Date(dt);
                    return Math.abs((d2 - d1) / 86400000) <= 2;
                  })();
                  return (
                    <tr key={i}
                        className={`border-b transition-colors
                          ${premium
                            ? "border-bull/30 bg-bull/8 hover:bg-bull/14"
                            : "border-border/40 hover:bg-surface/40"}
                          ${isPending ? "opacity-60" : ""}`}>
                      <td className="px-3 py-1.5 text-gray-400 whitespace-nowrap">
                        {premium && <span className="text-bull mr-1" title="Premium tier">★</span>}
                        {dt}
                      </td>
                      <td className={`px-3 py-1.5 font-bold ${isPending ? "text-gray-400" : premium ? "text-bull" : "text-white"}`}>
                        <span>{t.symbol}</span>
                        {isConsecutive && (
                          <span title="Consecutive-day signal — historically 88% win rate"
                                className="ml-1 text-yellow-400 text-xs">🔥</span>
                        )}
                        {isRepeat && !isConsecutive && (
                          <span title="Repeat signal for this symbol"
                                className="ml-1 text-accent text-xs">🔁</span>
                        )}
                      </td>
                      <td className={`px-3 py-1.5 text-xs font-medium
                        ${t.regime === "BULL" ? "text-bull" :
                          t.regime === "RECOVERY" ? "text-warn" :
                          t.regime === "BEAR" || t.regime === "HIGH_VOL" ? "text-bear" :
                          "text-gray-400"}`}>
                        {t.regime}
                      </td>
                      <td className="px-3 py-1.5 text-right text-gray-300">{dollar(t.entry_price)}</td>
                      <td className="px-3 py-1.5 text-right text-bear">{dollar(t.stop_loss)}</td>
                      <td className="px-3 py-1.5 text-right text-bull">{dollar(t.target1)}</td>
                      <td className="px-3 py-1.5 text-right text-bull">{dollar(t.target2)}</td>
                      <td className="px-3 py-1.5 text-right text-bull">{dollar(t.target3)}</td>
                      <td className={`px-3 py-1.5 text-right font-semibold
                        ${(t.ml_win_prob ?? 0) >= 0.65 ? "text-bull" : "text-accent"}`}>
                        {Math.round((t.ml_win_prob ?? 0) * 100)}%
                      </td>
                      <td className={`px-3 py-1.5 text-right font-semibold tabular-nums
                        ${ragPct === null ? "text-gray-600" :
                          ragPct >= 60 ? "text-bull" :
                          ragPct >= 45 ? "text-warn" : "text-bear"}`}>
                        {ragPct !== null ? `${ragPct}%` : "—"}
                      </td>
                      <td className={`px-3 py-1.5 text-right tabular-nums
                        ${(rr ?? 0) >= 2.5 ? "text-bull" : (rr ?? 0) >= 2.0 ? "text-gray-300" : "text-gray-500"}`}>
                        {rr !== null && rr !== undefined ? `${Number(rr).toFixed(1)}×` : "—"}
                      </td>
                      <td className={`px-3 py-1.5 font-semibold whitespace-nowrap
                        ${isPending ? "text-gray-500" : win ? "text-bull" : "text-bear"}`}>
                        {isPending ? "⏳ PEND" : win ? "🏆 WIN" : "❌ LOSS"}
                      </td>
                      <td className={`px-3 py-1.5 text-right font-semibold font-mono
                        ${isPending ? "text-gray-600" : isShortRow ? (ret <= 0 ? "text-bull" : "text-bear") : (ret >= 0 ? "text-bull" : "text-bear")}`}>
                        {!isPending && ret !== null && ret !== undefined ? pct(ret) : "—"}
                      </td>
                      <td className="px-3 py-1.5 text-center">
                        <button
                          onClick={() => openRag(t.symbol, dt)}
                          className="text-accent hover:text-white text-xs underline"
                        >
                          View
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Footer note */}
          {pendingCount > 0 && (
            <div className="px-4 py-2 border-t border-border">
              <p className="text-xs text-gray-600">
                ⏳ {pendingCount} trades pending — outcomes compute automatically after 10 trading days
              </p>
            </div>
          )}
          </>
        )}
      </div>

      {/* ── RAG More Info Drawer ────────────────────────────────────── */}
      {ragSymbol && (
        <div className="fixed inset-0 bg-black/70 z-50 flex items-end sm:items-center justify-center p-4"
             onClick={() => setRagSymbol(null)}>
          <div className="bg-panel border border-border rounded-xl w-full max-w-2xl max-h-[80vh] overflow-y-auto"
               onClick={e => e.stopPropagation()}>
            <div className="flex items-center justify-between px-5 py-4 border-b border-border">
              <h3 className="font-bold text-base">
                🔍 Past Trade Patterns — {ragSymbol.symbol} ({ragSymbol.date})
              </h3>
              <button onClick={() => setRagSymbol(null)}
                      className="text-gray-400 hover:text-white text-xl leading-none">&times;</button>
            </div>

            <div className="p-5">
              {ragLoading && (
                <div className="flex justify-center py-8">
                  <div className="w-6 h-6 border-2 border-accent border-t-transparent rounded-full animate-spin" />
                </div>
              )}
              {ragData?.error && (
                <p className="text-bear text-sm">{ragData.error}</p>
              )}
              {ragData && !ragData.error && (
                <>
                  {/* Summary stats */}
                  <div className="grid grid-cols-3 gap-4 mb-5">
                    <StatBox label="Similar Past Trades" value={ragData.confidence ?? 0} color="text-white" />
                    <StatBox label="Historical Win Rate"
                             value={ragData.win_rate !== null ? pct(ragData.win_rate) : "—"}
                             color={(ragData.win_rate ?? 0) >= 0.5 ? "text-bull" : "text-bear"} />
                    <StatBox label="Avg Return"
                             value={ragData.avg_return !== null ? pct(ragData.avg_return) : "—"}
                             color={(ragData.avg_return ?? 0) >= 0 ? "text-bull" : "text-bear"} />
                  </div>

                  {/* Natural language summary */}
                  {ragData.summary && (
                    <div className="text-xs text-gray-400 bg-surface rounded-lg px-4 py-3 mb-5 leading-relaxed">
                      {ragData.summary}
                    </div>
                  )}

                  {/* Pattern list */}
                  {ragData.matches?.length > 0 && (
                    <div>
                      <p className="text-xs text-gray-500 mb-2 uppercase tracking-wide">Top Similar Setups</p>
                      <table className="w-full text-xs">
                        <thead>
                          <tr className="border-b border-border text-gray-500">
                            <th className="py-1 text-left">Symbol</th>
                            <th className="py-1 text-left">Date</th>
                            <th className="py-1 text-right">Similarity</th>
                            <th className="py-1 text-left">Result</th>
                            <th className="py-1 text-right">Return</th>
                          </tr>
                        </thead>
                        <tbody>
                          {ragData.matches.map((m, i) => (
                            <tr key={i} className="border-b border-border/40">
                              <td className="py-1.5 font-bold text-white">{m.symbol}</td>
                              <td className="py-1.5 text-gray-400">{m.date}</td>
                              <td className="py-1.5 text-right text-accent">{m.similarity !== undefined ? `${Math.round(m.similarity * 100)}%` : "—"}</td>
                              <td className={`py-1.5 font-semibold ${m.win_label ? "text-bull" : "text-bear"}`}>
                                {m.win_label ? "🏆 WIN" : "❌ LOSS"}
                              </td>
                              <td className={`py-1.5 text-right font-semibold ${m.forward_return >= 0 ? "text-bull" : "text-bear"}`}>
                                {pct(m.forward_return)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function StatBox({ label, value, sub, color }) {
  return (
    <div className="text-center">
      <div className={`text-2xl font-bold ${color}`}>{value}</div>
      {sub && <div className="text-xs text-gray-500 mt-0.5">{sub}</div>}
      <div className="text-xs text-gray-500 mt-0.5">{label}</div>
    </div>
  );
}
