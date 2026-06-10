/**
 * AlertHistory table — shows all backfilled alerts with outcomes.
 * Green = win, Red = loss/stop, Gray = pending.
 */
import { useState } from "react";
import { useFetch } from "../hooks/useApi";
import { TrendingUp, TrendingDown, Clock, Award, Target, Shield } from "lucide-react";

function OutcomeBadge({ win, stopHit, pending }) {
  if (pending) return (
    <span className="flex items-center gap-1 text-xs text-gray-500 bg-gray-500/10 px-2 py-0.5 rounded-full">
      <Clock size={10} /> Pending
    </span>
  );
  if (stopHit) return (
    <span className="flex items-center gap-1 text-xs text-bear bg-bear/10 px-2 py-0.5 rounded-full">
      <Shield size={10} /> Stop Hit
    </span>
  );
  if (win) return (
    <span className="flex items-center gap-1 text-xs text-bull bg-bull/10 px-2 py-0.5 rounded-full">
      <TrendingUp size={10} /> Win
    </span>
  );
  return (
    <span className="flex items-center gap-1 text-xs text-bear bg-bear/10 px-2 py-0.5 rounded-full">
      <TrendingDown size={10} /> Loss
    </span>
  );
}

function WinRateCard({ stats }) {
  if (stats.message) return (
    <div className="bg-panel border border-border rounded-xl p-4 text-gray-500 text-sm mb-4">
      {stats.message}
    </div>
  );

  const winPct = stats.win_rate ? `${(stats.win_rate * 100).toFixed(1)}%` : "—";
  const winColor = stats.win_rate >= 0.55 ? "text-bull" : stats.win_rate >= 0.45 ? "text-warn" : "text-bear";

  return (
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mb-4">
      <StatBox label="Overall Win Rate" value={winPct} color={winColor} sub={`${stats.with_outcomes} trades`} />
      <StatBox label="Avg 10-Day Return" value={stats.avg_return_10d ? `${(stats.avg_return_10d*100).toFixed(1)}%` : "—"}
               color={stats.avg_return_10d > 0 ? "text-bull" : "text-bear"} />
      <StatBox label="Avg Risk:Reward"   value={stats.avg_risk_reward ? `${stats.avg_risk_reward.toFixed(2)}x` : "—"} />
      <StatBox label="Stop Hit Rate"     value={stats.stop_hit_rate ? `${(stats.stop_hit_rate*100).toFixed(1)}%` : "—"}
               color="text-warn" sub={`Target hit: ${stats.target_hit_rate ? (stats.target_hit_rate*100).toFixed(1)+"%" : "—"}`} />

      {/* By regime */}
      {stats.by_regime && Object.entries(stats.by_regime).map(([regime, data]) => (
        data.trades > 0 && (
          <StatBox
            key={regime}
            label={`${regime} Regime`}
            value={data.win_rate != null ? `${(data.win_rate*100).toFixed(1)}%` : "—"}
            color={data.win_rate >= 0.55 ? "text-bull" : data.win_rate >= 0.45 ? "text-warn" : "text-bear"}
            sub={`${data.trades} trades`}
          />
        )
      ))}
    </div>
  );
}

function StatBox({ label, value, color = "text-white", sub }) {
  return (
    <div className="bg-panel border border-border rounded-xl p-3">
      <div className="text-xs text-gray-500 mb-1">{label}</div>
      <div className={`text-xl font-bold font-mono ${color}`}>{value}</div>
      {sub && <div className="text-xs text-gray-600 mt-0.5">{sub}</div>}
    </div>
  );
}

export default function HistoryTable() {
  const [days, setDays] = useState(90);
  const { data,      loading: l1 } = useFetch(`/history?days=${days}`);
  const { data: wr,  loading: l2 } = useFetch("/history/winrate");

  const alerts = data?.alerts ?? [];

  return (
    <div>
      {/* Win rate summary */}
      {!l2 && wr && <WinRateCard stats={wr} />}

      {/* Recommendations */}
      {wr && !wr.message && <Recommendations stats={wr} />}

      {/* Table controls */}
      <div className="flex items-center justify-between mb-3">
        <h2 className="font-semibold text-gray-200">
          Alert History
          <span className="ml-2 text-sm font-normal text-gray-500">({alerts.length} records)</span>
        </h2>
        <select
          value={days}
          onChange={e => setDays(Number(e.target.value))}
          className="bg-panel border border-border rounded-lg text-xs px-2 py-1.5 text-gray-300"
        >
          <option value={30}>Last 30 days</option>
          <option value={90}>Last 90 days</option>
          <option value={180}>Last 180 days</option>
          <option value={365}>Last 365 days</option>
        </select>
      </div>

      {l1 ? (
        <div className="h-40 animate-pulse rounded-xl bg-panel" />
      ) : alerts.length === 0 ? (
        <div className="text-center py-12 text-gray-500">
          <p className="font-semibold mb-2">No history yet</p>
          <p className="text-sm">Run the backfill script to populate:</p>
          <code className="text-xs text-accent bg-surface px-3 py-1 rounded mt-2 inline-block">
            python backfill.py
          </code>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-border">
          <table className="w-full text-xs">
            <thead>
              <tr className="bg-panel border-b border-border text-gray-500">
                {["Date","Symbol","Regime","Entry","Stop","T1","T2","T3","R:R",
                  "ML%","RAG WR","RAG Best","RAG Worst","Exit (10d)","Return","Outcome"].map(h => (
                  <th key={h} className="px-3 py-2 text-left font-medium whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {alerts.map((a, i) => {
                const pending = a.win_label === null || a.win_label === undefined;
                const win     = a.win_label === 1 || a.win_label === true;
                const stopHit = a.stop_hit  === 1 || a.stop_hit  === true;
                const rowBg   = pending ? "" : win ? "bg-bull/5" : "bg-bear/5";
                const retColor = a.forward_return_10d > 0 ? "text-bull" : a.forward_return_10d < 0 ? "text-bear" : "text-gray-400";

                return (
                  <tr key={i} className={`border-b border-border/50 hover:bg-white/5 ${rowBg}`}>
                    <td className="px-3 py-2 text-gray-400">{a.signal_date}</td>
                    <td className="px-3 py-2 font-bold text-white">{a.symbol}</td>
                    <td className="px-3 py-2">
                      <span className={`text-xs px-1.5 py-0.5 rounded ${
                        a.regime === "BULL" ? "bg-bull/20 text-bull" :
                        a.regime === "BEAR" ? "bg-bear/20 text-bear" :
                        "bg-warn/20 text-warn"}`}>
                        {a.regime}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono">${a.entry_price?.toFixed(2)}</td>
                    <td className="px-3 py-2 font-mono text-bear">${a.stop_loss?.toFixed(2)}</td>
                    <td className="px-3 py-2 font-mono text-bull">{a.target1 ? `$${a.target1.toFixed(2)}` : "—"}</td>
                    <td className="px-3 py-2 font-mono text-bull">{a.target2 ? `$${a.target2.toFixed(2)}` : "—"}</td>
                    <td className="px-3 py-2 font-mono text-bull">{a.target3 ? `$${a.target3.toFixed(2)}` : "—"}</td>
                    <td className="px-3 py-2 font-mono">{a.risk_reward?.toFixed(2)}x</td>
                    <td className="px-3 py-2 font-mono">
                      <span className={a.ml_win_prob >= 0.7 ? "text-bull" : a.ml_win_prob >= 0.6 ? "text-warn" : "text-gray-400"}>
                        {a.ml_win_prob ? `${(a.ml_win_prob*100).toFixed(0)}%` : "—"}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono">
                      {a.rag_win_rate != null
                        ? <span className={a.rag_win_rate >= 0.7 ? "text-bull" : a.rag_win_rate >= 0.5 ? "text-warn" : "text-bear"}>
                            {(a.rag_win_rate*100).toFixed(0)}%
                          </span>
                        : <span className="text-gray-600">—</span>}
                    </td>
                    <td className="px-3 py-2 font-mono text-bull">
                      {a.rag_best != null ? `+${(a.rag_best*100).toFixed(1)}%` : "—"}
                    </td>
                    <td className="px-3 py-2 font-mono text-bear">
                      {a.rag_worst != null ? `${(a.rag_worst*100).toFixed(1)}%` : "—"}
                    </td>
                    <td className="px-3 py-2 font-mono text-gray-400">{a.exit_price ? `$${a.exit_price.toFixed(2)}` : "—"}</td>
                    <td className={`px-3 py-2 font-mono ${retColor}`}>
                      {a.forward_return_10d != null
                        ? `${a.forward_return_10d > 0 ? "+" : ""}${(a.forward_return_10d*100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="px-3 py-2">
                      <OutcomeBadge win={win} stopHit={stopHit} pending={pending} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function Recommendations({ stats }) {
  const wr = stats.win_rate || 0;
  const recs = [];

  if (wr < 0.50) {
    recs.push({ icon: "⚠️", text: "Win rate below 50% — consider raising ML threshold from 0.60 to 0.65 in config.py" });
  } else if (wr >= 0.60) {
    recs.push({ icon: "✅", text: `Strong win rate of ${(wr*100).toFixed(0)}% — model is performing well` });
  }

  const bull = stats.by_regime?.BULL;
  const sw   = stats.by_regime?.SIDEWAYS;
  if (bull?.win_rate && sw?.win_rate && bull.win_rate > sw.win_rate + 0.10) {
    recs.push({ icon: "📊", text: `BULL regime wins at ${(bull.win_rate*100).toFixed(0)}% vs SIDEWAYS at ${(sw.win_rate*100).toFixed(0)}% — consider pausing in SIDEWAYS` });
  }

  if (stats.stop_hit_rate > 0.35) {
    recs.push({ icon: "🛡️", text: `Stop hit rate ${(stats.stop_hit_rate*100).toFixed(0)}% is high — consider wider ATR multiplier (1.5→2.0) in config.py` });
  }

  if (stats.avg_return_10d > 0.03) {
    recs.push({ icon: "🎯", text: `Avg 10-day return ${(stats.avg_return_10d*100).toFixed(1)}% — strategy has positive edge, stay disciplined` });
  }

  if (recs.length === 0) return null;

  return (
    <div className="bg-accent/10 border border-accent/30 rounded-xl p-4 mb-4">
      <div className="text-sm font-semibold text-accent mb-2">Recommendations</div>
      <ul className="space-y-1.5">
        {recs.map((r, i) => (
          <li key={i} className="text-xs text-gray-300 flex items-start gap-2">
            <span>{r.icon}</span> {r.text}
          </li>
        ))}
      </ul>
    </div>
  );
}
