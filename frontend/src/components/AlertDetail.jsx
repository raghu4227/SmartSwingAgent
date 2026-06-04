/**
 * Full-screen detail overlay for a single alert.
 * Shows thesis, RAG matches, news, all scores.
 */
import { X, TrendingUp, BookOpen, Newspaper, BarChart2 } from "lucide-react";

function Section({ icon: Icon, title, children }) {
  return (
    <div className="mb-5">
      <div className="flex items-center gap-2 text-sm font-semibold text-gray-300 mb-2 border-b border-border pb-1">
        <Icon size={14} className="text-accent" /> {title}
      </div>
      {children}
    </div>
  );
}

function ScoreRow({ label, value, max = 100, format = (v) => v }) {
  const pct = Math.min(100, (value / max) * 100);
  const color = pct >= 70 ? "bg-bull" : pct >= 50 ? "bg-warn" : "bg-bear";
  return (
    <div className="flex items-center gap-3 mb-1.5">
      <span className="text-xs text-gray-400 w-32 shrink-0">{label}</span>
      <div className="flex-1 h-1.5 bg-border rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono text-white w-12 text-right">{format(value)}</span>
    </div>
  );
}

export default function AlertDetail({ alert, onClose }) {
  if (!alert) return null;

  const {
    symbol, entry_price, stop_price, t1_price, t2_price, t3_price,
    stop_pct, t1_pct, t2_pct, t3_pct,
    ml_win_prob, conviction, risk_reward,
    news_score, llm_conviction_score, rag_win_rate,
    llm_thesis, news_summary, rag_summary,
    iv_rank, hv20, pcr_trend, gex_positive,
    rsi_14, rs_vs_spy, obv_trend,
    signal_date,
  } = alert;

  return (
    <div className="fixed inset-0 bg-black/70 z-50 flex items-start justify-end p-4 overflow-y-auto">
      <div className="bg-panel border border-border rounded-2xl w-full max-w-lg shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b border-border">
          <div>
            <h2 className="text-2xl font-bold text-white">{symbol}</h2>
            <p className="text-sm text-gray-400">Signal date: {signal_date}</p>
          </div>
          <button onClick={onClose} className="text-gray-500 hover:text-white transition-colors">
            <X size={20} />
          </button>
        </div>

        <div className="p-4">
          {/* Scores */}
          <Section icon={BarChart2} title="Score Breakdown">
            <ScoreRow label="ML Win Probability" value={ml_win_prob * 100}  format={(v) => `${v.toFixed(0)}%`} />
            <ScoreRow label="Overall Conviction"  value={conviction}         format={(v) => `${v.toFixed(0)}/100`} />
            <ScoreRow label="News Sentiment"       value={(news_score ?? 0) * 100} format={(v) => `${v.toFixed(0)}%`} />
            <ScoreRow label="LLM Conviction"       value={llm_conviction_score ?? 0} format={(v) => `${v.toFixed(0)}/100`} />
            {rag_win_rate !== null && rag_win_rate !== undefined && (
              <ScoreRow label="RAG Win Rate"       value={rag_win_rate * 100} format={(v) => `${v.toFixed(0)}%`} />
            )}
            <div className="mt-2 text-xs text-gray-500">
              R:R Ratio: <span className="text-white font-mono">{risk_reward?.toFixed(2)}x</span>
            </div>
          </Section>

          {/* Entry Plan */}
          <Section icon={TrendingUp} title="Entry Plan">
            <div className="grid grid-cols-4 gap-2 text-xs text-center">
              {[
                { label: "Entry", value: entry_price, pct: null,    color: "text-accent" },
                { label: "Stop",  value: stop_price,  pct: -stop_pct, color: "text-bear"  },
                { label: "T1",    value: t1_price,    pct: t1_pct,  color: "text-bull"   },
                { label: "T2",    value: t2_price,    pct: t2_pct,  color: "text-bull"   },
              ].map(({ label, value, pct, color }) => (
                <div key={label} className="bg-surface rounded-lg p-2">
                  <div className="text-gray-500 mb-0.5">{label}</div>
                  <div className={`font-mono font-semibold ${color}`}>${value?.toFixed(2)}</div>
                  {pct !== null && pct !== undefined && (
                    <div className="text-gray-500">{pct > 0 ? "+" : ""}{pct?.toFixed(1)}%</div>
                  )}
                </div>
              ))}
            </div>
            {t3_price && (
              <div className="mt-2 text-xs text-gray-500">
                T3 (runner): <span className="text-bull font-mono">${t3_price?.toFixed(2)}</span>
                {" "}(+{t3_pct?.toFixed(1)}%)
              </div>
            )}
          </Section>

          {/* Options Intelligence */}
          <Section icon={BarChart2} title="Options Intelligence">
            <div className="grid grid-cols-3 gap-2 text-xs">
              {[
                { label: "IV Rank",    value: iv_rank != null   ? `${iv_rank?.toFixed(0)}%` : "—" },
                { label: "HV20",       value: hv20 != null      ? `${(hv20 * 100).toFixed(1)}%` : "—" },
                { label: "PCR Trend",  value: pcr_trend != null ? pcr_trend?.toFixed(2) : "—" },
                { label: "GEX +ve",    value: gex_positive      ? "Yes" : "No" },
                { label: "RSI (14)",   value: rsi_14 != null    ? rsi_14?.toFixed(1) : "—" },
                { label: "RS vs SPY",  value: rs_vs_spy != null ? rs_vs_spy?.toFixed(2) : "—" },
              ].map(({ label, value }) => (
                <div key={label} className="bg-surface rounded-lg p-2">
                  <div className="text-gray-500 mb-0.5">{label}</div>
                  <div className="font-mono font-semibold text-white">{value}</div>
                </div>
              ))}
            </div>
          </Section>

          {/* LLM Thesis */}
          {llm_thesis && (
            <Section icon={BookOpen} title="LLM Trade Thesis">
              <p className="text-sm text-gray-300 leading-relaxed whitespace-pre-wrap">{llm_thesis}</p>
            </Section>
          )}

          {/* RAG Summary */}
          {rag_summary && (
            <Section icon={BookOpen} title="Historical Pattern Match (RAG)">
              <p className="text-xs text-gray-400 font-mono leading-relaxed whitespace-pre-wrap bg-surface rounded-lg p-3">
                {rag_summary}
              </p>
            </Section>
          )}

          {/* News */}
          {news_summary && (
            <Section icon={Newspaper} title="Recent News">
              <p className="text-sm text-gray-400 leading-relaxed">{news_summary}</p>
            </Section>
          )}
        </div>
      </div>
    </div>
  );
}
