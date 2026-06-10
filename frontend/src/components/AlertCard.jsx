/**
 * Single alert card — shows symbol, entry tier, stop/targets,
 * ML win prob, conviction score, and LLM thesis.
 */
import { TrendingUp, Shield, Target, BookOpen } from "lucide-react";

const TIER_CONFIG = {
  1: { label: "Tier 1 · Enter at Open",       color: "text-bull bg-bull/10 border-bull/30"     },
  2: { label: "Tier 2 · Wait 15min Confirm",  color: "text-warn bg-warn/10 border-warn/30"     },
  3: { label: "Tier 3 · Skip Gap",            color: "text-bear bg-bear/10 border-bear/30"     },
};

function ConvictionBar({ value }) {
  const pct = Math.min(100, Math.max(0, value));
  const color = pct >= 70 ? "bg-bull" : pct >= 50 ? "bg-warn" : "bg-bear";
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-1.5 bg-border rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono w-8 text-right">{pct}</span>
    </div>
  );
}

export default function AlertCard({ alert, onClick }) {
  const {
    symbol, entry_price, stop_price, t1_price, t2_price, t3_price,
    stop_pct, t1_pct, t2_pct, t3_pct,
    ml_win_prob, conviction, risk_reward,
    entry_tier, tier_label,
    llm_thesis, news_summary,
    rag_win_rate, rag_avg_return, rag_best, rag_worst, rag_matches,
  } = alert;

  const hasRag = rag_matches > 0 && rag_win_rate != null;

  const tier = TIER_CONFIG[entry_tier] ?? TIER_CONFIG[2];
  const probColor = ml_win_prob >= 0.70 ? "text-bull" : ml_win_prob >= 0.60 ? "text-warn" : "text-bear";

  return (
    <div
      className="bg-panel border border-border rounded-xl p-4 cursor-pointer hover:border-accent/50 transition-colors"
      onClick={() => onClick?.(alert)}
    >
      {/* Header */}
      <div className="flex items-start justify-between mb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xl font-bold text-white">{symbol}</span>
            <span className={`text-xs px-2 py-0.5 rounded-full border ${tier.color}`}>
              {tier.label}
            </span>
          </div>
          <div className="text-sm text-gray-400 mt-0.5">
            Entry ~<span className="text-white font-mono">${entry_price?.toFixed(2)}</span>
          </div>
        </div>

        <div className="text-right">
          <div className={`text-2xl font-bold font-mono ${probColor}`}>
            {(ml_win_prob * 100).toFixed(0)}%
          </div>
          <div className="text-xs text-gray-500">ML Win Prob</div>
        </div>
      </div>

      {/* Conviction */}
      <div className="mb-3">
        <div className="flex justify-between text-xs text-gray-500 mb-1">
          <span>Conviction</span>
          <span>R:R {risk_reward?.toFixed(1)}x</span>
        </div>
        <ConvictionBar value={conviction} />
      </div>

      {/* Stop + Targets */}
      <div className="grid grid-cols-4 gap-1.5 mb-3 text-xs">
        <div className="bg-bear/10 border border-bear/20 rounded-lg p-2 text-center">
          <div className="flex items-center justify-center gap-1 text-bear mb-1">
            <Shield size={10} /> Stop
          </div>
          <div className="font-mono font-semibold text-bear">${stop_price?.toFixed(2)}</div>
          <div className="text-gray-500">-{stop_pct?.toFixed(1)}%</div>
        </div>
        {[
          { price: t1_price, pct: t1_pct, label: "T1" },
          { price: t2_price, pct: t2_pct, label: "T2" },
          { price: t3_price, pct: t3_pct, label: "T3" },
        ].map(({ price, pct, label }) => (
          <div key={label} className="bg-bull/10 border border-bull/20 rounded-lg p-2 text-center">
            <div className="flex items-center justify-center gap-1 text-bull mb-1">
              <Target size={10} /> {label}
            </div>
            <div className="font-mono font-semibold text-bull">${price?.toFixed(2)}</div>
            <div className="text-gray-500">+{pct?.toFixed(1)}%</div>
          </div>
        ))}
      </div>

      {/* RAG Aggregate */}
      {hasRag && (
        <div className="mb-3 bg-surface rounded-lg px-3 py-2 border border-border">
          <div className="flex items-center gap-1.5 text-xs text-gray-500 mb-2">
            <BookOpen size={10} />
            <span>RAG · {rag_matches} similar patterns</span>
          </div>
          <div className="grid grid-cols-4 gap-1.5 text-xs text-center">
            <div>
              <div className="text-gray-500 mb-0.5">Win Rate</div>
              <div className={`font-mono font-semibold ${rag_win_rate >= 0.7 ? "text-bull" : rag_win_rate >= 0.5 ? "text-warn" : "text-bear"}`}>
                {(rag_win_rate * 100).toFixed(0)}%
              </div>
            </div>
            <div>
              <div className="text-gray-500 mb-0.5">Avg Ret</div>
              <div className={`font-mono font-semibold ${rag_avg_return >= 0 ? "text-bull" : "text-bear"}`}>
                {rag_avg_return >= 0 ? "+" : ""}{(rag_avg_return * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-gray-500 mb-0.5">Best</div>
              <div className="font-mono font-semibold text-bull">
                +{(rag_best * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-gray-500 mb-0.5">Worst</div>
              <div className="font-mono font-semibold text-bear">
                {(rag_worst * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      )}

      {/* LLM Thesis (truncated) */}
      {llm_thesis && (
        <p className="text-xs text-gray-400 line-clamp-2 leading-relaxed">
          {llm_thesis}
        </p>
      )}
    </div>
  );
}
