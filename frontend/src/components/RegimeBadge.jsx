/**
 * Shows current market regime with color coding + key metrics.
 * Auto-refreshes every 15 minutes.
 */
import { useFetch } from "../hooks/useApi";
import { TrendingUp, TrendingDown, Activity, Minus, RotateCcw } from "lucide-react";

const REGIME_CONFIG = {
  BULL:     { color: "text-bull border-bull/30 bg-bull/10",    icon: TrendingUp,   label: "Bull Market"      },
  RECOVERY: { color: "text-green-400 border-green-400/30 bg-green-400/10", icon: RotateCcw, label: "Recovery" },
  SIDEWAYS: { color: "text-warn border-warn/30 bg-warn/10",    icon: Minus,        label: "Sideways"         },
  HIGH_VOL: { color: "text-orange-400 border-orange-400/30 bg-orange-400/10", icon: Activity, label: "High Volatility" },
  BEAR:     { color: "text-bear border-bear/30 bg-bear/10",    icon: TrendingDown, label: "Bear Market"      },
};

export default function RegimeBadge() {
  const { data, loading, error } = useFetch("/regime", 15 * 60 * 1000);

  if (loading) return <div className="h-28 animate-pulse rounded-xl bg-panel" />;
  if (error)   return <div className="text-bear text-sm">Regime unavailable</div>;

  const cfg  = REGIME_CONFIG[data.regime] ?? REGIME_CONFIG.SIDEWAYS;
  const Icon = cfg.icon;

  return (
    <div className={`rounded-xl border p-4 ${cfg.color}`}>
      <div className="flex items-center gap-2 mb-3">
        <Icon size={18} />
        <span className="font-semibold text-lg">{cfg.label}</span>
        {!data.fire_alerts && (
          <span className="ml-auto text-xs bg-bear/20 text-bear px-2 py-0.5 rounded-full">
            Alerts Halted
          </span>
        )}
        {data.fire_alerts && (
          <span className="ml-auto text-xs bg-bull/20 text-bull px-2 py-0.5 rounded-full">
            Alerts Active
          </span>
        )}
      </div>

      <p className="text-sm opacity-80 mb-3">{data.description}</p>

      <div className="grid grid-cols-3 gap-2 text-xs">
        <Metric label="SPY" value={data.spy_close?.toFixed(2)} prefix="$" />
        <Metric label="VIX" value={data.vix?.toFixed(2)} />
        <Metric label="ADX" value={data.adx?.toFixed(1)} />
        <Metric label="SMA50"  value={data.spy_sma50?.toFixed(2)}  prefix="$" />
        <Metric label="SMA200" value={data.spy_sma200?.toFixed(2)} prefix="$" />
        <Metric label="Pos Size" value={data.position_size ? `${data.position_size}%` : "—"} />
      </div>

      <p className="text-xs opacity-40 mt-2">As of {data.as_of} · updates every 15 min</p>
    </div>
  );
}

function Metric({ label, value, prefix = "" }) {
  return (
    <div className="bg-black/20 rounded-lg p-2">
      <div className="opacity-60">{label}</div>
      <div className="font-mono font-semibold">{prefix}{value ?? "—"}</div>
    </div>
  );
}
