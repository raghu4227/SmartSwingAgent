/**
 * Historical win rate panel — shows aggregate stats from cached pipeline runs.
 */
import { useFetch } from "../hooks/useApi";
import { Award, TrendingUp, BarChart2 } from "lucide-react";

export default function WinRatePanel() {
  const { data, loading, error } = useFetch("/win-rate");

  if (loading) return <div className="h-32 animate-pulse rounded-xl bg-panel" />;
  if (error || !data) return null;
  if (data.message) return (
    <div className="bg-panel border border-border rounded-xl p-4 text-gray-500 text-sm">
      {data.message}
    </div>
  );

  return (
    <div className="bg-panel border border-border rounded-xl p-4">
      <div className="flex items-center gap-2 mb-4">
        <Award size={16} className="text-accent" />
        <span className="font-semibold text-sm">Today's Aggregate Stats</span>
        <span className="ml-auto text-xs text-gray-500">{data.as_of}</span>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <Stat
          icon={BarChart2}
          label="Total Alerts"
          value={data.total_alerts}
        />
        <Stat
          icon={TrendingUp}
          label="Avg Win Prob"
          value={`${(data.avg_ml_win_prob * 100).toFixed(0)}%`}
          color={data.avg_ml_win_prob >= 0.65 ? "text-bull" : "text-warn"}
        />
        <Stat
          icon={Award}
          label="Avg Conviction"
          value={`${data.avg_conviction?.toFixed(0)}/100`}
          color={data.avg_conviction >= 70 ? "text-bull" : "text-warn"}
        />
        <Stat
          label="Avg R:R"
          value={`${data.avg_rr?.toFixed(2)}x`}
          color={data.avg_rr >= 2.5 ? "text-bull" : "text-warn"}
        />
      </div>

      <div className="mt-3 text-xs text-gray-600">
        Regime: <span className="text-gray-400">{data.regime}</span>
      </div>
    </div>
  );
}

function Stat({ icon: Icon, label, value, color = "text-white" }) {
  return (
    <div className="bg-surface rounded-lg p-3">
      <div className="text-xs text-gray-500 mb-1 flex items-center gap-1">
        {Icon && <Icon size={10} />} {label}
      </div>
      <div className={`text-lg font-bold font-mono ${color}`}>{value}</div>
    </div>
  );
}
