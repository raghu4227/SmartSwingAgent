/**
 * SmartSwingAgent Dashboard
 * React 19 + Vite + Tailwind CSS
 */
import { useState } from "react";
import { useFetch, postRefresh } from "./hooks/useApi";
import RegimeBadge  from "./components/RegimeBadge.jsx";
import AlertCard    from "./components/AlertCard.jsx";
import AlertDetail  from "./components/AlertDetail.jsx";
import WinRatePanel from "./components/WinRatePanel.jsx";
import RAGStatus    from "./components/RAGStatus.jsx";
import { RefreshCw, Zap, Clock, AlertCircle } from "lucide-react";

function Spinner() {
  return (
    <div className="flex items-center justify-center h-40">
      <div className="w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin" />
    </div>
  );
}

function EmptyState({ regime }) {
  const isBear = regime === "BEAR" || regime === "HIGH_VOL";
  return (
    <div className="flex flex-col items-center justify-center h-48 text-center">
      <AlertCircle size={32} className={isBear ? "text-bear mb-3" : "text-gray-600 mb-3"} />
      {isBear ? (
        <>
          <p className="font-semibold text-gray-300">Pipeline Halted</p>
          <p className="text-sm text-gray-500 mt-1">
            No long alerts in {regime} regime — protecting capital.
          </p>
        </>
      ) : (
        <>
          <p className="font-semibold text-gray-300">No alerts yet today</p>
          <p className="text-sm text-gray-500 mt-1">
            Pipeline runs at 3:45pm ET · Use Refresh to run now.
          </p>
        </>
      )}
    </div>
  );
}

export default function App() {
  const [selectedAlert, setSelectedAlert] = useState(null);
  const [refreshing,    setRefreshing]    = useState(false);
  const [refreshMsg,    setRefreshMsg]    = useState("");

  // Polls every 5 minutes so new alerts appear automatically after pipeline runs
  const { data, loading, error, refetch } = useFetch("/alerts", 5 * 60 * 1000);

  const handleRefresh = async () => {
    setRefreshing(true);
    setRefreshMsg("Pipeline started…");
    try {
      await postRefresh();
      // Poll for result — wait 30s then re-fetch
      setTimeout(async () => {
        await refetch();
        setRefreshMsg("Done!");
        setTimeout(() => setRefreshMsg(""), 3000);
        setRefreshing(false);
      }, 30_000);
    } catch {
      setRefreshMsg("Error starting pipeline.");
      setRefreshing(false);
    }
  };

  const alerts  = data?.alerts  ?? [];
  const asOf    = data?.as_of   ?? "";
  const regime  = data?.regime  ?? "";
  const stats   = data?.stats   ?? {};

  // Sort: conviction desc
  const sorted = [...alerts].sort((a, b) => b.conviction - a.conviction);

  return (
    <div className="min-h-screen bg-surface text-gray-100">
      {/* Nav */}
      <header className="border-b border-border px-6 py-3 flex items-center gap-3 sticky top-0 z-40 bg-surface/95 backdrop-blur">
        <Zap size={20} className="text-accent" />
        <span className="font-bold text-lg">SmartSwingAgent</span>

        <div className="ml-auto flex items-center gap-3">
          <RAGStatus />

          {asOf && (
            <div className="flex items-center gap-1.5 text-xs text-gray-500">
              <Clock size={11} /> {asOf}
            </div>
          )}

          <button
            onClick={handleRefresh}
            disabled={refreshing}
            className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full
                       border border-accent/40 text-accent hover:bg-accent/10
                       transition-colors disabled:opacity-50"
          >
            <RefreshCw size={12} className={refreshing ? "animate-spin" : ""} />
            {refreshing ? "Running…" : "Refresh"}
          </button>
        </div>
      </header>

      {refreshMsg && (
        <div className="bg-accent/20 border-b border-accent/30 px-6 py-2 text-xs text-accent">
          {refreshMsg}
        </div>
      )}

      <main className="max-w-6xl mx-auto px-4 py-6 grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-6">
        {/* Left sidebar */}
        <aside className="space-y-4">
          <RegimeBadge />
          <WinRatePanel />

          {/* Pipeline Stats */}
          {stats.total_in_universe > 0 && (
            <div className="bg-panel border border-border rounded-xl p-4 text-xs space-y-2">
              <div className="font-semibold text-sm mb-2 text-gray-300">Pipeline Stats</div>
              <StatRow label="Universe"     value={stats.total_in_universe} />
              <StatRow label="ML Candidates" value={stats.ml_candidates}   />
              <StatRow label="Alerts"        value={stats.alerts_generated} />
            </div>
          )}
        </aside>

        {/* Alerts grid */}
        <section>
          <div className="flex items-center justify-between mb-4">
            <h1 className="font-bold text-xl">
              Today's Alerts
              {alerts.length > 0 && (
                <span className="ml-2 text-sm font-normal text-gray-400">
                  ({alerts.length} trade{alerts.length !== 1 ? "s" : ""})
                </span>
              )}
            </h1>
          </div>

          {loading ? (
            <Spinner />
          ) : error ? (
            <div className="text-bear text-sm bg-bear/10 border border-bear/30 rounded-xl p-4">
              {error} — Is the backend running?
            </div>
          ) : alerts.length === 0 ? (
            <EmptyState regime={regime} />
          ) : (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              {sorted.map((alert) => (
                <AlertCard
                  key={alert.symbol}
                  alert={alert}
                  onClick={setSelectedAlert}
                />
              ))}
            </div>
          )}
        </section>
      </main>

      {/* Detail overlay */}
      {selectedAlert && (
        <AlertDetail
          alert={selectedAlert}
          onClose={() => setSelectedAlert(null)}
        />
      )}
    </div>
  );
}

function StatRow({ label, value }) {
  return (
    <div className="flex justify-between text-gray-400">
      <span>{label}</span>
      <span className="font-mono text-white">{value?.toLocaleString() ?? "—"}</span>
    </div>
  );
}
