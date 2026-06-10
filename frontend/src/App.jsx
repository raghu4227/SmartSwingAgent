/**
 * SmartSwingAgent Dashboard — 3-tab beginner-friendly redesign
 * Tabs: Today's Picks | My Trades | My History
 */
import { useState, useEffect } from "react";
import { useFetch, postRefresh, postRestart, postBackfill, getBackfillStatus, postRagRebuild, getRagRebuildStatus, postMarketDataRefresh, getMarketDataStatus, postEntryCheck, postBacktestRun, getBacktestStatus, postModelTrain, postBearTrain, getTrainStatus, postComputeOutcomes, getModelDrift, postRagBackfillWinrates, getRagWinrateStatus, deleteAlertsForDate } from "./hooks/useApi";
import { usePortfolio }     from "./hooks/usePortfolio";
import { useActiveTrades }  from "./hooks/useActiveTrades";
import RegimeBanner    from "./components/RegimeBanner.jsx";
import SectorWeather  from "./components/SectorWeather.jsx";
import PositionSizer  from "./components/PositionSizer.jsx";
import PickCard       from "./components/PickCard.jsx";
import MyTrades       from "./components/MyTrades.jsx";
import Scorecard      from "./components/Scorecard.jsx";
import AlertDetail    from "./components/AlertDetail.jsx";
import TradeGuide        from "./components/TradeGuide.jsx";
import RAGStatus          from "./components/RAGStatus.jsx";
import DataHealthBanner   from "./components/DataHealthBanner.jsx";
import { RefreshCw, Zap, Clock, AlertCircle, DatabaseZap, Power } from "lucide-react";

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
          <p className="font-semibold text-gray-300">No Picks Today</p>
          <p className="text-sm text-gray-500 mt-1">
            The market is too risky right now. Wait for better conditions.
          </p>
        </>
      ) : (
        <>
          <p className="font-semibold text-gray-300">No picks yet today</p>
          <p className="text-sm text-gray-500 mt-1">
            Pipeline runs at 3:45pm ET · Use Refresh to run now.
          </p>
        </>
      )}
    </div>
  );
}

const TABS = [
  { id: "picks",   label: "🎯 Today's Picks",        desc: "Stocks the AI likes today" },
  { id: "trades",  label: "📊 My Open Trades",        desc: "Trades I'm currently in" },
  { id: "history", label: "🏆 My Results",            desc: "How my past trades did" },
  { id: "guide",   label: "📖 Trade Guide",           desc: "How to pick winners" },
];

export default function App() {
  const [tab,           setTab]           = useState("picks");
  const [selectedAlert, setSelectedAlert] = useState(null);
  const [refreshing,    setRefreshing]    = useState(false);
  const [refreshMsg,    setRefreshMsg]    = useState("");
  const [backfilling,   setBackfilling]   = useState(false);
  const [backfillMsg,   setBackfillMsg]   = useState("");
  const [restarting,        setRestarting]        = useState(false);
  const [marketRefreshing,  setMarketRefreshing]  = useState(false);
  const [ragRebuilding,     setRagRebuilding]     = useState(false);
  const [ragMsg,            setRagMsg]            = useState("");
  const [entryChecking,     setEntryChecking]     = useState(false);
  const [entryMsg,          setEntryMsg]          = useState("");
  const [backtestRunning,   setBacktestRunning]   = useState(false);
  const [backtestMsg,       setBacktestMsg]       = useState("");
  const [outcomesRunning,   setOutcomesRunning]   = useState(false);
  const [outcomesMsg,       setOutcomesMsg]       = useState("");
  const [training,          setTraining]          = useState(false);
  const [trainMsg,          setTrainMsg]          = useState("");
  const [trainPct,          setTrainPct]          = useState(0);
  const [trainDetail,       setTrainDetail]       = useState("");
  const [maintenanceOpen,   setMaintenanceOpen]   = useState(false);
  const [driftStatus,       setDriftStatus]       = useState(null);
  const [ragWinrateBF,      setRagWinrateBF]      = useState(false);
  const [ragWinrateMsg,     setRagWinrateMsg]     = useState("");

  const { data, loading, error, refetch } = useFetch("/alerts", 5 * 60 * 1000);

  // Fetch drift status on load and after every backfill/retrain
  useEffect(() => {
    getModelDrift().then(d => setDriftStatus(d)).catch(() => {});
  }, []);
  const portfolio     = usePortfolio();
  const activeTrades  = useActiveTrades();

  const handleRagRebuild = async () => {
    setRagRebuilding(true);
    setRagMsg("Rebuilding RAG patterns…");
    try {
      await postRagRebuild();
      const poll = setInterval(async () => {
        const s = await getRagRebuildStatus();
        if (!s.running) {
          clearInterval(poll);
          setRagRebuilding(false);
          if (s.done && !s.error) {
            setRagMsg(`RAG done — ${s.indexed?.toLocaleString()} patterns indexed`);
          } else {
            setRagMsg(s.error ? `RAG error: ${s.error}` : "RAG rebuild complete");
          }
          setTimeout(() => setRagMsg(""), 8000);
        }
      }, 4000);
    } catch {
      setRagMsg("Failed to start RAG rebuild.");
      setRagRebuilding(false);
    }
  };

  const handleRagBackfillWinrates = async () => {
    setRagWinrateBF(true);
    setRagWinrateMsg("Starting RAG win-rate backfill…");
    try {
      await postRagBackfillWinrates(180);
      const poll = setInterval(async () => {
        const s = await getRagWinrateStatus();
        const detail = s.pct > 0 ? ` (${s.pct}%)` : "";
        setRagWinrateMsg((s.step || "running…") + detail);
        if (!s.running) {
          clearInterval(poll);
          setRagWinrateBF(false);
          if (s.done && !s.error) {
            setRagWinrateMsg(`✅ Done — ${s.updated?.toLocaleString()} rows updated`);
          } else {
            setRagWinrateMsg(s.error ? `❌ ${s.error}` : "RAG win-rate backfill complete");
          }
          setTimeout(() => setRagWinrateMsg(""), 10000);
        }
      }, 5000);
    } catch {
      setRagWinrateMsg("Failed to start RAG win-rate backfill.");
      setRagWinrateBF(false);
    }
  };

  const handleBackfill = async (force = false) => {
    setBackfilling(true);
    setBackfillMsg(force ? "Force reprocessing all dates (fixing prices)…" : "Starting resumable backfill…");
    try {
      await postBackfill(400, force);  // all available dates, resumes from checkpoint (or force all)
      const poll = setInterval(async () => {
        const s = await getBackfillStatus();
        const progress = s.total > 0 ? ` (${s.processed}/${s.total})` : "";
        setBackfillMsg((s.step || "running…") + progress);
        if (!s.running) {
          clearInterval(poll);
          setBackfilling(false);
          if (s.done) {
            setBackfillMsg(`Done — ${s.processed ?? 0} dates, ${s.alerts ?? 0} new alerts. Starting RAG rebuild…`);
            await refetch();
            // Auto-trigger RAG rebuild so new alerts are indexed
            setTimeout(() => {
              setBackfillMsg("");
              handleRagRebuild();
            }, 2000);
          } else {
            setBackfillMsg(`Error: ${s.error}`);
            setTimeout(() => setBackfillMsg(""), 8000);
          }
        }
      }, 3000);
    } catch {
      setBackfillMsg("Failed to start backfill.");
      setBackfilling(false);
    }
  };

  const handleRestart = async () => {
    setRestarting(true);
    try {
      await postRestart();
      await refetch();
    } finally {
      setRestarting(false);
    }
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    setRefreshMsg("Pipeline started…");
    try {
      await postRefresh();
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

  const handleMarketRefresh = async () => {
    setMarketRefreshing(true);
    try {
      await postMarketDataRefresh();
      const poll = setInterval(async () => {
        const s = await getMarketDataStatus();
        if (!s.running) {
          clearInterval(poll);
          setMarketRefreshing(false);
          if (s.done) await refetch();
        }
      }, 3000);
    } catch {
      setMarketRefreshing(false);
    }
  };

  const handleTrain = async (bearOnly = false) => {
    setTraining(true);
    setTrainPct(1);
    setTrainDetail("");
    setTrainMsg(bearOnly ? "Bear model training started…" : "Bull model training started…");
    try {
      await (bearOnly ? postBearTrain() : postModelTrain());
      const poll = setInterval(async () => {
        try {
          const s = await getTrainStatus();
          if (!s || typeof s !== "object") return; // guard bad response
          const phase = s.phase || "";
          const pct   = typeof s.pct === "number" ? s.pct : (s.running ? trainPct : 100);
          setTrainPct(pct);
          setTrainDetail(s.detail || "");
          if (phase) setTrainMsg(
            phase === "complete"
              ? `✅ Done! AUC: ${(s.auc || s.bear_auc || 0).toFixed(3)} · ${s.feature_count} features`
              : phase === "error"
              ? `❌ Error: ${s.error || "Unknown — check backend logs"}`
              : phase
          );
          if (!s.running) {
            clearInterval(poll);
            setTraining(false);
            // Refresh drift status after retraining — new model = new reference
            getModelDrift().then(d => setDriftStatus(d)).catch(() => {});
            if (phase !== "complete" && phase !== "error") {
              // Status was interrupted — check model file age as fallback
              const ageH = s.bull_model_age_hours ?? s.bear_model_age_hours;
              if (ageH != null && ageH < 2) {
                setTrainMsg(`✅ Model file updated ${ageH.toFixed(1)}h ago — training likely completed! Reload picks.`);
              } else if (s.bull_model_exists || s.bear_model_exists) {
                setTrainMsg("⚠️ Server restarted during training — training was interrupted. Please retrain.");
              } else {
                setTrainMsg("⚠️ Server restarted — training interrupted. Please retrain.");
              }
            }
            setTimeout(() => { setTrainMsg(""); setTrainPct(0); setTrainDetail(""); }, 30000);
          }
        } catch {
          // Network blip — keep polling, don't clear interval
        }
      }, 5000);
    } catch {
      setTrainMsg("Failed to start training.");
      setTraining(false);
      setTrainPct(0);
    }
  };

  const handleEntryCheck = async () => {
    setEntryChecking(true);
    setEntryMsg("Checking live prices…");
    try {
      const result = await postEntryCheck();
      if (result.status === "updated") {
        const skip = result.skip_gap ?? 0;
        const wait = result.wait_confirm ?? 0;
        const go   = result.enter_now ?? 0;
        setEntryMsg(`Entry check done: ${go} Enter Now · ${wait} Wait 15min · ${skip} Skip Gap`);
        await refetch();
      } else {
        setEntryMsg(result.message || "No alerts to check.");
      }
      setTimeout(() => setEntryMsg(""), 10000);
    } catch {
      setEntryMsg("Entry check failed.");
    } finally {
      setEntryChecking(false);
    }
  };

  const handleComputeOutcomes = async () => {
    setOutcomesRunning(true);
    setOutcomesMsg("Computing outcomes… (may take 10-30s)");
    try {
      const r = await postComputeOutcomes();
      if (r.status === "done") {
        setOutcomesMsg(
          r.updated > 0
            ? `✅ ${r.updated} outcomes computed. Now run Backtest Analysis.`
            : `✅ No new outcomes to compute (${r.total_with_outcomes ?? 0} already have outcomes). Ready to backtest!`
        );
      } else if (r.detail) {
        setOutcomesMsg(`❌ ${r.detail}`);
      } else {
        // Old server code still running (pre-reload) — outcomes fire in background
        setOutcomesMsg("⏳ Running in background (server not reloaded). Wait 5s then run Backtest Analysis.");
      }
    } catch {
      setOutcomesMsg("❌ Request failed — check backend logs.");
    } finally {
      setOutcomesRunning(false);
      setTimeout(() => setOutcomesMsg(""), 15000);
    }
  };

  const handleAnalyzePerformance = async () => {
    // Step 1: compute outcomes
    setOutcomesRunning(true);
    setOutcomesMsg("Step 1/2: Computing outcomes…");
    try {
      const r = await postComputeOutcomes();
      const total = r.total_with_outcomes ?? r.updated ?? 0;
      setOutcomesMsg(`Step 2/2: Running backtest on ${total} trades…`);
    } catch {
      setOutcomesMsg("❌ Outcome computation failed — check backend logs.");
      setOutcomesRunning(false);
      return;
    }
    setOutcomesRunning(false);
    // Step 2: backtest (reuses existing handler which manages its own state)
    await handleBacktest();
    setOutcomesMsg("");
  };

  const handleBacktest = async () => {
    setBacktestRunning(true);
    setBacktestMsg("Running backtest analysis…");
    try {
      await postBacktestRun(365);
      const poll = setInterval(async () => {
        try {
          const s = await getBacktestStatus();
          if (!s || typeof s !== "object") return; // guard bad response
          if (!s.running) {
            clearInterval(poll);
            setBacktestRunning(false);
            if (s.done) {
              setBacktestMsg(`✅ Backtest done: ${s.total_trades ?? 0} trades · ${(((s.win_rate ?? 0) * 100)).toFixed(1)}% win rate`);
            } else {
              const errMsg = s.error || "Insufficient data or check backend logs";
              setBacktestMsg(`❌ Backtest: ${errMsg}`);
            }
            setTimeout(() => setBacktestMsg(""), 15000);
          }
        } catch {
          // Network blip — keep polling
        }
      }, 3000);
    } catch {
      setBacktestMsg("Backtest failed to start.");
      setBacktestRunning(false);
    }
  };

  const handleAddTrade = (alert, shares) => {
    activeTrades.addTrade(alert, shares);
    setTab("trades");
  };

  const alerts          = data?.alerts          ?? [];
  const bearAlerts      = data?.bear_alerts     ?? [];
  const fallbackAlerts  = data?.fallback_alerts ?? [];
  const asOf            = data?.as_of           ?? "";
  const fallbackDate    = data?.fallback_date   ?? "";
  const regime          = data?.regime          ?? "";
  const regimePlain     = data?.regime_plain    ?? "";
  const regimeDescPlain = data?.regime_desc_plain ?? "";
  const isStale         = data?.stale            ?? false;
  const sectorWeather   = data?.sector_weather   ?? [];
  const isTransitioning   = data?.is_transitioning   ?? false;
  const isValueRotating   = data?.is_value_rotating   ?? false;
  const calendarRiskToday = data?.calendar_risk_today ?? false;
  const calendarRiskReason= data?.calendar_risk_reason ?? "";

  // Use today's alerts if available, otherwise show yesterday's with a banner
  const displayAlerts   = alerts.length > 0 ? alerts : fallbackAlerts;
  const isFallback      = alerts.length === 0 && fallbackAlerts.length > 0;

  const sorted     = [...displayAlerts].sort((a, b) => (b.stars ?? 0) - (a.stars ?? 0) || b.ml_win_prob - a.ml_win_prob);
  const sortedBear = [...bearAlerts].sort((a, b) => b.ml_win_prob - a.ml_win_prob);

  return (
    <div className="min-h-screen bg-surface text-gray-100">
      {/* Nav */}
      <header className="border-b border-border px-4 py-3 flex items-center gap-3 sticky top-0 z-40 bg-surface/95 backdrop-blur">
        <Zap size={20} className="text-accent" />
        <span className="font-bold text-lg">SmartSwingAgent</span>

        {/* Tab switcher */}
        <div className="flex items-center gap-1 bg-panel border border-border rounded-lg p-1 ml-2">
          {TABS.map(({ id, label, desc }) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              title={desc}
              className={`text-xs px-3 py-1.5 rounded transition-colors whitespace-nowrap
                ${tab === id ? "bg-accent text-white" : "text-gray-400 hover:text-white"}`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="ml-auto flex items-center gap-2">
          <RAGStatus />

          {asOf && (
            <div className="flex items-center gap-1.5 text-xs text-gray-500">
              <Clock size={11} /> {asOf}
            </div>
          )}

          {/* Check Entry — use at market open */}
          <button
            onClick={handleEntryCheck}
            disabled={entryChecking || refreshing}
            title="Fetch live prices and update BUY/WAIT/SKIP instructions — use at market open"
            className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full
                       border border-green-500/40 text-green-400 hover:bg-green-500/10
                       transition-colors disabled:opacity-50"
          >
            <Clock size={12} className={entryChecking ? "animate-pulse" : ""} />
            {entryChecking ? "Checking…" : "Check Entry"}
          </button>

          {/* Refresh — primary daily action */}
          <button
            onClick={handleRefresh}
            disabled={refreshing || backfilling}
            className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full
                       border border-accent/40 text-accent hover:bg-accent/10
                       transition-colors disabled:opacity-50"
          >
            <RefreshCw size={12} className={refreshing ? "animate-spin" : ""} />
            {refreshing ? "Running…" : "Refresh"}
          </button>

          {/* Maintenance dropdown */}
          <div className="relative">
            <button
              onClick={() => setMaintenanceOpen(o => !o)}
              className={`relative flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full border transition-colors
                ${maintenanceOpen
                  ? "border-gray-400/60 text-gray-300 bg-gray-500/15"
                  : driftStatus?.drift_detected
                    ? "border-orange-500/60 text-orange-300 bg-orange-500/10"
                    : "border-gray-500/40 text-gray-400 hover:bg-gray-500/10"}`}
            >
              ⚙️ Maintenance
              {driftStatus?.drift_detected && (
                <span className="absolute -top-1 -right-1 w-2.5 h-2.5 rounded-full bg-orange-500 animate-pulse" />
              )}
            </button>

            {maintenanceOpen && (
              <>
                <div className="fixed inset-0 z-40" onClick={() => setMaintenanceOpen(false)} />
                <div className="absolute right-0 top-full mt-2 z-50 bg-panel border border-border rounded-xl shadow-xl p-2 min-w-[230px] space-y-0.5">

                  {/* Drift status indicator */}
                  {driftStatus && (
                    <div className={`flex items-start gap-2 px-3 py-2 rounded-lg text-xs mb-1
                      ${driftStatus.drift_detected
                        ? "bg-orange-500/10 border border-orange-500/30 text-orange-300"
                        : "bg-green-500/10 border border-green-500/20 text-green-400"}`}>
                      <span className="mt-0.5 shrink-0">
                        {driftStatus.drift_detected ? "⚠️" : "✅"}
                      </span>
                      <div>
                        {driftStatus.drift_detected ? (
                          <>
                            <p className="font-semibold">Model drift detected</p>
                            <p className="text-[11px] opacity-80 mt-0.5">
                              {driftStatus.features_drifted?.length > 0
                                ? `Features drifted: ${driftStatus.features_drifted.join(", ")}`
                                : `Max PSI: ${(driftStatus.max_psi ?? 0).toFixed(2)}`}
                            </p>
                            <p className="text-[11px] opacity-70 mt-0.5">→ Retrain models below</p>
                          </>
                        ) : driftStatus.note ? (
                          <>
                            <p className="font-semibold">Drift check pending</p>
                            <p className="text-[11px] opacity-70 mt-0.5">{driftStatus.note}</p>
                          </>
                        ) : (
                          <>
                            <p className="font-semibold">Model is healthy</p>
                            <p className="text-[11px] opacity-70 mt-0.5">
                              Max PSI: {(driftStatus.max_psi ?? 0).toFixed(3)} · No retraining needed
                            </p>
                          </>
                        )}
                      </div>
                    </div>
                  )}

                  <p className="text-[10px] text-gray-600 px-2 pt-1 pb-0.5 uppercase tracking-wider">Data</p>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleBackfill(false); }}
                    disabled={backfilling || refreshing || ragRebuilding}
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-yellow-400 hover:bg-yellow-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <DatabaseZap size={12} className={backfilling ? "animate-pulse" : ""} />
                    {backfilling ? "Backfilling…" : "Backfill & Reload"}
                  </button>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleBackfill(true); }}
                    disabled={backfilling || refreshing || ragRebuilding}
                    title="Reprocesses ALL dates — fixes wrong entry prices after a data correction"
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-orange-300 hover:bg-orange-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <DatabaseZap size={12} className={backfilling ? "animate-pulse" : ""} />
                    {backfilling ? "Reprocessing…" : "Force Reprocess All"}
                  </button>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleRagRebuild(); }}
                    disabled={ragRebuilding || backfilling || refreshing}
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-purple-400 hover:bg-purple-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <DatabaseZap size={12} className={ragRebuilding ? "animate-pulse" : ""} />
                    {ragRebuilding ? "Rebuilding RAG…" : "Rebuild RAG"}
                  </button>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleRagBackfillWinrates(); }}
                    disabled={ragWinrateBF || backfilling || refreshing}
                    title="Backfill rag_win_rate for all AlertHistory rows that have NULL values"
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-teal-400 hover:bg-teal-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <DatabaseZap size={12} className={ragWinrateBF ? "animate-pulse" : ""} />
                    {ragWinrateBF ? "Updating RAG Win%…" : "Update RAG Win%"}
                  </button>

                  <div className="border-t border-border my-1" />
                  <p className="text-[10px] text-gray-600 px-2 pt-0.5 pb-0.5 uppercase tracking-wider">Models</p>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleTrain(false); }}
                    disabled={training || refreshing || backfilling}
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-orange-400 hover:bg-orange-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <RefreshCw size={12} className={training ? "animate-spin" : ""} />
                    {training ? "Training…" : "Train Bull Model"}
                  </button>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleTrain(true); }}
                    disabled={training || refreshing || backfilling}
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-red-400 hover:bg-red-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <RefreshCw size={12} className={training ? "animate-spin" : ""} />
                    {training ? "Training…" : "Train Bear Model"}
                  </button>

                  <div className="border-t border-border my-1" />
                  <p className="text-[10px] text-gray-600 px-2 pt-0.5 pb-0.5 uppercase tracking-wider">System</p>
                  <button
                    onClick={() => {
                      const d = new Date().toISOString().slice(0, 10);
                      if (!window.confirm(`Delete all AlertHistory rows for ${d}? This removes today's stale alerts.`)) return;
                      setMaintenanceOpen(false);
                      deleteAlertsForDate(d).then(r => {
                        refetch();
                      }).catch(() => {});
                    }}
                    disabled={backfilling || refreshing}
                    title="Remove today's alerts if they were generated from stale data before BestOptions was loaded"
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-red-400 hover:bg-red-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <Power size={12} />
                    Delete Today's Stale Alerts
                  </button>
                  <button
                    onClick={() => { setMaintenanceOpen(false); handleRestart(); }}
                    disabled={restarting || backfilling || refreshing}
                    className="w-full flex items-center gap-2 text-xs px-3 py-2 rounded-lg text-gray-400 hover:bg-gray-500/10 disabled:opacity-50 transition-colors text-left"
                  >
                    <Power size={12} className={restarting ? "animate-pulse" : ""} />
                    {restarting ? "Restarting…" : "Restart Server"}
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      </header>

      {/* Data health banner — shown when tables are stale */}
      <DataHealthBanner />

      {/* Status messages */}
      {refreshMsg && (
        <div className="bg-accent/20 border-b border-accent/30 px-6 py-2 text-xs text-accent">
          {refreshMsg}
        </div>
      )}
      {backfillMsg && (
        <div className="bg-yellow-500/15 border-b border-yellow-500/30 px-6 py-2 text-xs text-yellow-400 flex items-center gap-2">
          {backfilling && <DatabaseZap size={11} className="animate-pulse shrink-0" />}
          {backfillMsg}
        </div>
      )}
      {ragMsg && (
        <div className="bg-purple-500/15 border-b border-purple-500/30 px-6 py-2 text-xs text-purple-400 flex items-center gap-2">
          {ragRebuilding && <DatabaseZap size={11} className="animate-pulse shrink-0" />}
          {ragMsg}
        </div>
      )}
      {ragWinrateMsg && (
        <div className="bg-teal-500/15 border-b border-teal-500/30 px-6 py-2 text-xs text-teal-400 flex items-center gap-2">
          {ragWinrateBF && <DatabaseZap size={11} className="animate-pulse shrink-0" />}
          {ragWinrateMsg}
        </div>
      )}
      {trainMsg && (
        <div className="bg-orange-500/15 border-b border-orange-500/30 px-4 py-2 text-xs text-orange-400">
          <div className="flex items-center gap-2 mb-1">
            {training && <RefreshCw size={11} className="animate-spin shrink-0" />}
            <span className="font-medium">{trainMsg}</span>
            {training && trainPct > 0 && (
              <span className="ml-auto text-orange-300 tabular-nums">{trainPct}%</span>
            )}
          </div>
          {training && trainPct > 0 && (
            <div className="w-full bg-orange-900/40 rounded-full h-1.5 overflow-hidden">
              <div
                className="h-1.5 rounded-full bg-orange-400 transition-all duration-700"
                style={{ width: `${trainPct}%` }}
              />
            </div>
          )}
          {training && trainDetail && (
            <div className="mt-0.5 text-orange-300/70 truncate">{trainDetail}</div>
          )}
        </div>
      )}
      {entryMsg && (
        <div className="bg-green-500/15 border-b border-green-500/30 px-6 py-2 text-xs text-green-400 flex items-center gap-2">
          <Clock size={11} className="shrink-0" />
          {entryMsg}
        </div>
      )}
      {backtestMsg && (
        <div className="bg-blue-500/15 border-b border-blue-500/30 px-6 py-2 text-xs text-blue-400 flex items-center gap-2">
          {backtestRunning && <RefreshCw size={11} className="animate-spin shrink-0" />}
          {backtestMsg}
        </div>
      )}

      <main className="w-full max-w-[1600px] mx-auto px-4 py-6">
        {/* ── Picks Tab ─────────────────────────────────────────────────── */}
        {tab === "picks" && (
          <div className="space-y-4">
            <RegimeBanner
              regime={regime}
              regimePlain={regimePlain}
              regimeDescPlain={regimeDescPlain}
            />
            <PositionSizer
              settings={portfolio.settings}
              updateSettings={portfolio.updateSettings}
              riskDollars={portfolio.riskDollars}
            />

            <SectorWeather
              sectors={sectorWeather}
              isTransitioning={isTransitioning}
              isValueRotating={isValueRotating}
              onRefresh={handleMarketRefresh}
              refreshing={marketRefreshing}
            />

            <div className="flex items-center justify-between">
              <h1 className="font-bold text-xl">
                {isFallback ? `Yesterday's Picks` : "Today's Picks"}
                {displayAlerts.length > 0 && (
                  <span className="ml-2 text-sm font-normal text-gray-400">
                    ({displayAlerts.length} trade{displayAlerts.length !== 1 ? "s" : ""})
                  </span>
                )}
              </h1>
            </div>

            {/* Fallback / stale banner */}
            {(isFallback || isStale) && (
              <div className="bg-yellow-500/10 border border-yellow-500/30 rounded-xl px-4 py-2.5 text-xs text-yellow-400">
                {isStale
                  ? "📭 No options data for today yet — normal before market close. Showing yesterday's picks below."
                  : `📅 Showing picks from ${fallbackDate}. Hit Refresh after market close to get today's picks.`}
              </div>
            )}

            {/* Calendar / macro event banner */}
            {calendarRiskToday && (
              <div className="bg-orange-500/10 border border-orange-500/30 rounded-xl px-4 py-3 text-sm text-orange-300">
                <span className="font-bold">📅 {calendarRiskReason} today</span>
                {" — "}markets can move big and fast. The system filtered out weaker setups. Consider trading smaller size, or sitting this day out entirely.
              </div>
            )}

            {loading ? (
              <Spinner />
            ) : error ? (
              <div className="text-bear text-sm bg-bear/10 border border-bear/30 rounded-xl p-4">
                {error} — Is the backend running?
              </div>
            ) : displayAlerts.length === 0 && sortedBear.length === 0 ? (
              <EmptyState regime={regime} />
            ) : (
              <div className="space-y-6">
                {/* Long Picks */}
                {sorted.length > 0 && (
                  <div>
                    <h2 className="text-sm font-semibold text-gray-400 mb-1 flex items-center gap-2">
                      <span className="text-bull">📈</span> BUY THESE — STOCKS EXPECTED TO GO UP
                      <span className="text-gray-600 font-normal">({sorted.length})</span>
                    </h2>
                    <p className="text-xs text-gray-600 mb-3">The AI found these stocks showing signs of strength. Buy them and sell when they hit the goals.</p>
                    <div className="grid grid-cols-1 xl:grid-cols-2 2xl:grid-cols-3 gap-4">
                      {sorted.map((alert) => (
                        <PickCard
                          key={`long-${alert.symbol}`}
                          alert={alert}
                          sharesFor={portfolio.sharesFor}
                          onAddTrade={handleAddTrade}
                          onViewDetails={setSelectedAlert}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {/* Bear / Short Picks */}
                {sortedBear.length > 0 && (
                  <div>
                    <h2 className="text-sm font-semibold text-gray-400 mb-1 flex items-center gap-2">
                      <span className="text-bear">🐻</span> SHORT SELLS — STOCKS EXPECTED TO GO DOWN
                      <span className="text-gray-600 font-normal">({sortedBear.length})</span>
                    </h2>
                    <p className="text-xs text-gray-600 mb-3">These stocks look weak. You can profit by "short selling" — borrowing shares, selling them now, then buying them back cheaper. Advanced strategy — skip if unsure.</p>
                    <div className="grid grid-cols-1 xl:grid-cols-2 2xl:grid-cols-3 gap-4">
                      {sortedBear.map((alert) => (
                        <PickCard
                          key={`short-${alert.symbol}`}
                          alert={alert}
                          sharesFor={portfolio.sharesFor}
                          onAddTrade={handleAddTrade}
                          onViewDetails={setSelectedAlert}
                        />
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ── Trades Tab ────────────────────────────────────────────────── */}
        {tab === "trades" && (
          <MyTrades
            trades={activeTrades.trades}
            openTrades={activeTrades.openTrades}
            markT1Hit={activeTrades.markT1Hit}
            markStopped={activeTrades.markStopped}
            closeTrade={activeTrades.closeTrade}
            removeTrade={activeTrades.removeTrade}
          />
        )}

        {/* ── History Tab ───────────────────────────────────────────────── */}
        {tab === "history" && (
          <>
            <div className="flex justify-end mb-4">
              <button
                onClick={handleAnalyzePerformance}
                disabled={outcomesRunning || backtestRunning}
                title="Compute outcomes for completed trades, then run backtest analysis"
                className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-full
                           border border-blue-500/40 text-blue-400 hover:bg-blue-500/10
                           transition-colors disabled:opacity-50"
              >
                <RefreshCw size={12} className={(outcomesRunning || backtestRunning) ? "animate-spin" : ""} />
                {(outcomesRunning || backtestRunning) ? "Analyzing…" : "Analyze Performance"}
              </button>
            </div>
            {(outcomesMsg || backtestMsg) && (
              <div className="mb-3 px-3 py-2 rounded-lg bg-blue-500/10 border border-blue-500/30 text-xs text-blue-300">
                {outcomesMsg || backtestMsg}
              </div>
            )}
            <Scorecard
              closedTrades={activeTrades.closedTrades}
              disciplineScore={activeTrades.disciplineScore}
            />
          </>
        )}

        {/* ── Trade Guide Tab ───────────────────────────────────────────── */}
        {tab === "guide" && (
          <TradeGuide />
        )}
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
