/**
 * DataHealthBanner — shows a collapsible warning when critical data tables are stale.
 * Fetches /data/health on mount and every 5 minutes.
 */
import { useState, useEffect, useCallback } from "react";
import { getDataHealth } from "../hooks/useApi";
import { AlertTriangle, ChevronDown, ChevronUp, CheckCircle } from "lucide-react";

const ACTION_HINTS = {
  StockPriceHistory: "Run Market Refresh",
  BestOptions:       "Run Market Refresh",
  SPY:               "Run Market Refresh",
  "Bull Model":      "Train Bull Model (⚙️ Maintenance)",
  "Bear Model":      "Train Bear Model (⚙️ Maintenance)",
};

export default function DataHealthBanner() {
  const [health,    setHealth]    = useState(null);
  const [expanded,  setExpanded]  = useState(false);
  const [dismissed, setDismissed] = useState(false);

  const fetchHealth = useCallback(() => {
    getDataHealth()
      .then(d => {
        setHealth(d);
        // Auto-expand on first stale detection
        if (d && !d.is_healthy) setExpanded(true);
        // Reset dismissal if new issues found
        if (d && !d.is_healthy) setDismissed(false);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetchHealth();
    const id = setInterval(fetchHealth, 5 * 60 * 1000);
    return () => clearInterval(id);
  }, [fetchHealth]);

  const issues    = health?.issues  ?? [];
  const checks    = health?.checks  ?? {};
  const staleKeys = Object.entries(checks).filter(([, v]) => v.status === "stale" || v.status === "missing" || v.status === "empty");

  // Nothing to show — healthy, no stale tables, still loading, or dismissed
  if (!health || staleKeys.length === 0 || dismissed) return null;

  return (
    <div className="bg-red-500/10 border-b border-red-500/30 text-red-300">
      {/* Summary row */}
      <div className="max-w-5xl mx-auto px-4 py-2 flex items-center gap-2">
        <AlertTriangle size={14} className="text-red-400 shrink-0" />
        <span className="text-xs font-semibold text-red-300">
          ⚠️ {staleKeys.length} table{staleKeys.length !== 1 ? "s" : ""} out of date — picks may use stale data
        </span>

        <button
          onClick={() => setExpanded(v => !v)}
          className="ml-2 flex items-center gap-1 text-xs text-red-400 hover:text-red-200 transition-colors"
        >
          {expanded ? "hide" : "details"}
          {expanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
        </button>

        <button
          onClick={() => setDismissed(true)}
          className="ml-auto text-xs text-red-500 hover:text-red-300 transition-colors"
          title="Dismiss until next check"
        >
          ✕
        </button>
      </div>

      {/* Expanded detail */}
      {expanded && (
        <div className="max-w-5xl mx-auto px-4 pb-3">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mt-1">
            {staleKeys.map(([key, check]) => {
              const hint = ACTION_HINTS[key] ?? ACTION_HINTS[check.label] ?? "Check Maintenance menu";
              return (
                <div
                  key={key}
                  className="flex items-start gap-2 bg-red-500/10 border border-red-500/20 rounded-lg px-3 py-2 text-xs"
                >
                  <AlertTriangle size={12} className="text-red-400 mt-0.5 shrink-0" />
                  <div>
                    <p className="font-semibold text-red-200">{check.label}</p>
                    {check.status === "missing" ? (
                      <p className="text-red-400/80">Not trained yet</p>
                    ) : check.status === "empty" ? (
                      <p className="text-red-400/80">Table is empty</p>
                    ) : (
                      <p className="text-red-400/80">
                        Last updated: <span className="text-red-300">{check.latest ?? "unknown"}</span>
                        {check.days_stale != null && check.days_stale > 0 && (
                          <span> ({check.days_stale}d ago)</span>
                        )}
                        {check.age_days != null && (
                          <span> ({check.age_days}d old)</span>
                        )}
                      </p>
                    )}
                    <p className="text-red-500/70 mt-0.5">→ {hint}</p>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Healthy tables summary */}
          {Object.entries(checks).filter(([, v]) => v.status === "ok").length > 0 && (
            <div className="flex items-center gap-1.5 mt-2 text-xs text-green-500/60">
              <CheckCircle size={11} />
              <span>
                OK: {Object.entries(checks)
                  .filter(([, v]) => v.status === "ok")
                  .map(([, v]) => v.label)
                  .join(", ")}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
