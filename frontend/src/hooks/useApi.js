import { useState, useEffect, useCallback } from "react";

const BASE = "/api";

export function useFetch(path, intervalMs = 0) {
  const [data,    setData]    = useState(null);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);

  const fetch_ = useCallback(async () => {
    try {
      const res = await fetch(BASE + path);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      setData(json);
      setError(null);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [path]);

  useEffect(() => {
    fetch_();
    if (intervalMs > 0) {
      const id = setInterval(fetch_, intervalMs);
      return () => clearInterval(id);
    }
  }, [fetch_, intervalMs]);

  return { data, loading, error, refetch: fetch_ };
}

export async function postRefresh() {
  const res = await fetch(BASE + "/alerts/refresh", { method: "POST" });
  return res.json();
}

export async function postRestart() {
  const res = await fetch(BASE + "/restart", { method: "POST" });
  return res.json();
}

export async function postBackfill(days = 14, force = false) {
  const res = await fetch(BASE + `/backfill?days=${days}&force=${force}`, { method: "POST" });
  return res.json();
}

export async function getBackfillStatus() {
  const res = await fetch(BASE + "/backfill/status");
  return res.json();
}

export async function getModelDrift() {
  const res = await fetch(BASE + "/model/drift");
  return res.json();
}

export async function getFeatureImportance() {
  const res = await fetch(BASE + "/model/features");
  return res.json();
}

export async function postRagRebuild() {
  const res = await fetch(BASE + "/rag/rebuild?force=true", { method: "POST" });
  return res.json();
}

export async function getRagRebuildStatus() {
  const res = await fetch(BASE + "/rag/rebuild/status");
  return res.json();
}

export async function postMarketDataRefresh() {
  const res = await fetch(BASE + "/market-data/refresh", { method: "POST" });
  return res.json();
}

export async function getMarketDataStatus() {
  const res = await fetch(BASE + "/market-data/status");
  return res.json();
}

export async function postModelTrain() {
  const res = await fetch(BASE + "/model/train", { method: "POST" });
  return res.json();
}

export async function postBearTrain() {
  const res = await fetch(BASE + "/model/bear/train", { method: "POST" });
  return res.json();
}

export async function getBearModelStatus() {
  const res = await fetch(BASE + "/model/bear/status");
  return res.json();
}

export async function getTrainStatus() {
  const res = await fetch(BASE + "/model/train/status");
  return res.json();
}

export async function postEntryCheck() {
  const res = await fetch(BASE + "/alerts/entry-check", { method: "POST" });
  return res.json();
}

export async function postBacktestRun(days = 365) {
  const res = await fetch(BASE + `/backtest/run?days=${days}`, { method: "POST" });
  return res.json();
}

export async function getBacktestResults() {
  const res = await fetch(BASE + "/backtest/results");
  return res.json();
}

export async function getBacktestStatus() {
  const res = await fetch(BASE + "/backtest/status");
  return res.json();
}

export async function postComputeOutcomes() {
  const res = await fetch(BASE + "/history/compute-outcomes", { method: "POST" });
  return res.json();
}

export async function getDataHealth() {
  const res = await fetch(BASE + "/data/health");
  return res.json();
}

export async function deleteAlertsForDate(dateStr) {
  const res = await fetch(BASE + `/alerts/date/${dateStr}`, { method: "DELETE" });
  return res.json();
}

export async function postRagBackfillWinrates(days = 180) {
  const res = await fetch(BASE + `/rag/backfill-winrates?days=${days}`, { method: "POST" });
  return res.json();
}

export async function getRagWinrateStatus() {
  const res = await fetch(BASE + "/rag/backfill-winrates/status");
  return res.json();
}
