import { useState, useCallback } from "react";

const STORAGE_KEY = "ssa_active_trades";

function loadTrades() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    return stored ? JSON.parse(stored) : [];
  } catch {
    return [];
  }
}

function saveTrades(trades) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(trades));
}

function makeId() {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
}

export function useActiveTrades() {
  const [trades, setTrades] = useState(loadTrades);

  const _update = useCallback((updater) => {
    setTrades((prev) => {
      const next = updater(prev);
      saveTrades(next);
      return next;
    });
  }, []);

  /**
   * Add a new trade from an alert.
   * @param {object} alert  - alert object from API
   * @param {number} shares - position size
   */
  const addTrade = useCallback((alert, shares) => {
    const trade = {
      id:           makeId(),
      symbol:       alert.symbol,
      entryPrice:   alert.entry_price,
      shares,
      stopPrice:    alert.stop_loss ?? alert.stop_price,
      t1:           alert.target1  ?? alert.t1_price,
      t2:           alert.target2  ?? alert.t2_price,
      t3:           alert.target3  ?? alert.t3_price,
      entryDate:    new Date().toISOString().slice(0, 10),
      status:       "open",     // "open" | "t1_hit" | "t2_hit" | "stopped" | "closed"
      partialExited:false,
      followedStop: null,       // null until closed; true/false for discipline tracking
      notes:        "",
    };
    _update((prev) => [trade, ...prev]);
    return trade.id;
  }, [_update]);

  const updateTrade = useCallback((id, changes) => {
    _update((prev) => prev.map((t) => t.id === id ? { ...t, ...changes } : t));
  }, [_update]);

  const markT1Hit = useCallback((id) => {
    _update((prev) => prev.map((t) =>
      t.id === id ? { ...t, status: "t1_hit", partialExited: true } : t
    ));
  }, [_update]);

  const markStopped = useCallback((id) => {
    _update((prev) => prev.map((t) =>
      t.id === id ? { ...t, status: "stopped", followedStop: true } : t
    ));
  }, [_update]);

  const closeTrade = useCallback((id, followedStop = true) => {
    _update((prev) => prev.map((t) =>
      t.id === id ? { ...t, status: "closed", followedStop } : t
    ));
  }, [_update]);

  const removeTrade = useCallback((id) => {
    _update((prev) => prev.filter((t) => t.id !== id));
  }, [_update]);

  const openTrades   = trades.filter((t) => t.status === "open" || t.status === "t1_hit");
  const closedTrades = trades.filter((t) => t.status !== "open" && t.status !== "t1_hit");

  const disciplineScore = closedTrades.length === 0 ? null :
    Math.round(closedTrades.filter((t) => t.followedStop === true).length
               / closedTrades.length * 100);

  return {
    trades,
    openTrades,
    closedTrades,
    disciplineScore,
    addTrade,
    updateTrade,
    markT1Hit,
    markStopped,
    closeTrade,
    removeTrade,
  };
}
