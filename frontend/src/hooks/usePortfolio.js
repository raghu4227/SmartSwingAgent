import { useState, useCallback } from "react";

const STORAGE_KEY = "ssa_portfolio";

const DEFAULTS = {
  accountSize: 10000,
  riskPct:     2,
  currency:    "USD",
};

export function usePortfolio() {
  const [settings, setSettings] = useState(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      return stored ? { ...DEFAULTS, ...JSON.parse(stored) } : DEFAULTS;
    } catch {
      return DEFAULTS;
    }
  });

  const updateSettings = useCallback((updates) => {
    setSettings((prev) => {
      const next = { ...prev, ...updates };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      return next;
    });
  }, []);

  const riskDollars = Math.floor(settings.accountSize * settings.riskPct / 100);

  /**
   * Calculate position size for a trade.
   * @param {number} entryPrice
   * @param {number} stopPrice  — for longs: below entry; for shorts: above entry
   * @param {object} [targets]  — { t1, t2, t3 } actual target prices
   * @param {boolean} [isShort]
   * @returns {{ shares, riskDollars, t1Gain, t2Gain, t3Gain }}
   */
  const sharesFor = useCallback((entryPrice, stopPrice, targets = {}, isShort = false) => {
    if (!entryPrice || !stopPrice) {
      return { shares: 0, riskDollars: 0, t1Gain: 0, t2Gain: 0, t3Gain: 0 };
    }
    // Risk per share is always positive: distance from entry to stop
    const riskPerShare = isShort ? (stopPrice - entryPrice) : (entryPrice - stopPrice);
    if (riskPerShare <= 0) {
      return { shares: 0, riskDollars: 0, t1Gain: 0, t2Gain: 0, t3Gain: 0 };
    }
    const maxRisk    = settings.accountSize * settings.riskPct / 100;
    const shares     = Math.floor(maxRisk / riskPerShare);
    const actualRisk = Math.round(shares * riskPerShare);
    // Fallback targets if not provided
    const t1 = targets.t1 ?? (isShort ? entryPrice * 0.97 : entryPrice * 1.03);
    const t2 = targets.t2 ?? (isShort ? entryPrice * 0.94 : entryPrice * 1.06);
    const t3 = targets.t3 ?? (isShort ? entryPrice * 0.90 : entryPrice * 1.10);
    // Gain = profit per share at each target (always positive)
    const gain = (tp) => isShort ? Math.max(0, entryPrice - tp) : Math.max(0, tp - entryPrice);
    return {
      shares,
      riskDollars: actualRisk,
      t1Gain: Math.round(shares * gain(t1)),
      t2Gain: Math.round(shares * gain(t2)),
      t3Gain: Math.round(shares * gain(t3)),
    };
  }, [settings]);

  return { settings, updateSettings, riskDollars, sharesFor };
}
