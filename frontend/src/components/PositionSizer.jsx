/**
 * PositionSizer — account/risk settings bar.
 * Plain-English explanation of what each number means.
 */
export default function PositionSizer({ settings, updateSettings, riskDollars }) {
  const maxTrades = Math.floor((settings.accountSize * 0.25) / riskDollars) || 5;

  return (
    <div className="bg-panel border border-border rounded-xl px-4 py-3 space-y-3">
      {/* Row 1: inputs */}
      <div className="flex flex-wrap items-center gap-4 text-sm">
        <div className="flex items-center gap-2">
          <span className="text-gray-300 font-semibold">💰 My Account Size:</span>
          <span className="text-gray-500 text-xs">(total money I'm trading with)</span>
          <label className="flex items-center gap-1 text-gray-400">
            $
            <input
              type="number"
              min={1000}
              step={500}
              value={settings.accountSize}
              onChange={(e) => updateSettings({ accountSize: Math.max(0, Number(e.target.value)) })}
              className="w-28 bg-surface border border-border rounded px-2 py-1 text-white text-sm
                         focus:outline-none focus:border-accent"
            />
          </label>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-gray-300 font-semibold">🎯 Risk per trade:</span>
          <span className="text-gray-500 text-xs">(how much I'm OK losing on one trade)</span>
          <label className="flex items-center gap-2 text-gray-400">
            <input
              type="range" min={0.5} max={5} step={0.5}
              value={settings.riskPct}
              onChange={(e) => updateSettings({ riskPct: Number(e.target.value) })}
              className="w-24 accent-accent"
            />
            <span className="text-white font-mono w-8">{settings.riskPct}%</span>
          </label>
        </div>
      </div>

      {/* Row 2: plain-English summary */}
      <div className="bg-surface rounded-lg px-3 py-2 text-xs text-gray-300 flex flex-wrap gap-x-4 gap-y-1">
        <span>
          💸 Max I can lose per trade:
          <strong className="text-warn ml-1">${riskDollars.toLocaleString()}</strong>
          <span className="text-gray-500 ml-1">(= {settings.riskPct}% of your account)</span>
        </span>
        <span>
          📦 Number of trades I can have open at once:
          <strong className="text-accent ml-1">{Math.min(maxTrades, 10)}</strong>
          <span className="text-gray-500 ml-1">(recommended)</span>
        </span>
        <span>
          ✅ Rule: <span className="text-gray-400">If a trade goes against me, I exit at the STOP price. No exceptions!</span>
        </span>
      </div>
    </div>
  );
}
