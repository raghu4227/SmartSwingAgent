/**
 * RegimeBanner — plain-English market condition banner with explanation.
 */
const REGIME_DETAIL = {
  BULL:     { tip: "The market is going up. This is the best time to look for stocks to buy. Use your full normal trade size." },
  RECOVERY: { tip: "The market just bounced back from a dip. Things look better but be a little careful. Use medium trade size." },
  SIDEWAYS: { tip: "The market is stuck going nowhere — up one day, down the next. Smaller trade sizes work best right now." },
  HIGH_VOL: { tip: "The market is very wild and unpredictable. It's like a roller coaster. Skip new trades or use tiny sizes." },
  BEAR:     { tip: "The market is falling. Not a great time to buy stocks. Wait for things to settle down before making new trades." },
};

export default function RegimeBanner({ regime, regimePlain, regimeDescPlain }) {
  if (!regime) return null;

  const colorClass =
    regime === "BULL"     ? "bg-bull/15 border-bull/40 text-bull" :
    regime === "RECOVERY" ? "bg-warn/15 border-warn/40 text-warn" :
    regime === "SIDEWAYS" ? "bg-warn/15 border-warn/40 text-warn" :
    "bg-bear/15 border-bear/40 text-bear";

  const label = regimePlain || regime;
  const desc  = regimeDescPlain || "";
  const tip   = REGIME_DETAIL[regime]?.tip || "";

  return (
    <div className={`border rounded-xl px-4 py-3 ${colorClass}`}>
      <div className="flex flex-col sm:flex-row sm:items-center gap-1">
        <span className="font-bold text-sm">{label}</span>
        {desc && <span className="text-xs font-semibold opacity-90 sm:ml-2">— {desc}</span>}
      </div>
      {tip && (
        <p className="text-xs opacity-75 mt-1 leading-snug">{tip}</p>
      )}
    </div>
  );
}
