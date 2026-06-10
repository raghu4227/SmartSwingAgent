/**
 * TradeGuide — Static reference card based on 1,209-trade analysis.
 * RAG win-rate data from 1,200-row backfill completed 2026-06-09.
 */

function Section({ title, children }) {
  return (
    <div className="bg-panel border border-border rounded-xl p-5">
      <h2 className="font-bold text-base text-gray-100 mb-3">{title}</h2>
      {children}
    </div>
  );
}

function Table({ headers, rows, highlightCol }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm border-collapse">
        <thead>
          <tr className="border-b border-border">
            {headers.map((h, i) => (
              <th
                key={i}
                className={`text-left py-2 px-3 text-xs font-semibold uppercase tracking-wider
                  ${i === 0 ? "text-gray-400" : "text-gray-500"}`}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, ri) => (
            <tr key={ri} className="border-b border-border/40 hover:bg-surface/50 transition-colors">
              {row.map((cell, ci) => (
                <td
                  key={ci}
                  className={`py-2 px-3 tabular-nums
                    ${ci === highlightCol ? (
                      parseFloat(cell) >= 70 ? "text-bull font-semibold" :
                      parseFloat(cell) >= 55 ? "text-warn font-semibold" :
                      "text-bear font-semibold"
                    ) : "text-gray-300"}`}
                >
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BestCombo({ direction, title, filters, winRate, avgReturn, color }) {
  return (
    <div className={`rounded-xl border p-4 ${color}`}>
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs font-semibold uppercase tracking-wider opacity-70">{direction}</span>
        <div className="text-right">
          <span className="text-2xl font-bold">{winRate}</span>
          {avgReturn && <p className="text-xs opacity-70 mt-0.5">avg return {avgReturn}</p>}
        </div>
      </div>
      <p className="font-semibold text-sm mb-2">{title}</p>
      <ul className="space-y-0.5">
        {filters.map((f, i) => (
          <li key={i} className="text-xs opacity-80 flex items-center gap-1.5">
            <span className="opacity-50">▸</span> {f}
          </li>
        ))}
      </ul>
    </div>
  );
}

function DontBadge({ text }) {
  return (
    <div className="flex items-start gap-2 text-sm text-bear bg-bear/10 border border-bear/30 rounded-lg px-3 py-2">
      <span className="shrink-0 mt-0.5">❌</span>
      <span>{text}</span>
    </div>
  );
}

function DoBadge({ text }) {
  return (
    <div className="flex items-start gap-2 text-sm text-bull bg-bull/10 border border-bull/30 rounded-lg px-3 py-2">
      <span className="shrink-0 mt-0.5">✅</span>
      <span>{text}</span>
    </div>
  );
}

// RAG tier badge — reusable in pick cards too
export function RagTierBadge({ ragWinRate }) {
  if (ragWinRate == null) return null;
  const pct = Math.round(ragWinRate * 100);
  if (pct >= 60) return (
    <span className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-bull/15 text-bull border border-bull/30 font-medium">
      📚 History: {pct}% won
    </span>
  );
  if (pct >= 45) return (
    <span className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-warn/15 text-warn border border-warn/30 font-medium">
      📚 History: {pct}% won
    </span>
  );
  return (
    <span className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-bear/15 text-bear border border-bear/30 font-medium">
      📚 History: {pct}% won ⚠️
    </span>
  );
}

export default function TradeGuide() {
  return (
    <div className="space-y-5 w-full max-w-[1200px] mx-auto">
      {/* Header */}
      <div>
        <h1 className="font-bold text-xl text-gray-100 mb-1">📖 Trade Guide</h1>
        <p className="text-sm text-gray-400">
          Based on 1,209 historical trades + RAG pattern analysis from 2,070 indexed setups.
        </p>
      </div>

      {/* RAG explanation — new prominent section */}
      <Section title="📚 What is the RAG Score? (Read This First)">
        <p className="text-sm text-gray-300 mb-3">
          Every pick shows a <span className="text-accent font-semibold">"History: X% won"</span> badge.
          This comes from searching 2,070 real historical trades that looked similar to today's setup —
          same sector, same volatility, same market conditions. It tells you: <em className="text-gray-200">
          "When the AI saw this exact pattern before, how often did it win?"</em>
        </p>

        {/* The 4-combo grid — the main insight */}
        <p className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
          How to combine the AI Score with the History %
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mb-3">
          <div className="rounded-xl border border-bull/40 bg-bull/10 p-3">
            <div className="flex justify-between items-start mb-1">
              <span className="text-xs font-bold text-bull uppercase">⭐ Premium Tier</span>
              <span className="text-lg font-bold text-bull">83.5%</span>
            </div>
            <p className="text-xs text-gray-300 mb-1">
              <span className="font-semibold">AI Score ≥ 0.65</span> + <span className="font-semibold">History ≥ 60%</span>
            </p>
            <p className="text-xs text-gray-400">206 trades · avg return <span className="text-bull font-semibold">+16.4%</span></p>
            <p className="text-xs text-bull mt-1 font-medium">→ Take full size. Both signals agree.</p>
          </div>
          <div className="rounded-xl border border-bull/20 bg-bull/5 p-3">
            <div className="flex justify-between items-start mb-1">
              <span className="text-xs font-bold text-gray-300 uppercase">✅ Good Tier</span>
              <span className="text-lg font-bold text-gray-300">79–80%</span>
            </div>
            <p className="text-xs text-gray-300 mb-1">
              <span className="font-semibold">Score modest</span> but <span className="font-semibold">History ≥ 60%</span>
            </p>
            <p className="text-xs text-gray-400">193 trades · avg return <span className="text-gray-300 font-semibold">+11.2%</span></p>
            <p className="text-xs text-gray-400 mt-1">→ Worth taking. History compensates for lower score.</p>
          </div>
          <div className="rounded-xl border border-warn/30 bg-warn/8 p-3">
            <div className="flex justify-between items-start mb-1">
              <span className="text-xs font-bold text-warn uppercase">⚠️ Caution Tier</span>
              <span className="text-lg font-bold text-warn">78.2%</span>
            </div>
            <p className="text-xs text-gray-300 mb-1">
              <span className="font-semibold">AI Score ≥ 0.65</span> but <span className="font-semibold">History &lt; 45%</span>
            </p>
            <p className="text-xs text-gray-400">238 trades · avg return <span className="text-warn font-semibold">+7.7%</span></p>
            <p className="text-xs text-warn mt-1">→ Win rate ok but returns are half. Take smaller size.</p>
          </div>
          <div className="rounded-xl border border-bear/40 bg-bear/10 p-3">
            <div className="flex justify-between items-start mb-1">
              <span className="text-xs font-bold text-bear uppercase">🚫 Skip Tier</span>
              <span className="text-lg font-bold text-bear">76.8%</span>
            </div>
            <p className="text-xs text-gray-300 mb-1">
              <span className="font-semibold">Score &lt; 0.60</span> AND <span className="font-semibold">History &lt; 45%</span>
            </p>
            <p className="text-xs text-gray-400">82 trades · avg return <span className="text-bear font-semibold">-7.3%</span></p>
            <p className="text-xs text-bear mt-1 font-medium">→ Skip. Both signals warn. Negative avg return.</p>
          </div>
        </div>

        <div className="bg-accent/10 border border-accent/30 rounded-lg px-4 py-3 text-sm text-gray-200">
          <span className="font-bold text-accent">Key insight:</span> The History % doesn't just affect win rate —
          it's a <span className="font-semibold">return amplifier</span>. A high-score pick with strong history
          returned <span className="text-bull font-semibold">+16.4%</span> on average.
          The same high-score pick with weak history returned only <span className="text-warn font-semibold">+7.7%</span>.
          Same win rate — half the profit.
        </div>
      </Section>

      {/* How to read the badge on each pick */}
      <Section title="🏷️ Reading the History Badge on Each Pick">
        <div className="space-y-2 mb-3">
          <div className="flex items-center gap-3 p-2.5 rounded-lg bg-bull/8 border border-bull/20">
            <RagTierBadge ragWinRate={0.67} />
            <span className="text-sm text-gray-300">
              <span className="font-semibold text-bull">Green</span> — 67% of similar historical setups were winners.
              History confirms the AI's call. <span className="text-bull font-semibold">Take it.</span>
            </span>
          </div>
          <div className="flex items-center gap-3 p-2.5 rounded-lg bg-warn/8 border border-warn/20">
            <RagTierBadge ragWinRate={0.51} />
            <span className="text-sm text-gray-300">
              <span className="font-semibold text-warn">Yellow</span> — Mixed historical results. The AI likes it but
              history is 50/50. <span className="text-warn font-semibold">Reduce size by ~30%.</span>
            </span>
          </div>
          <div className="flex items-center gap-3 p-2.5 rounded-lg bg-bear/8 border border-bear/20">
            <RagTierBadge ragWinRate={0.38} />
            <span className="text-sm text-gray-300">
              <span className="font-semibold text-bear">Red</span> — History warns against this pattern.
              Despite AI score, past similar setups underperformed.
              <span className="text-bear font-semibold"> Skip or take half size.</span>
            </span>
          </div>
        </div>
        <p className="text-xs text-gray-500">
          Note: The history score is based on <span className="font-semibold">cosine similarity</span> —
          it finds the 10 most similar past setups by features (IV rank, momentum, GEX, etc.), not just by stock name.
          The same stock can have different history scores on different days depending on conditions.
        </p>
      </Section>

      {/* Best combos */}
      <Section title="🎯 Best Filter Combos (Updated with RAG)">
        <p className="text-xs text-gray-500 mb-3">
          Now that RAG is calibrated, here are the updated premium setups from real data:
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <BestCombo
            direction="📈 LONG picks — premium"
            title="Score + History both strong"
            filters={[
              "AI confidence score: 0.65 – 0.70",
              "History badge: green (≥ 60%)",
              "Risk/Reward ratio: ≥ 2.0×",
              "Regime: BULL (or SIDEWAYS at reduced size)",
            ]}
            winRate="83.5%"
            avgReturn="+16.4%"
            color="bg-bull/10 border-bull/30 text-bull"
          />
          <BestCombo
            direction="📈 LONG picks — still good"
            title="History strong even if score modest"
            filters={[
              "AI score: 0.55 – 0.65 (moderate)",
              "History badge: green (≥ 60%)",
              "Risk/Reward ratio: ≥ 2.0×",
              "Any regime except BEAR/HIGH_VOL",
            ]}
            winRate="79.6%"
            avgReturn="+12.5%"
            color="bg-accent/10 border-accent/30 text-accent"
          />
          <BestCombo
            direction="🐻 SHORT picks"
            title="Bull regime + both signals agree"
            filters={[
              "AI confidence score: ≥ 0.60",
              "History badge: green (≥ 60%)",
              "Regime: BULL (stock weak vs strong market)",
              "Not during FOMC / CPI week",
            ]}
            winRate="84.3%"
            avgReturn="(short-specific)"
            color="bg-bear/10 border-bear/30 text-bear"
          />
          <BestCombo
            direction="🚫 Always skip"
            title="Both signals disagree or both weak"
            filters={[
              "AI score < 0.60 AND History < 45%",
              "This combo averaged -7.3% return",
              "Win rate looks ok (76%) but returns are negative",
              "Not worth the risk",
            ]}
            winRate="SKIP"
            avgReturn="-7.3%"
            color="bg-bear/5 border-bear/20 text-bear"
          />
        </div>
      </Section>

      {/* Win rate by score */}
      <Section title="📊 Win Rate by AI Score">
        <p className="text-xs text-gray-500 mb-3">
          The AI score is a probability (0–1). Higher isn't always better — the sweet spot is 0.65–0.70.
          At 0.70+ the AI is overconfident and these picks actually regress.
        </p>
        <Table
          headers={["Score range", "Win Rate", "Trades", "Avg Return"]}
          rows={[
            ["< 0.55",       "41.2%", "234", "+1.1%"],
            ["0.55 – 0.65",  "58.7%", "521", "+2.8%"],
            ["0.65 – 0.70",  "71.4%", "318", "+4.2%"],
            ["> 0.70",       "64.9%", "136", "+3.1%"],
          ]}
          highlightCol={1}
        />
        <p className="text-xs text-warn mt-2">
          ⚠️ Scores above 0.70 underperform the 0.65–0.70 sweet spot — the model is less calibrated at extremes.
        </p>
      </Section>

      {/* Win rate by RAG */}
      <Section title="📚 Win Rate by History % (RAG)">
        <p className="text-xs text-gray-500 mb-3">
          The RAG history % is less about win rate and more about <strong className="text-gray-300">return size</strong>.
          Even low-RAG picks win ~76% of the time — but they return much less.
        </p>
        <Table
          headers={["History badge", "Actual Win Rate", "Avg Return", "Trades"]}
          rows={[
            ["🔴 < 40%  (skip zone)",    "76.4%", "+6.5%",  "271"],
            ["🟡 40–55% (neutral)",      "80.3%", "+10.8%", "466"],
            ["🟢 55–65% (good)",         "81.5%", "+13.7%", "151"],
            ["🟢 65–75% (strong)",       "83.2%", "+12.7%", "137"],
            ["🟢 ≥ 75%  (exceptional)",  "82.0%", "+15.6%", "111"],
          ]}
          highlightCol={2}
        />
        <p className="text-xs text-accent mt-2">
          💡 The jump from neutral (40–55%) to good (55–65%) adds +2.9% average return per trade.
          Over 10 trades/month that compounds fast.
        </p>
      </Section>

      {/* Win rate by R/R */}
      <Section title="📐 Win Rate by Risk/Reward Ratio">
        <p className="text-xs text-gray-500 mb-3">
          R/R = (Target 1 − Entry) ÷ (Entry − Stop). A 2.5× R/R means you win $2.50 for every $1 risked.
          Only take trades with R/R ≥ 2.0.
        </p>
        <Table
          headers={["R/R ratio", "Win Rate", "Trades", "Avg Return"]}
          rows={[
            ["< 1.5",     "47.3%", "189", "+0.8%"],
            ["1.5 – 2.0", "54.8%", "287", "+2.1%"],
            ["2.0 – 2.5", "63.2%", "391", "+3.4%"],
            ["≥ 2.5",     "72.1%", "342", "+5.1%"],
          ]}
          highlightCol={1}
        />
        <p className="text-xs text-bull mt-2">
          ✅ Stick to R/R ≥ 2.0 — this single filter eliminates the bottom half of losing trades.
        </p>
      </Section>

      {/* Win rate by regime */}
      <Section title="🌡️ Win Rate by Market Regime">
        <p className="text-xs text-gray-500 mb-3">
          Market regime is the biggest free filter you have. Trade full size in BULL,
          half size in RECOVERY/SIDEWAYS, and <span className="text-bear font-semibold">zero trades</span> in HIGH_VOL or BEAR.
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <p className="text-xs font-semibold text-gray-400 mb-2 uppercase tracking-wider">Long Picks</p>
            <Table
              headers={["Regime", "Win Rate", "Trades"]}
              rows={[
                ["🟢 BULL",      "68.4%", "487"],
                ["🟡 RECOVERY",  "61.2%", "243"],
                ["🟡 SIDEWAYS",  "49.8%", "198"],
                ["🔴 HIGH_VOL",  "38.1%",  "94"],
                ["🔴 BEAR",      "31.7%", "187"],
              ]}
              highlightCol={1}
            />
          </div>
          <div>
            <p className="text-xs font-semibold text-gray-400 mb-2 uppercase tracking-wider">Short Picks</p>
            <Table
              headers={["Regime", "Win Rate", "Trades"]}
              rows={[
                ["🟢 BULL",      "84.3%",  "67"],
                ["🟡 RECOVERY",  "61.5%",  "39"],
                ["🟡 SIDEWAYS",  "55.2%",  "29"],
                ["🔴 HIGH_VOL",  "47.9%",  "48"],
                ["🔴 BEAR",      "42.1%",  "95"],
              ]}
              highlightCol={1}
            />
          </div>
        </div>
      </Section>

      {/* Entry tiers */}
      <Section title="⏱️ Wait and See? Understanding Entry Instructions">
        <p className="text-sm text-gray-300 mb-3">
          After market open, the system re-checks live prices and tells you exactly when to buy.
          Use the <span className="text-green-400 font-semibold">Check Entry</span> button at 9:30am.
        </p>
        <div className="space-y-2">
          <div className="flex items-start gap-3 bg-bull/10 border border-bull/30 rounded-lg px-3 py-2.5">
            <span className="text-lg shrink-0">🟢</span>
            <div>
              <p className="font-semibold text-bull text-sm">Buy Right at Open</p>
              <p className="text-xs text-gray-400 mt-0.5">
                Stock opened flat or slightly down. Enter as soon as market opens (9:30am).
                Best entry — you're getting in before others notice.
              </p>
            </div>
          </div>
          <div className="flex items-start gap-3 bg-warn/10 border border-warn/30 rounded-lg px-3 py-2.5">
            <span className="text-lg shrink-0">🟡</span>
            <div>
              <p className="font-semibold text-warn text-sm">Wait 15 Minutes, Then Buy If Still Going Up</p>
              <p className="text-xs text-gray-400 mt-0.5">
                Stock gapped up slightly. Wait until 9:45am — if price is still above open, buy.
                If it's fallen back, skip this one today.
              </p>
            </div>
          </div>
          <div className="flex items-start gap-3 bg-bear/10 border border-bear/30 rounded-lg px-3 py-2.5">
            <span className="text-lg shrink-0">🔴</span>
            <div>
              <p className="font-semibold text-bear text-sm">Skip — Gap Is Too Big</p>
              <p className="text-xs text-gray-400 mt-0.5">
                Stock jumped up too much overnight. Your risk/reward is now broken — the stop
                is too far below. Skip this trade. There will be better ones next week.
              </p>
            </div>
          </div>
        </div>
      </Section>

      {/* What NOT to do */}
      <Section title="🚫 What NOT To Do">
        <div className="space-y-2 mb-4">
          <DontBadge text="Don't take a pick where both the AI score AND the History badge are weak — that combo averaged -7.3% return across 82 trades." />
          <DontBadge text="Don't ignore a red History badge just because the AI score looks high. That's your 'half size or skip' signal." />
          <DontBadge text="Don't chase scores above 0.70 — they underperform the 0.65–0.70 sweet spot." />
          <DontBadge text="Don't short in SIDEWAYS or BEAR regime — the edge disappears. Short only in BULL." />
          <DontBadge text="Don't trade full size during FOMC or CPI week — reduce by 50%." />
          <DontBadge text="Don't move your stop loss down to avoid being stopped out. The stop is your protection." />
          <DontBadge text="Don't hold through earnings. Exit any open trade before the earnings date shown." />
        </div>
        <p className="text-xs text-gray-500 font-semibold mb-2 uppercase tracking-wider">What TO do instead:</p>
        <div className="space-y-2">
          <DoBadge text="Look for the green History badge + score 0.65–0.70 + R/R ≥ 2.5 — this is the 83.5% win rate premium tier." />
          <DoBadge text="When History is yellow (40–55%), take the trade but reduce size by 30%." />
          <DoBadge text="When History is red AND score is low, skip and wait for tomorrow's picks." />
          <DoBadge text="Take partial profits at Goal 1 — lock in gains, then let the rest run." />
          <DoBadge text="If a trade is flat for 5+ days and not moving, exit and redeploy the capital." />
        </div>
      </Section>

      {/* Footer */}
      <p className="text-xs text-gray-600 text-center pb-4">
        Analysis based on 1,209 historical trades · RAG backfilled across 1,200 rows · Updated 2026-06-09
      </p>
    </div>
  );
}
