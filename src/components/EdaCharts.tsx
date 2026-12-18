import React, { useMemo, useState } from 'react';
import { CleanMovie, computeCorrelationMatrix } from '../lib/movieiqEngine';

interface EdaChartsProps {
  movies: CleanMovie[];
}

interface BoxStats {
  label: string;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  mean: number;
  count: number;
  color: string;
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * p;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

function buildBoxStats(
  movies: CleanMovie[],
  extract: (m: CleanMovie) => number
): [BoxStats, BoxStats] {
  const groups: Array<{ label: string; rows: CleanMovie[]; color: string }> = [
    { label: 'Successful', rows: movies.filter((m) => m.success === 1), color: '#10B981' },
    { label: 'Unsuccessful', rows: movies.filter((m) => m.success === 0), color: '#EF4444' },
  ];

  return groups.map((g) => {
    const vals = g.rows.map(extract).sort((a, b) => a - b);
    const mean = vals.length > 0 ? vals.reduce((s, v) => s + v, 0) / vals.length : 0;
    return {
      label: g.label,
      min: vals[0] ?? 0,
      q1: quantile(vals, 0.25),
      median: quantile(vals, 0.5),
      q3: quantile(vals, 0.75),
      max: vals[vals.length - 1] ?? 0,
      mean,
      count: vals.length,
      color: g.color,
    };
  }) as [BoxStats, BoxStats];
}

function BoxComparisonChart({
  title,
  unit,
  statsPair,
}: {
  title: string;
  unit: string;
  statsPair: [BoxStats, BoxStats];
}) {
  const width = 460;
  const height = 270;
  const pad = { top: 24, right: 24, bottom: 42, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const globalMin = Math.min(...statsPair.map((s) => s.min));
  const globalMax = Math.max(...statsPair.map((s) => s.max));
  const span = Math.max(1e-6, globalMax - globalMin);
  const yMin = Math.max(0, globalMin - span * 0.08);
  const yMax = globalMax + span * 0.08;

  const yPos = (val: number) =>
    pad.top + plotH - ((val - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const ticks = 4;
  const tickValues = Array.from({ length: ticks + 1 }, (_, i) => yMin + ((yMax - yMin) * i) / ticks);

  return (
    <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
      <div className="flex items-baseline justify-between mb-3">
        <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
        <span className="text-xs text-slate-400">{unit}</span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto overflow-visible">
        {tickValues.map((tv, idx) => {
          const y = yPos(tv);
          return (
            <g key={idx}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#1E293B" strokeDasharray="3 3" />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono tabular-nums"
              >
                {tv >= 10 ? tv.toFixed(0) : tv.toFixed(1)}
              </text>
            </g>
          );
        })}

        {statsPair.map((st, idx) => {
          const cx = pad.left + plotW * (idx === 0 ? 0.3 : 0.7);
          const boxW = 68;
          const yTop = yPos(st.q3);
          const yBottom = yPos(st.q1);
          const yMed = yPos(st.median);
          const yMean = yPos(st.mean);
          const yMinPx = yPos(st.min);
          const yMaxPx = yPos(st.max);

          return (
            <g key={st.label}>
              <line x1={cx} y1={yMaxPx} x2={cx} y2={yTop} stroke={st.color} strokeWidth={1.5} opacity={0.8} />
              <line x1={cx} y1={yBottom} x2={cx} y2={yMinPx} stroke={st.color} strokeWidth={1.5} opacity={0.8} />
              <line x1={cx - 16} y1={yMaxPx} x2={cx + 16} y2={yMaxPx} stroke={st.color} strokeWidth={1.5} />
              <line x1={cx - 16} y1={yMinPx} x2={cx + 16} y2={yMinPx} stroke={st.color} strokeWidth={1.5} />

              <rect
                x={cx - boxW / 2}
                y={yTop}
                width={boxW}
                height={Math.max(2, yBottom - yTop)}
                fill={st.color}
                fillOpacity={0.22}
                stroke={st.color}
                strokeWidth={1.75}
                rx={4}
              />
              <line
                x1={cx - boxW / 2}
                y1={yMed}
                x2={cx + boxW / 2}
                y2={yMed}
                stroke="#F8FAFC"
                strokeWidth={2}
              />
              <circle cx={cx} cy={yMean} r={4} fill="#F59E0B" stroke="#0B0F19" strokeWidth={1.5} />

              <text x={cx} y={height - 16} textAnchor="middle" className="fill-slate-200 text-xs font-medium">
                {st.label}
              </text>
              <text x={cx} y={height - 2} textAnchor="middle" className="fill-slate-400 text-[10px] font-mono tabular-nums">
                med {st.median.toFixed(1)} · mean {st.mean.toFixed(1)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const EdaCharts: React.FC<EdaChartsProps> = ({ movies }) => {
  const [hoveredMovie, setHoveredMovie] = useState<CleanMovie | null>(null);

  const genreStats = useMemo(() => {
    const map = new Map<string, { count: number; hits: number }>();
    for (const m of movies) {
      for (const g of m.genres) {
        if (g === 'Unknown') continue;
        const curr = map.get(g) ?? { count: 0, hits: 0 };
        curr.count++;
        if (m.success === 1) curr.hits++;
        map.set(g, curr);
      }
    }
    const all = Array.from(map.entries()).map(([genre, v]) => ({
      genre,
      count: v.count,
      hitRate: (v.hits / v.count) * 100,
    }));
    return {
      byCount: [...all].sort((a, b) => b.count - a.count).slice(0, 10),
      bySuccess: [...all]
        .filter((x) => x.count >= 5)
        .sort((a, b) => b.hitRate - a.hitRate),
    };
  }, [movies]);

  const popBox = useMemo(() => buildBoxStats(movies, (m) => m.popularity), [movies]);
  const rtBox = useMemo(() => buildBoxStats(movies, (m) => m.runtime), [movies]);
  const voteBox = useMemo(() => buildBoxStats(movies, (m) => m.voteAverage), [movies]);
  const corr = useMemo(() => computeCorrelationMatrix(movies), [movies]);

  if (movies.length < 5) {
    return (
      <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-8 text-center text-slate-400">
        At least 5 filtered films are required to generate Exploratory Data Analysis plots.
      </div>
    );
  }

  // Scatter dimensions
  const scW = 540;
  const scH = 320;
  const scPad = { top: 20, right: 20, bottom: 44, left: 58 };
  const scPlotW = scW - scPad.left - scPad.right;
  const scPlotH = scH - scPad.top - scPad.bottom;
  const maxBudget = Math.max(10, ...movies.map((m) => m.budgetMillions)) * 1.05;
  const maxRev = Math.max(10, ...movies.map((m) => m.revenueMillions)) * 1.05;
  const diagEnd = Math.min(maxBudget, maxRev);

  const xSc = (b: number) => scPad.left + (b / maxBudget) * scPlotW;
  const ySc = (r: number) => scPad.top + scPlotH - (r / maxRev) * scPlotH;

  const maxGenreCount = Math.max(1, ...genreStats.byCount.map((g) => g.count));

  return (
    <div className="space-y-6">
      {/* Row 1: Budget vs Revenue Scatter + Most Common Genres */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">Budget vs. Revenue ($ Millions)</h3>
              <p className="text-xs text-slate-400">Dashed diagonal marks break-even (Revenue = Budget)</p>
            </div>
            <div className="flex items-center gap-4 text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                Successful
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-red-500" />
                Unsuccessful
              </span>
            </div>
          </div>

          <div className="relative">
            <svg viewBox={`0 0 ${scW} ${scH}`} className="w-full h-auto">
              {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => {
                const y = scPad.top + scPlotH * (1 - t);
                const val = maxRev * t;
                return (
                  <g key={idx}>
                    <line x1={scPad.left} y1={y} x2={scW - scPad.right} y2={y} stroke="#1E293B" strokeDasharray="3 3" />
                    <text x={scPad.left - 8} y={y + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono tabular-nums">
                      ${val.toFixed(0)}M
                    </text>
                  </g>
                );
              })}
              {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => {
                const x = scPad.left + scPlotW * t;
                const val = maxBudget * t;
                return (
                  <text key={idx} x={x} y={scH - 18} textAnchor="middle" className="fill-slate-400 text-[10px] font-mono tabular-nums">
                    ${val.toFixed(0)}M
                  </text>
                );
              })}

              <line
                x1={xSc(0)}
                y1={ySc(0)}
                x2={xSc(diagEnd)}
                y2={ySc(diagEnd)}
                stroke="#F59E0B"
                strokeWidth={1.5}
                strokeDasharray="5 4"
              />

              {movies.map((m) => (
                <circle
                  key={m.id}
                  cx={xSc(m.budgetMillions)}
                  cy={ySc(m.revenueMillions)}
                  r={hoveredMovie?.id === m.id ? 5.5 : 3.2}
                  fill={m.success === 1 ? '#10B981' : '#EF4444'}
                  fillOpacity={hoveredMovie?.id === m.id ? 1 : 0.68}
                  stroke={hoveredMovie?.id === m.id ? '#F8FAFC' : 'none'}
                  strokeWidth={1.5}
                  className="cursor-pointer transition-opacity"
                  onMouseEnter={() => setHoveredMovie(m)}
                  onMouseLeave={() => setHoveredMovie(null)}
                />
              ))}

              <text x={scPad.left + scPlotW / 2} y={scH - 2} textAnchor="middle" className="fill-slate-400 text-[11px]">
                Production Budget ($M)
              </text>
            </svg>

            <div className="mt-2 min-h-[24px] text-xs text-slate-300 font-mono tabular-nums">
              {hoveredMovie ? (
                <span>
                  {hoveredMovie.title} · Budget ${hoveredMovie.budgetMillions.toFixed(1)}M · Revenue $
                  {hoveredMovie.revenueMillions.toFixed(1)}M · {hoveredMovie.success ? 'Successful' : 'Unsuccessful'}
                </span>
              ) : (
                <span className="text-slate-500 font-sans">Hover any point to inspect film financials</span>
              )}
            </div>
          </div>
        </div>

        {/* Most Common Genres */}
        <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-slate-100">Most Common Movie Genres</h3>
            <p className="text-xs text-slate-400">Multi-genre occurrences across filtered films</p>
          </div>
          <div className="space-y-2.5">
            {genreStats.byCount.map((g) => (
              <div key={g.genre} className="grid grid-cols-[120px_1fr_48px] items-center gap-3 text-xs">
                <span className="text-slate-200 truncate">{g.genre}</span>
                <div className="h-2.5 bg-[#0B0F19] rounded-sm overflow-hidden">
                  <div
                    className="h-full bg-blue-500 rounded-sm"
                    style={{ width: `${(g.count / maxGenreCount) * 100}%` }}
                  />
                </div>
                <span className="text-right font-mono tabular-nums text-slate-300">{g.count}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Row 2: Genre-wise Success + Popularity vs Success */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-slate-100">Genre-Wise Success Rate (%)</h3>
            <p className="text-xs text-slate-400">Share of films where Revenue &gt; Budget (genres with n ≥ 5)</p>
          </div>
          <div className="space-y-2.5">
            {genreStats.bySuccess.map((g) => {
              const barColor =
                g.hitRate >= 60 ? 'bg-emerald-500' : g.hitRate >= 50 ? 'bg-amber-500' : 'bg-red-500';
              return (
                <div key={g.genre} className="grid grid-cols-[120px_1fr_92px] items-center gap-3 text-xs">
                  <span className="text-slate-200 truncate">{g.genre}</span>
                  <div className="h-2.5 bg-[#0B0F19] rounded-sm overflow-hidden">
                    <div className={`h-full ${barColor} rounded-sm`} style={{ width: `${g.hitRate}%` }} />
                  </div>
                  <span className="text-right font-mono tabular-nums text-slate-300">
                    {g.hitRate.toFixed(1)}% ({g.count})
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        <BoxComparisonChart title="Popularity vs. Film Success" unit="Popularity Score" statsPair={popBox} />
      </div>

      {/* Row 3: Runtime vs Success + Vote Average vs Success */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <BoxComparisonChart title="Runtime vs. Film Success" unit="Minutes" statsPair={rtBox} />
        <BoxComparisonChart title="Vote Average vs. Film Success" unit="Rating (1–10)" statsPair={voteBox} />
      </div>

      {/* Row 4: Correlation Heatmap */}
      <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
        <div className="mb-4">
          <h3 className="text-sm font-semibold text-slate-100">Pearson Correlation Heatmap</h3>
          <p className="text-xs text-slate-400">
            Pairwise linear correlations across financial, engagement, and target variables
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse min-w-[560px]">
            <thead>
              <tr>
                <th className="p-2 text-left text-slate-400 font-medium" />
                {corr.labels.map((lbl) => (
                  <th key={lbl} className="p-2 text-center text-slate-300 font-medium">
                    {lbl}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {corr.labels.map((rowLbl, rIdx) => (
                <tr key={rowLbl}>
                  <td className="p-2 font-medium text-slate-300 whitespace-nowrap">{rowLbl}</td>
                  {corr.matrix[rIdx].map((val, cIdx) => {
                    const abs = Math.abs(val);
                    const bg =
                      val >= 0
                        ? `rgba(16, 185, 129, ${(0.08 + abs * 0.55).toFixed(2)})`
                        : `rgba(239, 68, 68, ${(0.08 + abs * 0.55).toFixed(2)})`;
                    return (
                      <td
                        key={cIdx}
                        style={{ backgroundColor: bg }}
                        className="p-2.5 text-center font-mono tabular-nums text-slate-100 border border-[#0B0F19]"
                      >
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
