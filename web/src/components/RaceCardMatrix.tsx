import React from "react";
import { ArrowDownRight, ArrowUpRight, ChevronRight } from "lucide-react";
import { RunnerPrediction } from "../types/quant";

interface SparklineProps {
  values: number[];
  direction: "steamer" | "drifter" | "neutral";
}

const OddsSparkline: React.FC<SparklineProps> = ({ values, direction }) => {
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(0.1, max - min);
  const width = 58;
  const height = 18;
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * width;
      const y = height - ((v - min) / span) * (height - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const stroke =
    direction === "steamer" ? "#34d399" : direction === "drifter" ? "#fb7185" : "#94a3b8";

  return (
    <svg width={width} height={height} className="overflow-visible">
      <polyline fill="none" stroke={stroke} strokeWidth="1.6" points={pts} />
    </svg>
  );
};

const ROLE_LABEL: Record<string, string> = {
  "Front-runner": "放頭",
  Stalker: "前置 / 跟前",
  Closer: "後上",
};

interface Props {
  runners: RunnerPrediction[];
  selectedId: string | null;
  onSelect: (runner: RunnerPrediction) => void;
}

export const RaceCardMatrix: React.FC<Props> = ({ runners, selectedId, onSelect }) => {
  return (
    <div className="bg-[#0d1420] border border-slate-800 rounded-lg overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-slate-800 text-[10px] tracking-wider text-slate-400 font-mono bg-[#0a101b]">
              <th className="py-2.5 px-3">馬號 / 馬匹</th>
              <th className="py-2.5 px-2">檔位 / 負磅</th>
              <th className="py-2.5 px-2">PRB / 跑法</th>
              <th className="py-2.5 px-2 text-right">基本勝率</th>
              <th className="py-2.5 px-2 text-right">市場隱含</th>
              <th className="py-2.5 px-3">賠率走勢</th>
              <th className="py-2.5 px-2 text-right">最終勝率</th>
              <th className="py-2.5 px-2 text-right">位置率</th>
              <th className="py-2.5 px-2 text-right">期望值 EV</th>
              <th className="py-2.5 px-2 text-right">凱利注碼</th>
              <th className="py-2.5 px-2 w-8"></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 text-xs">
            {runners.map((r) => {
              const isSteamer = r.odds_momentum_total > 0.015;
              const isDrifter = r.odds_momentum_total < -0.015;
              const isValue = r.ev_win > 0.05;
              const selected = r.horse_id === selectedId;

              return (
                <tr
                  key={r.horse_id}
                  onClick={() => onSelect(r)}
                  className={`cursor-pointer transition ${
                    selected ? "bg-emerald-500/10" : "hover:bg-slate-800/40"
                  }`}
                >
                  <td className="py-2.5 px-3">
                    <div className="flex items-center gap-2">
                      <span className="w-5 h-5 rounded bg-slate-800 font-mono text-[11px] font-semibold text-slate-200 flex items-center justify-center">
                        {r.horse_no}
                      </span>
                      <div>
                        <div className="font-semibold text-slate-100">{r.horse_name}</div>
                        <div className="text-[10px] text-slate-400">
                          {r.jockey_name} · {r.trainer_name}
                        </div>
                      </div>
                    </div>
                  </td>
                  <td className="py-2.5 px-2 font-mono text-slate-300">
                    <div>{r.draw} 檔</div>
                    <div className="text-[10px] text-slate-500">{r.actual_weight} 磅</div>
                  </td>
                  <td className="py-2.5 px-2">
                    <div className="font-mono text-slate-200">{r.prb_avg5.toFixed(2)}</div>
                    <span className="inline-block text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 mt-0.5">
                      {ROLE_LABEL[r.pace_role] ?? r.pace_role}
                    </span>
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono text-slate-300">
                    {(r.p_fund * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono text-slate-400">
                    {(r.p_market * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-3">
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-semibold text-slate-100 w-8">
                        {r.win_odds.toFixed(1)}
                      </span>
                      <OddsSparkline
                        values={r.odds_history}
                        direction={isSteamer ? "steamer" : isDrifter ? "drifter" : "neutral"}
                      />
                      {isSteamer && (
                        <span className="inline-flex items-center text-[10px] font-mono text-emerald-400">
                          <ArrowDownRight className="w-3 h-3" /> 落飛
                        </span>
                      )}
                      {isDrifter && (
                        <span className="inline-flex items-center text-[10px] font-mono text-rose-400">
                          <ArrowUpRight className="w-3 h-3" /> 飛升
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono font-bold text-emerald-300">
                    {(r.p_final * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono text-sky-300">
                    {(r.p_place * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono">
                    <span
                      className={`px-1.5 py-0.5 rounded text-[11px] font-semibold ${
                        isValue
                          ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                          : r.ev_win < 0
                          ? "text-rose-400/80"
                          : "text-slate-300"
                      }`}
                    >
                      {r.ev_win >= 0 ? "+" : ""}
                      {(r.ev_win * 100).toFixed(1)}%
                    </span>
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono text-sky-300">
                    {r.kelly_fraction > 0 ? `${(r.kelly_fraction * 100).toFixed(2)}%` : "—"}
                  </td>
                  <td className="py-2.5 px-2 text-slate-500">
                    <ChevronRight className="w-4 h-4" />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
