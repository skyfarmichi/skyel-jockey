import React from "react";
import { TrackBiasState } from "../types/quant";

interface GaugeProps {
  title: string;
  value: number;
  leftLabel: string;
  rightLabel: string;
}

const BipolarGauge: React.FC<GaugeProps> = ({ title, value, leftLabel, rightLabel }) => {
  const clamped = Math.max(-2, Math.min(2, value));
  const pct = ((clamped + 2) / 4) * 100;
  const color =
    Math.abs(clamped) < 0.25
      ? "bg-slate-400"
      : clamped > 0
      ? "bg-emerald-400"
      : "bg-rose-400";

  return (
    <div className="bg-[#0d1420] border border-slate-800 rounded-lg p-3">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] tracking-wider text-slate-400 font-medium">{title}</span>
        <span className="font-mono text-xs font-semibold text-slate-100">
          {value >= 0 ? "+" : ""}
          {value.toFixed(2)}σ
        </span>
      </div>
      <div className="relative h-2 rounded-full bg-slate-800 overflow-hidden">
        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-600 z-10" />
        <div
          className={`absolute top-0 bottom-0 w-2.5 rounded-full -ml-1.5 transition-all ${color}`}
          style={{ left: `${pct}%` }}
        />
      </div>
      <div className="flex justify-between text-[10px] font-mono text-slate-500 mt-1.5">
        <span>{leftLabel}</span>
        <span>{rightLabel}</span>
      </div>
    </div>
  );
};

const TEMPO_LABEL: Record<string, string> = {
  Fast: "快步速",
  Honest: "正常步速",
  Slow: "慢步速",
};

export const TrackBiasGauges: React.FC<{ bias: TrackBiasState; tempo: string }> = ({ bias, tempo }) => {
  const surfaceText = bias.surface === "Turf" ? "草地" : "泥地";
  return (
    <section className="grid grid-cols-1 md:grid-cols-4 gap-3">
      <BipolarGauge
        title="場地速度偏差"
        value={bias.speed_variant_z}
        leftLabel="慢 / 偏軟"
        rightLabel="快 / 偏硬"
      />
      <BipolarGauge
        title="檔位 / 內欄偏差"
        value={bias.rail_bias_z}
        leftLabel="外檔有利"
        rightLabel="內欄有利"
      />
      <BipolarGauge
        title="跑法偏差"
        value={bias.pace_style_bias_z}
        leftLabel="後上有利"
        rightLabel="放頭有利"
      />
      <div className="bg-[#0d1420] border border-slate-800 rounded-lg p-3 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] tracking-wider text-slate-400 font-medium">
            貝葉斯收縮權重
          </span>
          <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-sky-500/10 text-sky-300 border border-sky-500/30">
            僅限{surfaceText}
          </span>
        </div>
        <div className="flex items-baseline justify-between mt-2">
          <div>
            <div className="text-lg font-mono font-bold text-slate-100">
              {Math.round(bias.prior_weight * 100)}%
            </div>
            <div className="text-[10px] text-slate-500">先驗權重</div>
          </div>
          <div className="text-right">
            <div className="text-xs font-mono text-emerald-400">
              預期：{TEMPO_LABEL[tempo] ?? tempo}
            </div>
            <div className="text-[10px] text-slate-500">
              已完成 {bias.completed_surface_races} 場{surfaceText}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
