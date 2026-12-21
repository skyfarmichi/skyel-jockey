import React from "react";
import { X } from "lucide-react";
import { RunnerPrediction } from "../types/quant";

interface Props {
  runner: RunnerPrediction | null;
  onClose: () => void;
}

export const ShapDrawer: React.FC<Props> = ({ runner, onClose }) => {
  if (!runner) return null;
  const maxImpact = Math.max(0.05, ...runner.shap_top.map((d) => Math.abs(d.impact)));

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`${runner.horse_name} SHAP 特徵解釋`}
      className="fixed inset-y-0 right-0 w-full max-w-md bg-[#0a101b] border-l border-slate-800 shadow-2xl z-30 flex flex-col"
    >
      <div className="p-4 border-b border-slate-800 flex items-center justify-between">
        <div>
          <div className="text-[10px] font-mono tracking-wider text-emerald-400">
            SHAP 特徵解釋 · 五大主因
          </div>
          <h2 className="text-base font-bold text-slate-100 mt-0.5">
            {runner.horse_no} 號 {runner.horse_name}
          </h2>
          <p className="text-xs text-slate-400">
            {runner.jockey_name} · {runner.trainer_name} · {runner.draw} 檔
          </p>
        </div>
        <button
          onClick={onClose}
          aria-label="關閉 SHAP 視窗"
          className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="p-4 space-y-4 overflow-y-auto flex-1">
        <div className="grid grid-cols-3 gap-2 font-mono text-center">
          <div className="bg-[#0d1420] border border-slate-800 rounded p-2">
            <div className="text-[10px] text-slate-400">最終勝率</div>
            <div className="text-sm font-bold text-emerald-300">
              {(runner.p_final * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-[#0d1420] border border-slate-800 rounded p-2">
            <div className="text-[10px] text-slate-400">前三位置率</div>
            <div className="text-sm font-bold text-sky-300">
              {(runner.p_place * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-[#0d1420] border border-slate-800 rounded p-2">
            <div className="text-[10px] text-slate-400">獨贏 EV</div>
            <div
              className={`text-sm font-bold ${
                runner.ev_win > 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {runner.ev_win >= 0 ? "+" : ""}
              {(runner.ev_win * 100).toFixed(1)}%
            </div>
          </div>
        </div>

        <div className="space-y-3">
          {runner.shap_top.map((d) => {
            const widthPct = (Math.abs(d.impact) / maxImpact) * 100;
            const isPos = d.direction === "pos";
            return (
              <div key={d.feature} className="bg-[#0d1420] border border-slate-800 rounded-lg p-3">
                <div className="flex items-center justify-between text-xs mb-1 gap-2">
                  <span className="text-slate-200 font-medium">{d.label}</span>
                  <span
                    className={`font-mono font-semibold shrink-0 ${
                      isPos ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {isPos ? "+" : ""}
                    {d.impact.toFixed(2)}
                  </span>
                </div>
                <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full ${isPos ? "bg-emerald-400" : "bg-rose-400"}`}
                    style={{ width: `${widthPct}%` }}
                  />
                </div>
                <div className="text-[10px] font-mono text-slate-500 mt-1">{d.feature}</div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
