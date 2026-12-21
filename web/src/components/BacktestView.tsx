import React from "react";
import { ShieldCheck } from "lucide-react";
import { BacktestReport } from "../types/quant";

export const BacktestView: React.FC<{ report: BacktestReport }> = ({ report }) => {
  return (
    <div className="space-y-4">
      <div className="bg-[#0d1420] border border-slate-800 rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-400">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs font-mono tracking-wider text-slate-400">
              冠軍 / 挑戰者晉升門檻
            </div>
            <div className="text-sm font-semibold text-slate-100 mt-0.5">
              {report.latest_gate.model_version}{" "}
              <span
                className={`ml-2 px-1.5 py-0.5 text-[10px] font-mono rounded ${
                  report.latest_gate.promoted
                    ? "bg-emerald-500/15 text-emerald-400"
                    : "bg-rose-500/15 text-rose-400"
                }`}
              >
                {report.latest_gate.promoted ? "已晉升" : "已拒絕"}
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">{report.latest_gate.reason}</p>
          </div>
        </div>
        <div className="text-right font-mono text-xs text-slate-400">
          <div>
            假設抽水率：<span className="text-slate-200">{report.takeout_pct}%</span>
          </div>
          <div>
            現行冠軍模型：<span className="text-emerald-400">{report.champion_version}</span>
          </div>
        </div>
      </div>

      <div className="bg-[#0d1420] border border-slate-800 rounded-lg overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 text-xs font-semibold tracking-wider text-slate-300">
          滾動季節回測表現（市場基準 vs 賽前模型 vs 即場偏差修正）
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[10px] text-slate-400 bg-[#0a101b]">
                <th className="py-2 px-4">季份</th>
                <th className="py-2 px-2 text-right">出賽馬次</th>
                <th className="py-2 px-2 text-right">市場 Log Loss</th>
                <th className="py-2 px-2 text-right">賽前 Log Loss</th>
                <th className="py-2 px-2 text-right">即場 Log Loss</th>
                <th className="py-2 px-2 text-right">校準誤差 ECE</th>
                <th className="py-2 px-2 text-right">平注 ROI</th>
                <th className="py-2 px-2 text-right">凱利 ROI</th>
                <th className="py-2 px-4 text-right">最大回撤</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {report.folds.map((f) => (
                <tr key={f.season} className="hover:bg-slate-800/30">
                  <td className="py-2.5 px-4 text-slate-200 font-semibold">{f.season}</td>
                  <td className="py-2.5 px-2 text-right text-slate-400">
                    {f.n_runners.toLocaleString()}
                  </td>
                  <td className="py-2.5 px-2 text-right text-slate-400">
                    {f.log_loss_market.toFixed(4)}
                  </td>
                  <td className="py-2.5 px-2 text-right text-sky-300">
                    {f.log_loss_prerace.toFixed(4)}
                  </td>
                  <td className="py-2.5 px-2 text-right text-emerald-400 font-bold">
                    {f.log_loss_intraday.toFixed(4)}
                  </td>
                  <td className="py-2.5 px-2 text-right text-slate-300">
                    {f.ece_intraday.toFixed(3)}
                  </td>
                  <td className="py-2.5 px-2 text-right text-emerald-300">
                    +{f.roi_flat_pct.toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 text-right text-emerald-400 font-semibold">
                    +{f.roi_kelly_pct.toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-4 text-right text-rose-300">
                    -{f.max_drawdown_pct.toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="bg-[#0d1420] border border-slate-800 rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="text-xs font-semibold tracking-wider text-slate-300">
            校準曲線（預測勝率 vs 實際勝出率）
          </div>
          <div className="flex items-center gap-3 text-[10px] font-mono text-slate-400">
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2 rounded-sm bg-sky-500/60 inline-block" /> 預測均值
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-1 h-2.5 bg-emerald-400 inline-block" /> 實際勝率
            </span>
          </div>
        </div>
        <div className="space-y-2">
          {report.calibration_bins.map((b) => (
            <div key={b.bin_mid} className="grid grid-cols-12 items-center gap-2 font-mono text-[11px]">
              <div className="col-span-2 text-slate-400">
                {(b.pred_mean * 100).toFixed(1)}% 區間
              </div>
              <div className="col-span-7 relative h-3 bg-slate-800 rounded overflow-hidden">
                <div
                  className="absolute inset-y-0 left-0 bg-sky-500/40"
                  style={{ width: `${Math.min(100, b.pred_mean * 200)}%` }}
                />
                <div
                  className="absolute inset-y-0 w-1 bg-emerald-400"
                  style={{ left: `${Math.min(99, b.obs_rate * 200)}%` }}
                />
              </div>
              <div className="col-span-3 text-right text-slate-300">
                實際 {(b.obs_rate * 100).toFixed(1)}% <span className="text-slate-500">(樣本={b.count})</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
