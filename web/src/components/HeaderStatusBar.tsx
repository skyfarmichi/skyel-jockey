import React from "react";
import { Activity, BarChart3, CloudRain, Compass, RefreshCw } from "lucide-react";
import { LiveRaceCard } from "../types/quant";

interface Props {
  race: LiveRaceCard;
  activeTab: "live" | "backtest";
  onTabChange: (tab: "live" | "backtest") => void;
  onRefresh: () => void;
  isLiveData: boolean;
}

const COURSE_LABEL: Record<string, string> = {
  ST: "沙田",
  HV: "跑馬地",
};

const SURFACE_LABEL: Record<string, string> = {
  Turf: "草地",
  AWT: "泥地",
};

export const HeaderStatusBar: React.FC<Props> = ({
  race,
  activeTab,
  onTabChange,
  onRefresh,
  isLiveData,
}) => {
  return (
    <header className="border-b border-slate-800 bg-[#0a101b]/95 backdrop-blur sticky top-0 z-20">
      <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center text-emerald-400 font-bold font-mono text-sm">
            HQ
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-wide text-slate-100">
                HKJC 量化預測終端 <span className="text-emerald-400 font-mono text-xs">v2.0</span>
              </h1>
              <span
                className={`px-1.5 py-0.5 text-[10px] font-mono rounded border ${
                  isLiveData
                    ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30"
                    : "bg-amber-500/10 text-amber-300 border-amber-500/30"
                }`}
              >
                {isLiveData ? "實時數據" : "預覽數據"}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400 font-mono mt-0.5">
              <span>
                {race.race_date} · {COURSE_LABEL[race.racecourse] ?? race.racecourse} 第 {race.race_no} 場 · {race.distance}米 {SURFACE_LABEL[race.surface] ?? race.surface}
              </span>
              {race.rail_config && (
                <span className="flex items-center gap-1 text-sky-300">
                  <Compass className="w-3 h-3" /> {race.rail_config} 賽道
                </span>
              )}
              <span>
                場地：<strong className="text-slate-200">{race.going}</strong>
              </span>
              <span className="flex items-center gap-1">
                <CloudRain className="w-3 h-3 text-slate-400" />
                {race.weather.temp_c}°C · 濕度 {race.weather.humidity_pct}% · 雨量 {race.weather.rainfall_mm}mm
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg bg-slate-900 border border-slate-800 p-0.5">
            <button
              onClick={() => onTabChange("live")}
              className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition ${
                activeTab === "live"
                  ? "bg-slate-800 text-emerald-400"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Activity className="w-3.5 h-3.5" /> 即時排位
            </button>
            <button
              onClick={() => onTabChange("backtest")}
              className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition ${
                activeTab === "backtest"
                  ? "bg-slate-800 text-emerald-400"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" /> 回測及模型健康
            </button>
          </div>
          <button
            onClick={onRefresh}
            aria-label="重新整理數據"
            className="p-2 rounded-lg bg-slate-900 border border-slate-800 text-slate-400 hover:text-emerald-400 hover:border-emerald-500/40 transition"
            title={`最後更新：${race.updated_at_utc}`}
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
};
