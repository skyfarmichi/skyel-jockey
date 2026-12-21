import React, { useState } from "react";
import { Calendar, Check, Copy, Play, Zap } from "lucide-react";
import { LiveRaceCard } from "../types/quant";

interface Props {
  selectedDate: string;
  availableDates: string[];
  races: LiveRaceCard[];
  selectedRaceNo: number;
  statusMessage: string | null;
  isTriggering: boolean;
  onDateChange: (date: string) => void;
  onRaceChange: (raceNo: number) => void;
  onLoadPrediction: () => void;
  onTrigger02: () => void;
}

const COURSE_SHORT: Record<string, string> = {
  ST: "沙田",
  HV: "谷草",
};

export const MeetingControlBar: React.FC<Props> = ({
  selectedDate,
  availableDates,
  races,
  selectedRaceNo,
  statusMessage,
  isTriggering,
  onDateChange,
  onRaceChange,
  onLoadPrediction,
  onTrigger02,
}) => {
  const [copied, setCopied] = useState(false);

  const raceByNo = new Map<number, LiveRaceCard>();
  races.forEach((r) => raceByNo.set(r.race_no, r));

  // Show loaded race numbers, or 1..10 selector grid when picking an unfetched date
  const raceNumbers = races.length > 0 ? races.map((r) => r.race_no) : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const cliCmd = `python -m scripts.predict_live --date ${selectedDate} --race-no ${selectedRaceNo}`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(cliCmd);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures in restricted browser contexts
    }
  };

  return (
    <section className="bg-[#0d1420] border border-slate-800 rounded-lg p-3 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Race Day Selector */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-400">
            <Calendar className="w-3.5 h-3.5 text-emerald-400" />
            選擇賽馬日：
          </span>

          <input
            type="date"
            aria-label="選擇預測賽馬日"
            value={selectedDate}
            onChange={(e) => onDateChange(e.target.value)}
            className="bg-[#0a101b] border border-slate-700 rounded-md px-2.5 py-1.5 text-xs font-mono text-slate-100 focus:outline-none focus:border-emerald-500"
          />

          <div className="flex flex-wrap items-center gap-1.5">
            {availableDates.map((d) => {
              const active = d === selectedDate;
              return (
                <button
                  key={d}
                  onClick={() => onDateChange(d)}
                  className={`px-2 py-1 rounded text-[11px] font-mono border transition ${
                    active
                      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                      : "bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200"
                  }`}
                >
                  {d}
                </button>
              );
            })}
          </div>
        </div>

        {/* Trigger / Load buttons */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={onLoadPrediction}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800/80 text-slate-200 border border-slate-700 hover:bg-slate-800 transition"
          >
            <Play className="w-3.5 h-3.5" /> 載入該日預測
          </button>
          <button
            onClick={onTrigger02}
            disabled={isTriggering}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/25 disabled:opacity-50 transition"
          >
            <Zap className="w-3.5 h-3.5" />
            {isTriggering ? "觸發中..." : "觸發 02 預測"}
          </button>
        </div>
      </div>

      {/* Race Number Selector */}
      <div className="flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-2.5">
        <span className="text-[11px] font-mono text-slate-400 pr-1">場次：</span>
        {raceNumbers.map((rNo) => {
          const info = raceByNo.get(rNo);
          const active = rNo === selectedRaceNo;
          const surfTag = info ? (info.surface === "Turf" ? "草" : "泥") : "";
          const courseTag = info ? COURSE_SHORT[info.racecourse] ?? info.racecourse : "";

          return (
            <button
              key={rNo}
              onClick={() => onRaceChange(rNo)}
              className={`px-2.5 py-1.5 rounded-md text-xs font-mono font-medium transition border ${
                active
                  ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                  : info
                  ? "bg-slate-900/60 text-slate-300 border-slate-800 hover:text-slate-100 hover:border-slate-700"
                  : "bg-slate-900/30 text-slate-500 border-slate-800/60 hover:text-slate-300"
              }`}
            >
              第 {rNo} 場
              {info && (
                <span className="ml-1.5 text-[10px] opacity-75">
                  {courseTag} {info.distance}米{surfTag}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Friendly status banner for unfetched dates + copyable CLI command */}
      {statusMessage && (
        <div className="flex flex-wrap items-center justify-between gap-2 bg-amber-500/10 border border-amber-500/30 rounded-md px-3 py-2 text-[11px] text-amber-200">
          <span>{statusMessage}</span>
          <button
            onClick={handleCopy}
            className="inline-flex items-center gap-1 font-mono text-[10px] px-2 py-1 rounded bg-[#0a101b] border border-amber-500/30 text-amber-300 hover:bg-slate-900 transition"
            title={cliCmd}
          >
            {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
            {copied ? "已複製指令" : `複製指令：${cliCmd}`}
          </button>
        </div>
      )}
    </section>
  );
};
