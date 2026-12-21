import React, { useCallback, useEffect, useMemo, useState } from "react";
import { HeaderStatusBar } from "./components/HeaderStatusBar";
import { MeetingControlBar } from "./components/MeetingControlBar";
import { TrackBiasGauges } from "./components/TrackBiasGauges";
import { RaceCardMatrix } from "./components/RaceCardMatrix";
import { ExoticComboPanel } from "./components/ExoticComboPanel";
import { ShapDrawer } from "./components/ShapDrawer";
import { BacktestView } from "./components/BacktestView";
import { DEMO_BACKTEST, DEMO_MEETINGS } from "./data/mockLive";
import { BacktestReport, LiveMeetingPayload, RunnerPrediction } from "./types/quant";

export function App() {
  const [activeTab, setActiveTab] = useState<"live" | "backtest">("live");
  const [meetingsByDate, setMeetingsByDate] = useState<Record<string, LiveMeetingPayload>>(() => {
    const map: Record<string, LiveMeetingPayload> = {};
    DEMO_MEETINGS.forEach((m) => {
      map[m.race_date] = m;
    });
    return map;
  });
  const [selectedDate, setSelectedDate] = useState<string>(DEMO_MEETINGS[0].race_date);
  const [selectedRaceNo, setSelectedRaceNo] = useState<number>(
    DEMO_MEETINGS[0].races[DEMO_MEETINGS[0].races.length - 1].race_no
  );
  const [report, setReport] = useState<BacktestReport>(DEMO_BACKTEST);
  const [isLiveData, setIsLiveData] = useState(false);
  const [isTriggering, setIsTriggering] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [selectedRunner, setSelectedRunner] = useState<RunnerPrediction | null>(null);

  const workerUrl = (import.meta.env.VITE_WORKER_URL as string | undefined)?.replace(/\/$/, "");

  const safeParseJson = async (res: Response): Promise<unknown> => {
    const text = await res.text();
    // Guard against Python json.dumps non-standard bare NaN/Infinity tokens
    return JSON.parse(text.replace(/:\s*-?(?:NaN|Infinity)\b/g, ": null"));
  };

  const parseMeetingJson = (json: unknown): LiveMeetingPayload | null => {
    const obj = json as Record<string, unknown>;
    if (Array.isArray(obj?.races) && obj.races.length > 0) {
      return obj as unknown as LiveMeetingPayload;
    }
    if (Array.isArray(obj?.runners) && obj.runners.length > 0) {
      return {
        race_date: String(obj.race_date),
        updated_at_utc: String(obj.updated_at_utc ?? ""),
        model_version: "live",
        races: [obj as never],
      };
    }
    return null;
  };

  const rawBase = (import.meta.env.VITE_GITHUB_RAW_BASE as string | undefined)?.replace(/\/$/, "");

  const loadForDate = useCallback(
    async (dateToLoad: string, showMissingNotice = false, allowAnyLiveDate = false) => {
      try {
        const candidates = [
          `/data/live/predictions_${dateToLoad}.json`,
          `/data/live/predictions_live.json`,
          ...(rawBase
            ? [
                `${rawBase}/predictions_${dateToLoad}.json`,
                `${rawBase}/predictions_live.json`,
              ]
            : []),
        ];
        for (const url of candidates) {
          const res = await fetch(url, { cache: "no-store" });
          if (!res.ok) continue;
          const contentType = res.headers.get("content-type") || "";
          if (!contentType.includes("json")) continue;
          const parsed = parseMeetingJson(await safeParseJson(res));
          if (!parsed) continue;

          if (parsed.race_date === dateToLoad || (allowAnyLiveDate && parsed.races.length > 0)) {
            setMeetingsByDate((prev) => ({ ...prev, [parsed.race_date]: parsed }));
            if (parsed.race_date !== dateToLoad) {
              setSelectedDate(parsed.race_date);
              setSelectedRaceNo(parsed.races[0].race_no);
            } else {
              setSelectedRaceNo((prev) =>
                parsed.races.some((r) => r.race_no === prev) ? prev : parsed.races[0].race_no
              );
            }
            setIsLiveData(true);
            setStatusMessage(null);
            return;
          }
        }
        if (showMissingNotice) {
          setStatusMessage(
            `暫時未搵到 ${dateToLoad} 嘅已產生預測 JSON（predictions_${dateToLoad}.json）。可以喺 GitHub Actions 執行 02_intraday_live_loop.yml 並填入該日期，或複製右邊指令於本機跑。`
          );
        }
      } catch {
        if (showMissingNotice) {
          setStatusMessage(`無法讀取 ${dateToLoad} 嘅實時預測，目前保留預覽數據。`);
        }
      }
    },
    [rawBase]
  );

  const loadBacktest = useCallback(async () => {
    try {
      const urls = [
        "/data/live/backtest_report.json",
        ...(rawBase ? [`${rawBase}/backtest_report.json`] : []),
      ];
      for (const url of urls) {
        const res = await fetch(url, { cache: "no-store" });
        if (!res.ok) continue;
        const contentType = res.headers.get("content-type") || "";
        if (!contentType.includes("json")) continue;
        const btJson = await res.json();
        if (btJson?.folds?.length) {
          setReport(btJson);
          return;
        }
      }
    } catch {
      // Keep preview report when static artifact isn't published yet
    }
  }, [rawBase]);

  const loadMeetingsIndex = useCallback(async () => {
    try {
      const urls = [
        "/data/live/meetings_index.json",
        ...(rawBase ? [`${rawBase}/meetings_index.json`] : []),
      ];
      for (const url of urls) {
        const res = await fetch(url, { cache: "no-store" });
        if (!res.ok) continue;
        const ct = res.headers.get("content-type") || "";
        if (!ct.includes("json")) continue;
        const idx = (await res.json()) as { dates?: string[] };
        if (!Array.isArray(idx?.dates) || idx.dates.length === 0) continue;

        const fetched: Record<string, LiveMeetingPayload> = {};
        await Promise.all(
          idx.dates.slice(0, 12).map(async (d) => {
            const pUrl = url.replace("meetings_index.json", `predictions_${d}.json`);
            try {
              const pr = await fetch(pUrl, { cache: "no-store" });
              if (!pr.ok) return;
              const pct = pr.headers.get("content-type") || "";
              if (!pct.includes("json")) return;
              const parsed = parseMeetingJson(await safeParseJson(pr));
              if (parsed && parsed.races.length > 0) {
                fetched[parsed.race_date] = parsed;
              }
            } catch {
              // Skip unreadable individual archive
            }
          })
        );
        if (Object.keys(fetched).length > 0) {
          setMeetingsByDate((prev) => ({ ...prev, ...fetched }));
          const newestDate = Object.keys(fetched).sort().reverse()[0];
          setSelectedDate((prev) => (fetched[prev] ? prev : newestDate));
          setIsLiveData(true);
          return;
        }
      }
    } catch {
      // Fall back to predictions_live.json discovery
    }
  }, [rawBase]);

  useEffect(() => {
    loadMeetingsIndex();
    loadBacktest();
  }, [loadMeetingsIndex, loadBacktest]);

  useEffect(() => {
    loadForDate(selectedDate, false, true);
    const timer = window.setInterval(() => loadForDate(selectedDate, false, false), 60_000);
    return () => window.clearInterval(timer);
  }, [selectedDate, loadForDate]);

  const availableDates = useMemo(
    () => Object.keys(meetingsByDate).sort(),
    [meetingsByDate]
  );

  const activeMeeting = meetingsByDate[selectedDate];
  const fallbackMeeting = DEMO_MEETINGS[0];
  const displayedMeeting = activeMeeting ?? fallbackMeeting;
  const activeRace =
    displayedMeeting.races.find((r) => r.race_no === selectedRaceNo) ?? displayedMeeting.races[0];

  const handleDateChange = (newDate: string) => {
    if (!newDate) return;
    setSelectedDate(newDate);
    setSelectedRunner(null);
    const localMatch = meetingsByDate[newDate];
    if (localMatch) {
      setSelectedRaceNo(localMatch.races[0].race_no);
      setStatusMessage(null);
    } else {
      loadForDate(newDate, true);
    }
  };

  const handleRaceChange = (raceNo: number) => {
    setSelectedRaceNo(raceNo);
    setSelectedRunner(null);
  };

  const handleTrigger02 = async () => {
    // Simple zero-setup mode: copy selected date & open GitHub Actions 02 workflow directly
    if (!workerUrl) {
      try {
        await navigator.clipboard.writeText(selectedDate);
      } catch {
        // Ignore clipboard errors
      }
      const actionsUrl =
        "https://github.com/skyfarmichi/skyel-jockey/actions/workflows/02_intraday_live_loop.yml";
      window.open(actionsUrl, "_blank", "noopener,noreferrer");
      setStatusMessage(
        `已複製日期 ${selectedDate} 並打開 GitHub Actions「02」頁面！撳 Run workflow → 貼上日期就即刻開始預測。`
      );
      return;
    }
    const cachedPass = window.sessionStorage.getItem("hkjc_trigger_passcode") || "";
    const passcode =
      cachedPass || window.prompt("輸入觸發密碼（若 Worker 未設 TRIGGER_PASSCODE 可留空）：") || "";
    if (passcode) {
      window.sessionStorage.setItem("hkjc_trigger_passcode", passcode);
    }

    setIsTriggering(true);
    setStatusMessage(null);
    try {
      const res = await fetch(`${workerUrl}/api/trigger-02`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ race_date: selectedDate, passcode }),
      });
      const json = (await res.json()) as { ok?: boolean; error?: string };
      if (!res.ok || !json.ok) {
        if (res.status === 401) window.sessionStorage.removeItem("hkjc_trigger_passcode");
        setStatusMessage(`觸發失敗：${json.error || res.statusText}`);
      } else {
        setStatusMessage(
          `已成功觸發 GitHub Actions 02（${selectedDate}）！大約 1–2 分鐘後自動更新，屆時按「載入該日預測」即可睇到最新預測。`
        );
      }
    } catch {
      setStatusMessage("無法連線至 Cloudflare Worker，請檢查 VITE_WORKER_URL 及 CORS 設定。");
    } finally {
      setIsTriggering(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#070b12] text-slate-100 flex flex-col">
      <HeaderStatusBar
        race={activeRace}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onRefresh={() => loadForDate(selectedDate, true)}
        isLiveData={isLiveData}
      />

      <main className="max-w-7xl w-full mx-auto px-4 py-5 space-y-4 flex-1">
        {activeTab === "live" ? (
          <>
            <MeetingControlBar
              selectedDate={selectedDate}
              availableDates={availableDates}
              races={activeMeeting ? activeMeeting.races : []}
              selectedRaceNo={selectedRaceNo}
              statusMessage={statusMessage}
              isTriggering={isTriggering}
              onDateChange={handleDateChange}
              onRaceChange={handleRaceChange}
              onLoadPrediction={() => loadForDate(selectedDate, true)}
              onTrigger02={handleTrigger02}
            />

            <TrackBiasGauges bias={activeRace.bias} tempo={activeRace.projected_tempo} />

            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400 px-1">
              <span>撳任何一匹馬睇五大 SHAP 主因及哈維爾前三位置率</span>
              <span>
                模型：{displayedMeeting.model_version} · 每 60 秒自動更新 · 最新快照：{activeRace.updated_at_utc}
              </span>
            </div>

            <RaceCardMatrix
              runners={activeRace.runners}
              selectedId={selectedRunner?.horse_id ?? null}
              onSelect={setSelectedRunner}
            />

            <ExoticComboPanel runners={activeRace.runners} />
          </>
        ) : (
          <BacktestView report={report} />
        )}
      </main>

      <ShapDrawer runner={selectedRunner} onClose={() => setSelectedRunner(null)} />
    </div>
  );
}

export default App;
