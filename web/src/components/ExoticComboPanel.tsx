import React, { useMemo } from "react";
import { Layers } from "lucide-react";
import { RunnerPrediction } from "../types/quant";

interface ComboRow {
  label: string;
  nos: number[];
  prob: number;
}

function harvilleExactOrder3(p: number[], i: number, j: number, k: number): number {
  const pi = p[i];
  const pj = p[j];
  const pk = p[k];
  const d1 = Math.max(1e-8, 1 - pi);
  const d2 = Math.max(1e-8, 1 - pi - pj);
  return pi * (pj / d1) * (pk / d2);
}

function harvilleQuinella(p: number[], i: number, j: number): number {
  const d1 = Math.max(1e-8, 1 - p[i]);
  const d2 = Math.max(1e-8, 1 - p[j]);
  return p[i] * (p[j] / d1) + p[j] * (p[i] / d2);
}

function harvilleTrio(p: number[], a: number, b: number, c: number): number {
  return (
    harvilleExactOrder3(p, a, b, c) +
    harvilleExactOrder3(p, a, c, b) +
    harvilleExactOrder3(p, b, a, c) +
    harvilleExactOrder3(p, b, c, a) +
    harvilleExactOrder3(p, c, a, b) +
    harvilleExactOrder3(p, c, b, a)
  );
}

export const ExoticComboPanel: React.FC<{ runners: RunnerPrediction[] }> = ({ runners }) => {
  const stats = useMemo(() => {
    const active = runners.filter((r) => !r.scratched_flag && r.p_final > 0);
    if (active.length < 3) return null;

    // Normalize active probabilities to sum strictly to 1.0
    const total = active.reduce((s, r) => s + r.p_final, 0);
    const p = active.map((r) => r.p_final / total);

    // Top 5 Quinella (連贏) pairs (use top 7 runners for fast exact computation)
    const topN = Math.min(7, active.length);
    const qList: ComboRow[] = [];
    for (let i = 0; i < topN; i++) {
      for (let j = i + 1; j < topN; j++) {
        const a = active[i];
        const b = active[j];
        qList.push({
          label: `${a.horse_no} ${a.horse_name} · ${b.horse_no} ${b.horse_name}`,
          nos: [a.horse_no, b.horse_no],
          prob: harvilleQuinella(p, i, j),
        });
      }
    }
    qList.sort((x, y) => y.prob - x.prob);

    // Top 5 Trio (單T) combinations (use top 6 runners = 20 combos)
    const trioN = Math.min(6, active.length);
    const trioList: ComboRow[] = [];
    for (let i = 0; i < trioN; i++) {
      for (let j = i + 1; j < trioN; j++) {
        for (let k = j + 1; k < trioN; k++) {
          const a = active[i];
          const b = active[j];
          const c = active[k];
          trioList.push({
            label: `${a.horse_no} · ${b.horse_no} · ${c.horse_no}（${a.horse_name} / ${b.horse_name} / ${c.horse_name}）`,
            nos: [a.horse_no, b.horse_no, c.horse_no],
            prob: harvilleTrio(p, i, j, k),
          });
        }
      }
    }
    trioList.sort((x, y) => y.prob - x.prob);

    // Sum joint probability for Top-4 / Top-5 / Top-6 Trio box
    const boxProb = (k: number) => {
      const m = Math.min(k, active.length);
      let sum = 0;
      for (let i = 0; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          for (let l = j + 1; l < m; l++) {
            sum += harvilleTrio(p, i, j, l);
          }
        }
      }
      return sum;
    };

    // Approximate Top-3 / Top-4 Quinella box probability
    const qBoxProb = (k: number) => {
      const m = Math.min(k, active.length);
      let sum = 0;
      for (let i = 0; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          sum += harvilleQuinella(p, i, j);
        }
      }
      return sum;
    };

    return {
      topQ: qList.slice(0, 5),
      topTrio: trioList.slice(0, 5),
      qBox3: qBoxProb(3),
      qBox4: qBoxProb(4),
      trioBox5: boxProb(5),
      trioBox6: boxProb(6),
    };
  }, [runners]);

  if (!stats) return null;

  return (
    <section className="grid grid-cols-1 lg:grid-cols-2 gap-3">
      {/* Quinella (連贏) Scanner */}
      <div className="bg-[#0d1420] border border-slate-800 rounded-lg p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Layers className="w-3.5 h-3.5 text-emerald-400" />
            連贏 (Q) 最高機率組合
          </div>
          <div className="font-mono text-[10px] text-slate-400">
            前3複式: <span className="text-emerald-300">{(stats.qBox3 * 100).toFixed(1)}%</span>
            {" · "}
            前4複式: <span className="text-sky-300">{(stats.qBox4 * 100).toFixed(1)}%</span>
          </div>
        </div>
        <div className="space-y-1.5">
          {stats.topQ.map((row, idx) => (
            <div
              key={row.label}
              className="flex items-center justify-between text-xs bg-[#0a101b] border border-slate-800/80 rounded px-2.5 py-1.5"
            >
              <span className="text-slate-200 truncate pr-2">
                <span className="font-mono text-slate-500 mr-1.5">#{idx + 1}</span>
                {row.label}
              </span>
              <span className="font-mono font-semibold text-emerald-300 shrink-0">
                {(row.prob * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Trio (單T) Scanner */}
      <div className="bg-[#0d1420] border border-slate-800 rounded-lg p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Layers className="w-3.5 h-3.5 text-sky-400" />
            單T (Trio) 最高機率組合
          </div>
          <div className="font-mono text-[10px] text-slate-400">
            前5複式: <span className="text-emerald-300">{(stats.trioBox5 * 100).toFixed(1)}%</span>
            {" · "}
            前6複式: <span className="text-sky-300">{(stats.trioBox6 * 100).toFixed(1)}%</span>
          </div>
        </div>
        <div className="space-y-1.5">
          {stats.topTrio.map((row, idx) => (
            <div
              key={row.label}
              className="flex items-center justify-between text-xs bg-[#0a101b] border border-slate-800/80 rounded px-2.5 py-1.5"
            >
              <span className="text-slate-200 truncate pr-2">
                <span className="font-mono text-slate-500 mr-1.5">#{idx + 1}</span>
                {row.label}
              </span>
              <span className="font-mono font-semibold text-sky-300 shrink-0">
                {(row.prob * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
