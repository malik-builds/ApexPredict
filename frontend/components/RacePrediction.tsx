"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { apiBase } from "@/lib/api";
import { FeatureImportance, type FeatureRow } from "./FeatureImportance";
import { PodiumCard } from "./PodiumCard";

type Meta = { circuits: string[]; drivers: string[] };

type Health = {
  status: string;
  model_loaded: boolean;
  metrics?: {
    cv_mae_mean: number;
    cv_r2_mean: number;
  };
};

function useCountUp(target: number, active: boolean, duration = 900) {
  const [v, setV] = useState(0);
  useEffect(() => {
    if (!active || target <= 0) {
      setV(target);
      return;
    }
    const start = performance.now();
    const from = 0;
    let frame: number;
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const ease = 1 - (1 - t) ** 3;
      setV(from + (target - from) * ease);
      if (t < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target, active, duration]);
  return v;
}

export function RacePrediction() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [circuitId, setCircuitId] = useState("monaco");
  const [driverId, setDriverId] = useState("hamilton");
  const [gridPosition, setGridPosition] = useState(5);
  const [pitCount, setPitCount] = useState(2);
  const [pitDur, setPitDur] = useState(24.5);
  const [consPts, setConsPts] = useState(280);
  const [drvPts, setDrvPts] = useState(140);
  const [wet, setWet] = useState(false);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [pred, setPred] = useState<number | null>(null);
  const [podium, setPodium] = useState<number | null>(null);
  const [topFeats, setTopFeats] = useState<FeatureRow[]>([]);

  useEffect(() => {
    fetch("/meta.json")
      .then((r) => r.json())
      .then((m: Meta) => {
        setMeta(m);
        if (m.circuits?.length) setCircuitId((c) => (m.circuits.includes(c) ? c : m.circuits[0]));
        if (m.drivers?.length) setDriverId((d) => (m.drivers.includes(d) ? d : m.drivers[0]));
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const base = apiBase();
    if (!base) return;
    fetch(`${base}/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const runPredict = useCallback(async () => {
    setErr(null);
    setLoading(true);
    try {
      const base = apiBase();
      if (!base) throw new Error("Set NEXT_PUBLIC_API_URL (see .env.local.example)");
      const res = await fetch(`${base}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          driver_id: driverId,
          circuit_id: circuitId,
          grid_position: gridPosition,
          pit_stop_count: pitCount,
          avg_pit_stop_duration: pitDur,
          constructor_points_ytd: consPts,
          driver_points_ytd: drvPts,
          is_wet_race: wet,
        }),
      });
      if (!res.ok) {
        const t = await res.text();
        throw new Error(t || res.statusText);
      }
      const data = await res.json();
      setPred(data.predicted_position);
      setPodium(data.podium_probability);
      setTopFeats(data.top_features || []);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Request failed");
      setPred(null);
      setPodium(null);
      setTopFeats([]);
    } finally {
      setLoading(false);
    }
  }, [circuitId, driverId, gridPosition, pitCount, pitDur, consPts, drvPts, wet]);

  const animated = useCountUp(pred ?? 0, pred != null);

  const circuits = useMemo(() => meta?.circuits ?? [], [meta]);
  const drivers = useMemo(() => meta?.drivers ?? [], [meta]);

  return (
    <div className="grid gap-10 lg:grid-cols-2">
      <section className="rounded-xl border border-neutral-800 bg-[#111] p-6 shadow-xl">
        <h2 className="mb-6 text-sm font-semibold uppercase tracking-widest text-neutral-500">inputs</h2>
        <div className="flex flex-col gap-4">
          <label className="block text-sm text-neutral-400">
            circuit
            <select
              className="mt-1 w-full rounded-lg border border-neutral-700 bg-[#0a0a0a] px-3 py-2 font-mono text-sm text-white"
              value={circuitId}
              onChange={(e) => setCircuitId(e.target.value)}
            >
              {circuits.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-sm text-neutral-400">
            driver
            <select
              className="mt-1 w-full rounded-lg border border-neutral-700 bg-[#0a0a0a] px-3 py-2 font-mono text-sm text-white"
              value={driverId}
              onChange={(e) => setDriverId(e.target.value)}
            >
              {drivers.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-sm text-neutral-400">
            grid position: <span className="font-mono text-[#e10600]">{gridPosition}</span>
            <input
              type="range"
              min={1}
              max={20}
              value={gridPosition}
              onChange={(e) => setGridPosition(Number(e.target.value))}
              className="mt-2 w-full accent-[#e10600]"
            />
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label className="text-sm text-neutral-400">
              pit stops
              <input
                type="number"
                min={0}
                max={8}
                value={pitCount}
                onChange={(e) => setPitCount(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-neutral-700 bg-[#0a0a0a] px-3 py-2 font-mono text-white"
              />
            </label>
            <label className="text-sm text-neutral-400">
              avg pit (s)
              <input
                type="number"
                step={0.1}
                value={pitDur}
                onChange={(e) => setPitDur(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-neutral-700 bg-[#0a0a0a] px-3 py-2 font-mono text-white"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <label className="text-sm text-neutral-400">
              constructor pts YTD
              <input
                type="number"
                value={consPts}
                onChange={(e) => setConsPts(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-neutral-700 bg-[#0a0a0a] px-3 py-2 font-mono text-white"
              />
            </label>
            <label className="text-sm text-neutral-400">
              driver pts YTD
              <input
                type="number"
                value={drvPts}
                onChange={(e) => setDrvPts(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-neutral-700 bg-[#0a0a0a] px-3 py-2 font-mono text-white"
              />
            </label>
          </div>
          <label className="flex cursor-pointer items-center gap-2 text-sm text-neutral-300">
            <input type="checkbox" checked={wet} onChange={(e) => setWet(e.target.checked)} className="accent-[#e10600]" />
            wet race
          </label>
          <button
            type="button"
            onClick={runPredict}
            disabled={loading}
            className="mt-2 rounded-lg bg-[#e10600] py-3 text-sm font-semibold uppercase tracking-wider text-white transition hover:bg-[#ff2210] disabled:opacity-50"
          >
            {loading ? "running…" : "predict"}
          </button>
          {err && <p className="text-sm text-red-400">{err}</p>}
        </div>
      </section>

      <section className="flex flex-col gap-8 rounded-xl border border-neutral-800 bg-[#111] p-6 shadow-xl">
        <h2 className="text-sm font-semibold uppercase tracking-widest text-neutral-500">prediction</h2>
        <div className="flex flex-wrap items-start justify-between gap-8">
          <div>
            <p className="text-xs uppercase tracking-widest text-neutral-500">expected finish</p>
            <p className="font-mono text-6xl font-bold tabular-nums text-white">
              {pred != null ? animated.toFixed(2) : "—"}
            </p>
          </div>
          {podium != null && <PodiumCard probability={podium} />}
        </div>
        <div>
          <h3 className="mb-2 text-xs uppercase tracking-widest text-neutral-500">top feature importances (RF)</h3>
          {topFeats.length > 0 ? <FeatureImportance rows={topFeats} /> : <p className="text-sm text-neutral-600">run a prediction</p>}
        </div>
      </section>

      <section className="rounded-xl border border-neutral-800 bg-[#111] p-6 lg:col-span-2">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-widest text-neutral-500">historical model accuracy</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="rounded-lg border border-neutral-800 bg-[#0a0a0a] p-4">
            <p className="text-xs uppercase text-neutral-500">CV MAE (positions)</p>
            <p className="mt-1 font-mono text-3xl text-white">
              {health?.metrics?.cv_mae_mean != null ? health.metrics.cv_mae_mean.toFixed(3) : "—"}
            </p>
          </div>
          <div className="rounded-lg border border-neutral-800 bg-[#0a0a0a] p-4">
            <p className="text-xs uppercase text-neutral-500">CV R²</p>
            <p className="mt-1 font-mono text-3xl text-white">
              {health?.metrics?.cv_r2_mean != null ? health.metrics.cv_r2_mean.toFixed(3) : "—"}
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
