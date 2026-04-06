"use client";

type Props = {
  probability: number;
  size?: number;
  stroke?: number;
};

export function PodiumCard({ probability, size = 140, stroke = 10 }: Props) {
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(1, probability));
  const dash = c * (1 - pct);

  return (
    <div className="relative flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="absolute rotate-[-90deg]">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="#2a2a2a"
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="#e10600"
          strokeWidth={stroke}
          strokeDasharray={`${c} ${c}`}
          strokeDashoffset={dash}
          strokeLinecap="round"
          className="transition-[stroke-dashoffset] duration-700 ease-out"
        />
      </svg>
      <div className="relative z-10 text-center">
        <p className="font-mono text-2xl text-white tabular-nums">{(pct * 100).toFixed(0)}%</p>
        <p className="text-[10px] uppercase tracking-[0.2em] text-neutral-500">podium</p>
      </div>
    </div>
  );
}
