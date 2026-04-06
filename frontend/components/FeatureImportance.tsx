"use client";

import {
  Bar,
  BarChart,
  ResponsiveContainer,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
} from "recharts";

export type FeatureRow = { feature: string; importance: number; your_value?: string | number };

type Props = {
  rows: FeatureRow[];
};

export function FeatureImportance({ rows }: Props) {
  const data = [...rows]
    .sort((a, b) => a.importance - b.importance)
    .map((r) => ({
      name: r.feature.replace(/_/g, " "),
      importance: r.importance,
    }));

  return (
    <div className="h-48 w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
          <XAxis type="number" domain={[0, "dataMax"]} tick={{ fill: "#888", fontSize: 11 }} axisLine={false} tickLine={false} />
          <YAxis
            type="category"
            dataKey="name"
            width={120}
            tick={{ fill: "#ccc", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            contentStyle={{ background: "#141414", border: "1px solid #333", borderRadius: 8 }}
            labelStyle={{ color: "#fff" }}
            formatter={(v) => [typeof v === "number" ? v.toFixed(3) : String(v), "importance"]}
          />
          <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
            {data.map((_, i) => (
              <Cell key={i} fill={i === data.length - 1 ? "#e10600" : "#5c5c5c"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
