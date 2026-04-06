from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

WET_RACES: set[tuple[str, str]] = {
    ("2018", "11"),
    ("2019", "11"),
    ("2020", "14"),
    ("2021", "12"),
    ("2021", "15"),
    ("2022", "4"),
    ("2023", "14"),
    ("2023", "17"),
    ("2024", "14"),
}


def _safe_int(x) -> int | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    try:
        return int(float(str(x)))
    except (TypeError, ValueError):
        return None


def _parse_points(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def build_processed_dataframe(
    results_df: pd.DataFrame,
    qual_df: pd.DataFrame,
    pit_df: pd.DataFrame,
) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame()

    r = results_df.copy()
    r["finishing_position"] = r["finishing_position"].map(_safe_int)
    r = r.dropna(subset=["finishing_position"])
    r["points"] = r["points"].map(_parse_points)
    r["round_i"] = r["round"].astype(int)
    r["season_i"] = r["season"].astype(int)

    q = qual_df.copy()
    q["qualifying_position"] = q["qualifying_position"].map(_safe_int)
    q["round_i"] = q["round"].astype(int)
    q["season_i"] = q["season"].astype(int)

    merged = r.merge(
        q[["season_i", "round_i", "driver_id", "qualifying_position"]],
        on=["season_i", "round_i", "driver_id"],
        how="left",
    )
    gr = merged["grid_from_result"].map(_safe_int)
    merged["grid_position"] = merged["qualifying_position"].fillna(gr)
    merged["grid_position"] = merged["grid_position"].fillna(20).astype(int)

    if not pit_df.empty:
        p = pit_df.copy()
        p["round_i"] = p["round"].astype(int)
        p["season_i"] = p["season"].astype(int)
        agg = p.groupby(["season_i", "round_i", "driver_id"], as_index=False).agg(
            pit_stop_count=("pit_stop_duration", "count"),
            avg_pit_stop_duration=("pit_stop_duration", "mean"),
        )
        merged = merged.merge(agg, on=["season_i", "round_i", "driver_id"], how="left")
    merged["pit_stop_count"] = merged.get("pit_stop_count", pd.Series(0, index=merged.index))
    merged["pit_stop_count"] = merged["pit_stop_count"].fillna(0).astype(int)
    if "avg_pit_stop_duration" not in merged.columns:
        merged["avg_pit_stop_duration"] = 25.0
    else:
        med = float(merged["avg_pit_stop_duration"].median())
        if np.isnan(med):
            med = 25.0
        merged["avg_pit_stop_duration"] = merged["avg_pit_stop_duration"].fillna(med)

    merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
    merged = merged.sort_values(["date", "season_i", "round_i", "driver_id"])

    merged["is_wet_race"] = (
        merged.apply(
            lambda row: 1
            if (str(int(row["season_i"])), str(int(row["round_i"]))) in WET_RACES
            else 0,
            axis=1,
        )
    ).astype(int)

    driver_pts_before: list[float] = []
    cons_pts_before: list[float] = []
    drv_avg_circuit: list[float] = []
    cons_avg_circuit: list[float] = []

    drv_season_pts: dict[tuple[int, str], float] = {}
    cons_season_pts: dict[tuple[int, str], float] = {}
    drv_circuit_finishes: dict[tuple[str, str], list[int]] = {}
    cons_circuit_finishes: dict[tuple[str, str], list[int]] = {}

    for _, row in merged.iterrows():
        s = int(row["season_i"])
        c_id = str(row["circuit_id"])
        d_id = str(row["driver_id"])
        co_id = str(row["constructor_id"])
        pos = int(row["finishing_position"])

        d_pts = drv_season_pts.get((s, d_id), 0.0)
        c_pts = cons_season_pts.get((s, co_id), 0.0)
        driver_pts_before.append(d_pts)
        cons_pts_before.append(c_pts)

        dk = (c_id, d_id)
        ck = (c_id, co_id)
        past_d = drv_circuit_finishes.get(dk, [])
        past_c = cons_circuit_finishes.get(ck, [])
        drv_avg_circuit.append(float(np.mean(past_d)) if past_d else float(pos))
        cons_avg_circuit.append(float(np.mean(past_c)) if past_c else float(pos))

        pts = float(row["points"])
        drv_season_pts[(s, d_id)] = d_pts + pts
        cons_season_pts[(s, co_id)] = c_pts + pts
        drv_circuit_finishes.setdefault(dk, []).append(pos)
        cons_circuit_finishes.setdefault(ck, []).append(pos)

    merged["driver_points_ytd"] = driver_pts_before
    merged["constructor_points_ytd"] = cons_pts_before
    merged["driver_avg_finish_this_circuit"] = drv_avg_circuit
    merged["constructor_avg_finish_this_circuit"] = cons_avg_circuit

    out = merged[
        [
            "season_i",
            "round_i",
            "date",
            "circuit_id",
            "driver_id",
            "constructor_id",
            "grid_position",
            "avg_pit_stop_duration",
            "pit_stop_count",
            "constructor_points_ytd",
            "driver_points_ytd",
            "driver_avg_finish_this_circuit",
            "constructor_avg_finish_this_circuit",
            "is_wet_race",
            "finishing_position",
        ]
    ].rename(columns={"season_i": "season", "round_i": "round"})
    return out.reset_index(drop=True)


def save_processed_csv(df: pd.DataFrame, path: Path | None = None) -> Path:
    if path is None:
        path = Path(__file__).resolve().parents[1] / "data" / "processed_races.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
