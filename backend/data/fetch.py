from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

BASE_URL = "https://api.jolpi.ca/ergast"
REQUEST_DELAY_S = 0.15
TIMEOUT_S = 60
PAGE_LIMIT = 1000
SEASONS = range(2018, 2025)


def _get_json(path: str) -> dict[str, Any]:
    url = f"{BASE_URL}{path}"
    if "?" in path:
        sep = "&"
    else:
        sep = "?"
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            time.sleep(REQUEST_DELAY_S)
            req = Request(url, headers={"User-Agent": "ApexPredict/1.0 (educational)"})
            with urlopen(req, timeout=TIMEOUT_S) as resp:
                raw = resp.read().decode("utf-8")
            return json.loads(raw)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = e
            wait = 1.5 * (2**attempt)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


def fetch_season_results(year: int) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    offset = 0
    total = 1
    while offset < total:
        data = _get_json(f"/f1/{year}/results.json?limit={PAGE_LIMIT}&offset={offset}")
        mrd = data.get("MRData") or {}
        total = int(mrd.get("total", 0))
        races = (mrd.get("RaceTable") or {}).get("Races") or []
        if not races:
            break
        step = 0
        for race in races:
            key = (str(race.get("season", year)), str(race.get("round", "")))
            if key not in merged:
                merged[key] = {k: v for k, v in race.items() if k != "Results"}
                merged[key]["Results"] = []
            chunk = race.get("Results") or []
            merged[key]["Results"].extend(chunk)
            step += len(chunk)
        offset += step
    return list(merged.values())


def fetch_season_qualifying(year: int) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    offset = 0
    total = 1
    while offset < total:
        data = _get_json(f"/f1/{year}/qualifying.json?limit={PAGE_LIMIT}&offset={offset}")
        mrd = data.get("MRData") or {}
        total = int(mrd.get("total", 0))
        races = (mrd.get("RaceTable") or {}).get("Races") or []
        if not races:
            break
        step = 0
        for race in races:
            key = (str(race.get("season", year)), str(race.get("round", "")))
            if key not in merged:
                merged[key] = {k: v for k, v in race.items() if k != "QualifyingResults"}
                merged[key]["QualifyingResults"] = []
            chunk = race.get("QualifyingResults") or []
            merged[key]["QualifyingResults"].extend(chunk)
            step += len(chunk)
        offset += step
    return list(merged.values())


def fetch_race_pitstops(year: int, round_no: str) -> list[dict[str, Any]]:
    path = f"/f1/{year}/{round_no}/pitstops.json?limit={PAGE_LIMIT}&offset=0"
    data = _get_json(path)
    mrd = data.get("MRData") or {}
    rt = mrd.get("RaceTable") or {}
    races = rt.get("Races") or []
    if not races:
        return []
    return races[0].get("PitStops") or []


def load_raw_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download API data and return (results_rows, qualifying_rows, pit_rows)."""
    result_rows: list[dict[str, Any]] = []
    qual_rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []

    seen_pit_keys: set[tuple[str, str]] = set()

    for year in SEASONS:
        races_res = fetch_season_results(year)
        for race in races_res:
            season = str(race.get("season", year))
            rnd = str(race.get("round", ""))
            circuit = race.get("Circuit") or {}
            circuit_id = circuit.get("circuitId", "")
            date = race.get("date", "")
            for res in race.get("Results") or []:
                drv = res.get("Driver") or {}
                cons = res.get("Constructor") or {}
                pos = res.get("position")
                pts = res.get("points", "0")
                result_rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "date": date,
                        "circuit_id": circuit_id,
                        "driver_id": drv.get("driverId", ""),
                        "constructor_id": cons.get("constructorId", ""),
                        "finishing_position": pos,
                        "grid_from_result": res.get("grid"),
                        "status": res.get("status", ""),
                        "points": pts,
                    }
                )

        races_qu = fetch_season_qualifying(year)
        for race in races_qu:
            season = str(race.get("season", year))
            rnd = str(race.get("round", ""))
            circuit = race.get("Circuit") or {}
            circuit_id = circuit.get("circuitId", "")
            for qr in race.get("QualifyingResults") or []:
                drv = qr.get("Driver") or {}
                cons = qr.get("Constructor") or {}
                qual_rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "circuit_id": circuit_id,
                        "driver_id": drv.get("driverId", ""),
                        "constructor_id": cons.get("constructorId", ""),
                        "qualifying_position": qr.get("position"),
                    }
                )

        rounds_in_season = sorted(
            {str(r.get("round", "")) for r in races_res if r.get("round") is not None},
            key=lambda x: int(x) if x.isdigit() else 0,
        )
        for rnd in rounds_in_season:
            key = (str(year), rnd)
            if key in seen_pit_keys:
                continue
            seen_pit_keys.add(key)
            try:
                stops = fetch_race_pitstops(year, rnd)
            except Exception:
                stops = []
            for ps in stops:
                dur = ps.get("duration")
                try:
                    dur_f = float(dur) if dur is not None else float("nan")
                except (TypeError, ValueError):
                    dur_f = float("nan")
                pit_rows.append(
                    {
                        "season": str(year),
                        "round": rnd,
                        "driver_id": ps.get("driverId", ""),
                        "pit_stop_duration": dur_f,
                    }
                )

    return (
        pd.DataFrame(result_rows),
        pd.DataFrame(qual_rows),
        pd.DataFrame(pit_rows),
    )


def main() -> None:
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from backend.model.features import build_processed_dataframe, save_processed_csv

    results_df, qual_df, pit_df = load_raw_frames()
    processed = build_processed_dataframe(results_df, qual_df, pit_df)
    out = save_processed_csv(processed)
    print(f"Wrote {out} ({len(processed)} rows)")


if __name__ == "__main__":
    main()
