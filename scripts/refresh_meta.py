#!/usr/bin/env python3
import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root / "backend" / "data" / "processed_races.csv")
meta = {
    "circuits": sorted(df["circuit_id"].astype(str).unique().tolist()),
    "drivers": sorted(df["driver_id"].astype(str).unique().tolist()),
}
out = root / "frontend" / "public" / "meta.json"
out.write_text(json.dumps(meta))
print(f"Wrote {out} ({len(meta['circuits'])} circuits, {len(meta['drivers'])} drivers)")
