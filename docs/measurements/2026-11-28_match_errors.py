"""Error of the predicted tile offset on the 2026-11-28 Spectra 300 image-shift map (run 2fcfb2c7b99d), read-only.

Each tile is matched against the one before it in the run's order, with match_tiles' own code and a wide search
(0.45 of the field), and the found offset is compared with the offset from the run's recorded positions.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pytemlib_mcp.analysis_server.map_tools import MapTools

record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tiles_dir = Path(sys.argv[2])
tile = record["outputs"]["tile"]
keys, at, fov = tile["keys"], tile["stage_xy_m"], float(tile["fov_m"])
files = {p.name.split("_", 1)[1].removesuffix(".npy"): p for p in tiles_dir.glob("*.npy")}
images = {k: np.load(files[k.removesuffix(".h5")]) for k in keys if k.removesuffix(".h5") in files}
store = SimpleNamespace(client={k: SimpleNamespace(structure_family="array", read=lambda v=v: v) for k, v in images.items()})
tools = SimpleNamespace(store=store)
rows = []
for n in range(1, len(keys)):
    a, b = keys[n - 1], keys[n]
    if a not in images or b not in images:
        continue
    offset = [at[n][0] - at[n - 1][0], at[n][1] - at[n - 1][1]]
    if max(abs(offset[0]), abs(offset[1])) > 0.9 * fov:
        continue
    reply = MapTools.match_tiles(tools, b, a, offset, fov, search_m=0.45 * fov)
    err = reply.get("error_xy_m")
    rows.append((n, reply["matched"], reply.get("score"), None if err is None else [e / fov for e in err], reply.get("reason")))
for r in rows:
    print(r)
errs = np.array([max(abs(e) for e in r[3]) for r in rows if r[1] and r[3] is not None])
print("pairs", len(rows), "matched", len(errs), "fov", fov, "image", next(iter(images.values())).shape)
if len(errs):
    print("max-axis error / fov: median %.3f p90 %.3f max %.3f" % (np.median(errs), np.percentile(errs, 90), errs.max()))
