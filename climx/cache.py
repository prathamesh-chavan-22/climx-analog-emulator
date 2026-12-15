"""Convert a full-resolution daily NetCDF file into per-latitude-block float32 .npy files.

usage: python -m climx.cache <daily.nc> <out_dir> [start_year end_year]
Layout: <out_dir>/<var>_b<block>.npy with shape (time, BLOCK, lon), plus meta.json.
The index code needs whole time series per cell, so blocks are processed independently later.
"""
import json
import os
import sys
import time
from pathlib import Path

import netCDF4
import numpy as np

DAILY_VARS = ["tas", "tasmax", "tasmin", "pr"]
BLOCK = int(os.environ.get("CLIMX_BLOCK", 8))
STEP = 365


def convert(nc_path, out_dir, y0=None, y1=None, land=None, only=None):
    """land: optional (nlat, nlon) bool mask; if given, each block file keeps only its land cells,
    shape (time, n_land_in_block). only: convert just this variable (lets variables run in parallel)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(nc_path) as nc:
        tv = nc["time"]
        dates = netCDF4.num2date(tv[:], tv.units, tv.calendar)
        years = np.array([d.year for d in dates])
        sel = np.ones(len(years), bool) if y0 is None else (years >= y0) & (years <= y1)
        i0, n = int(np.argmax(sel)), int(sel.sum())
        nlat, nlon = len(nc["lat"]), len(nc["lon"])
        meta = dict(time_units=tv.units, calendar=tv.calendar, time=[float(x) for x in tv[i0:i0 + n]],
                    lat=[float(x) for x in nc["lat"][:]], lon=[float(x) for x in nc["lon"][:]],
                    units={v: nc[v].units for v in DAILY_VARS}, block=BLOCK, source=str(nc_path),
                    land_only=land is not None)
        t0 = time.time()
        sels = None if land is None else [np.flatnonzero(land[b * BLOCK:(b + 1) * BLOCK].reshape(-1))
                                          for b in range(nlat // BLOCK)]
        for v in ([only] if only else DAILY_VARS):
            var = nc[v]
            assert var.dimensions[-3:] == ("time", "lat", "lon"), var.dimensions
            mm = [np.lib.format.open_memmap(out / f"{v}_b{b:02d}.npy", "w+", np.float32,
                                            (n, BLOCK, nlon) if sels is None else (n, len(sels[b])))
                  for b in range(nlat // BLOCK)]
            for s in range(0, n, STEP):
                e = min(s + STEP, n)
                a = np.asarray(var[..., i0 + s:i0 + e, :, :], dtype=np.float32).reshape(e - s, nlat, nlon)
                assert np.isfinite(a).all(), (v, s)
                for b, m in enumerate(mm):
                    blk = a[:, b * BLOCK:(b + 1) * BLOCK]
                    m[s:e] = blk if sels is None else blk.reshape(e - s, -1)[:, sels[b]]
            for m in mm:
                m.flush()
            del mm
            print(f"{v} done {time.time() - t0:.0f}s", flush=True)
    (out / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    a = sys.argv[1:]
    convert(a[0], a[1], *(int(x) for x in a[2:4]))
