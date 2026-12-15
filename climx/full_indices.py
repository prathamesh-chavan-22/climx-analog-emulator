"""Official-code indices for a large daily file, processed in latitude blocks to bound memory.

usage: python -m climx.full_indices <daily.nc> <hist_1932_2014.nc> <out.nc> [lat_block=16]
"""
import sys
import time
from pathlib import Path

import xarray as xr

from climx.compute_indices import open_daily, compute_indices

if __name__ == "__main__":
    daily, hist_path, out_path = sys.argv[1:4]
    block = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    same = Path(daily).resolve() == Path(hist_path).resolve()
    ds = open_daily(daily)
    hist = open_daily(hist_path)
    if not same:  # only the 1961-1990 base period is needed for the percentile thresholds
        hist = hist.sel(time=slice("1960-01-01", "1991-12-31"))
    parts = []
    t0 = time.time()
    for i in range(0, ds.sizes["lat"], block):
        sl = dict(lat=slice(i, i + block))
        h = hist.isel(sl).load()
        d = h if same else ds.isel(sl).load()
        parts.append(compute_indices(d, h).load())
        print(f"lat {i}..{i + block - 1} done, {time.time() - t0:.0f}s", flush=True)
    xr.concat(parts, "lat").to_netcdf(out_path)
    print("wrote", out_path)
