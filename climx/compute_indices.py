"""Compute the 15 scored annual indices from a daily-field file with the official ClimX index code.

usage: python -m climx.compute_indices <daily.nc> <hist_1932_2014.nc> <out.nc>
"""
import sys
import inspect
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[1] / "external" / "ClimX"
sys.path.insert(0, str(REPO))
from src import indices_xclim as I  # noqa: E402

DAILY_VARS = ["tas", "tasmax", "tasmin", "pr"]
ANNUALIZE = {"TXx": "max", "TNn": "min", "Rx5day": "max"}
ORDER = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
         "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]


def open_daily(path, chunks=None):
    ds = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True), chunks=chunks)
    ds = ds[DAILY_VARS]
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds


def load_daily(path):
    """Read the daily variables fully into memory and close the file."""
    ds = open_daily(path)
    try:
        return ds.load()
    finally:
        ds.close()


def compute_indices(ds, hist):
    """ds, hist: daily datasets (time, lat, lon). Returns Dataset of 15 annual index maps (year, lat, lon)."""
    out = {}
    for name in ORDER:
        func = I.SELECTED_INDICES[name]
        kw = {}
        if "historical_data_path" in inspect.signature(func).parameters:
            kw["historical_data_path"] = hist
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            da = func(ds, **kw)
        g = da.groupby("time.year")
        da = getattr(g, ANNUALIZE[name])("time") if name in ANNUALIZE else g.first()
        da = da.transpose("year", "lat", "lon").astype("float32")
        da.attrs = {}
        out[name] = da.drop_vars([c for c in da.coords if c not in ("year", "lat", "lon")])
    return xr.Dataset(out)


if __name__ == "__main__":
    daily, hist_path, out_path = sys.argv[1:4]
    hist = load_daily(hist_path)
    ds = hist if Path(daily).resolve() == Path(hist_path).resolve() else load_daily(daily)
    res = compute_indices(ds, hist).load()
    res.to_netcdf(out_path)
    print(out_path, dict(res.sizes))
    for v in res:
        print(f"  {v:7s} mean={float(res[v].mean()):10.3f} nan={int(np.isnan(res[v]).sum())}")
