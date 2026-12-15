"""Leave-one-scenario-out validation of the analog emulator on the lite grid.

Each emulator realization for target year y is the daily field of one training year whose forced
GSAT is closest to the target's; the prediction is the unweighted mean of the indices over K
realizations. Indices are annual, so they are read from per-year index maps precomputed with the
official code (work/lite/idx_*.nc).
"""
import sys
import numpy as np
import xarray as xr
from climx import gsat

import os
P = os.environ.get("CLIMX_LITE", "data/lite/") + "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
SCEN = ["ssp126", "ssp370", "ssp585"]
HIST = [P + "hist_train_1850_1931.nc", P + "hist_train_1932_2014.nc"]


def annual_gsat(path):
    with xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as ds:
        t = ds["tas"].isel(forcing_scenario=0).weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon"))
        return t.groupby("time.year").mean().values


def load():
    d = {}
    hist_idx = xr.concat([xr.load_dataset("work/lite/idx_hist_1850_1931.nc"),
                          xr.load_dataset("work/lite/idx_hist_1932_2014.nc")], "year")
    hist_T = np.concatenate([annual_gsat(p) for p in HIST])
    for s in SCEN:
        years, f = gsat.load_forcings(HIST[1], P + f"train_{s}.nc")
        d[s] = dict(X=gsat.features(f), T=np.concatenate([hist_T, annual_gsat(P + f"train_{s}.nc")]),
                    idx=xr.load_dataset(f"work/lite/idx_{s}.nc"))
    return d, hist_idx


def nnse(gt, pred, lat):
    var = gt.var(0)
    mse = ((gt - pred) ** 2).mean(0)
    ok = var > 1e-6
    r2 = np.where(ok, 1 - mse / np.maximum(var, 1e-6), np.nan)
    n = r2 / (2 - r2)
    w = np.cos(np.deg2rad(lat))[:, None] * ok
    return float(np.nansum(n * w) / w.sum())


def run(holdout, K_list, d, hist_idx, use_hist=True):
    train = [s for s in SCEN if s != holdout]
    coef = gsat.fit([d[s]["X"] for s in train], [d[s]["T"] for s in train])
    Tf = {s: d[s]["X"] @ coef for s in SCEN}                 # forced GSAT, 1850..2100
    rmse = np.sqrt(np.mean((Tf[holdout][165:] - d[holdout]["T"][165:]) ** 2))
    # analog pool: (forced GSAT, index maps) for every training year
    pool_T = np.concatenate([Tf[s][165:] for s in train] + ([Tf[train[0]][:165]] if use_hist else []))
    names = list(hist_idx.data_vars)
    pool = {v: np.concatenate([d[s]["idx"][v].values for s in train]
                              + ([hist_idx[v].values] if use_hist else [])) for v in names}
    lat = hist_idx.lat.values
    res = {}
    for K in K_list:
        order = np.argsort(np.abs(pool_T[None, :] - Tf[holdout][165:, None]), axis=1)[:, :K]
        res[K] = {v: nnse(d[holdout]["idx"][v].values, pool[v][order].mean(1), lat) for v in names}
    return rmse, res


if __name__ == "__main__":
    d, hist_idx = load()
    K_list = [1, 5, 10, 20, 30, 50]
    for holdout in SCEN:
        rmse, res = run(holdout, K_list, d, hist_idx)
        names = list(res[K_list[0]])
        print(f"\n=== hold out {holdout}: forced-GSAT rmse vs annual GSAT = {rmse:.3f} K")
        print("K     mean   " + " ".join(f"{n:>6s}" for n in names))
        for K in K_list:
            r = res[K]
            print(f"{K:<4d} {np.mean(list(r.values())):6.3f}  " + " ".join(f"{r[n]:6.2f}" for n in names))
