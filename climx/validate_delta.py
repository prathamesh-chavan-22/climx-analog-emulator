"""Lite-grid validation of the assembled-daily-field emulator (analog years + pattern-scaling delta).

usage: python -m climx.validate_delta <holdout> <n_real> <mode: none|temp|temp+pr> [procs]
Realization r for target year y = daily fields of the r-th nearest training year in forced GSAT,
shifted per cell and calendar month by beta * (Tf_target - Tf_analog). Indices come from the
official code run on the assembled 2015-2100 daily series.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr

from climx import gsat
from climx.compute_indices import load_daily, compute_indices, DAILY_VARS
from climx.validate_lite import P, SCEN, HIST, load, nnse

MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
TEMP = ["tas", "tasmax", "tasmin"]


def daily_years(path):
    """dict var -> (n_years, 365, lat, lon); a short final year is padded with its last day."""
    ds = load_daily(path)
    out = {}
    for v in DAILY_VARS:
        a = ds[v].values
        pad = (-a.shape[0]) % 365
        if pad:
            a = np.concatenate([a, np.repeat(a[-1:], pad, 0)])
        out[v] = a.reshape(-1, 365, *a.shape[1:])
    return out


def month_means(x):  # (n, 365, lat, lon) -> (n, 12, lat, lon)
    return np.stack([x[:, MONTH == m].mean(1) for m in range(12)], 1)


def fit_beta(pool, pool_T, mode):
    """Per cell, month: slope of monthly mean vs forced GSAT (temps), and of log monthly pr."""
    Tc = pool_T - pool_T.mean()
    beta = {}
    for v in DAILY_VARS:
        if v in TEMP and mode != "none":
            mm = month_means(pool[v])
        elif v == "pr" and mode == "temp+pr":
            mm = np.log(np.maximum(month_means(pool[v]), 1e-9))
        else:
            continue
        beta[v] = np.einsum("n,nmij->mij", Tc, mm - mm.mean(0)) / (Tc ** 2).sum()
    return beta


_G = {}


def _init(holdout, mode):
    d, _ = load()
    train = [s for s in SCEN if s != holdout]
    coef = gsat.fit([d[s]["X"] for s in train], [d[s]["T"] for s in train])
    Tf = {s: d[s]["X"] @ coef for s in SCEN}
    srcs = [daily_years(P + f"train_{s}.nc") for s in train] + [daily_years(p) for p in HIST]
    pool = {v: np.concatenate([s[v] for s in srcs]) for v in DAILY_VARS}
    pool_T = np.concatenate([Tf[s][165:] for s in train] + [Tf[train[0]][:165]])
    tgt = load_daily(P + f"train_{holdout}.nc")
    _G.update(pool=pool, pool_T=pool_T, T_tgt=Tf[holdout][165:], beta=fit_beta(pool, pool_T, mode),
              tgt=tgt, hist=load_daily(HIST[1]),
              order=np.argsort(np.abs(pool_T[None, :] - Tf[holdout][165:, None]), axis=1))


def realization(r):
    g = _G
    a = g["order"][:, r]                                   # analog pool index per target year
    dT = (g["T_tgt"] - g["pool_T"][a])[:, None, None, None]
    n = g["tgt"].sizes["time"]
    data = {}
    for v in DAILY_VARS:
        x = g["pool"][v][a]
        if v in g["beta"]:
            b = g["beta"][v][MONTH][None]                  # (1, 365, lat, lon)
            x = x * np.exp(np.clip(b * dT, -0.5, 0.5)) if v == "pr" else x + b * dT
        da = g["tgt"][v].copy(data=x.reshape(-1, *x.shape[2:])[:n].astype("float32"))
        data[v] = da
    return compute_indices(xr.Dataset(data), g["hist"]).load()


if __name__ == "__main__":
    holdout, n_real, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    with ProcessPoolExecutor(procs, initializer=_init, initargs=(holdout, mode)) as ex:
        reals = list(ex.map(realization, range(n_real)))
    truth = xr.load_dataset(f"work/lite/idx_{holdout}.nc")
    names = list(truth.data_vars)
    lat = truth.lat.values
    print(f"=== hold out {holdout}, delta mode = {mode}")
    print("K     mean   " + " ".join(f"{n:>6s}" for n in names))
    for K in [k for k in (1, 10, 20, 30, 50, 80, 120, 160, 200, 250) if k <= n_real]:
        r = {v: nnse(truth[v].values, np.mean([x[v].values for x in reals[:K]], 0), lat) for v in names}
        print(f"{K:<4d} {np.mean(list(r.values())):6.3f}  " + " ".join(f"{r[n]:6.2f}" for n in names), flush=True)
