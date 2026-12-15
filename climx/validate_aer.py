"""Lite-grid hold-out test of analog emulator variants, including a local-aerosol term in the daily shift.

usage: python -m climx.validate_aer <holdout> <n_real> <procs> <mode> [<mode> ...]
modes: none | temp | aer_lin | aer_log
Realization r, target year y: daily fields of the r-th nearest pool year in forced GSAT (pool = the
other two SSP runs, as in the full-resolution pipeline), shifted per cell and calendar month by
  beta * dGSAT                      (temp)
  beta * dGSAT + gamma * dS         (aer_*; S = regionally smoothed SO2 emissions, linear or log)
with beta, gamma from a per-cell regression of pool monthly means. Temperatures only.
"""
import os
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
    ds = load_daily(path)
    out = {}
    for v in DAILY_VARS:
        a = ds[v].values
        pad = (-a.shape[0]) % 365
        if pad:
            a = np.concatenate([a, np.repeat(a[-1:], pad, 0)])
        out[v] = a.reshape(-1, 365, *a.shape[1:])
    return out


def so2_annual(path):
    """(86, lat, lon) annual-mean SO2 emissions, smoothed over the 3x3 neighbourhood (lon wraps)."""
    with xr.open_dataset(path, decode_times=False) as ds:
        s = ds["SO2"].isel(forcing_scenario=0).values.astype("float64")
    s = s.reshape(-1, 12, *s.shape[1:]).mean(1)
    p = np.pad(s, ((0, 0), (1, 1), (0, 0)), mode="edge")
    p = np.concatenate([p[:, :, -1:], p, p[:, :, :1]], 2)
    return sum(p[:, i:i + s.shape[1], j:j + s.shape[2]] for i in range(3) for j in range(3)) / 9.0


def month_means(x):
    return np.stack([x[:, MONTH == m].mean(1) for m in range(12)], 1)


def fit_shift(pool, pool_T, pool_S, mode):
    """Per cell and month: mm ~ a + beta*T (+ gamma*S). Returns {var: (beta, gamma)} with (12, lat, lon) each."""
    out = {}
    if mode == "none":
        return out
    x = (pool_T - pool_T.mean())[:, None, None]                      # (n,1,1)
    y = pool_S - pool_S.mean(0)                                      # (n,lat,lon)
    sxx, syy, sxy = (x * x).sum(0), (y * y).sum(0), (x * y).sum(0)
    for v in TEMP:
        mm = month_means(pool[v]); t = mm - mm.mean(0)               # (n,12,lat,lon)
        sxt = np.einsum("n,nmij->mij", x[:, 0, 0], t)
        if mode == "temp":
            out[v] = (sxt / sxx, np.zeros_like(sxt))
            continue
        syt = np.einsum("nij,nmij->mij", y, t)
        det = sxx * syy - sxy ** 2
        ok = (syy > 0) & (det > 1e-3 * sxx * syy)                    # S must not be collinear with GSAT
        det = np.where(ok, det, 1.0)
        beta = np.where(ok, (syy * sxt - sxy * syt) / det, sxt / sxx)
        gamma = np.where(ok, (sxx * syt - sxy * sxt) / det, 0.0)
        out[v] = (beta, gamma)
    return out


_G = {}


def _init(holdout):
    d, _ = load()
    train = [s for s in SCEN if s != holdout]
    coef = gsat.fit([d[s]["X"] for s in train], [d[s]["T"] for s in train])
    Tf = {s: (d[s]["X"] @ coef)[165:] for s in SCEN}
    srcs = [daily_years(P + f"train_{s}.nc") for s in train]
    pool = {v: np.concatenate([s[v] for s in srcs]) for v in DAILY_VARS}
    S = {s: so2_annual(P + f"train_{s}.nc") for s in SCEN}
    scale = np.concatenate([S[s] for s in train]).mean(0) + 1e-30
    _G.update(pool=pool, pool_T=np.concatenate([Tf[s] for s in train]), T_tgt=Tf[holdout],
              S_lin={"pool": np.concatenate([S[s] for s in train]) / scale, "tgt": S[holdout] / scale},
              tgt=load_daily(P + f"train_{holdout}.nc"), hist=load_daily(HIST[1]), fits={})
    _G["S_log"] = {k: np.log(v + 0.05) for k, v in _G["S_lin"].items()}
    _G["order"] = np.argsort(np.abs(_G["pool_T"][None, :] - _G["T_tgt"][:, None]), axis=1, kind="stable")


def realization(job):
    mode, r = job
    g = _G
    S = g["S_log"] if mode == "aer_log" else g["S_lin"]
    if mode not in g["fits"]:
        g["fits"][mode] = fit_shift(g["pool"], g["pool_T"], S["pool"], mode)
    fit = g["fits"][mode]
    a = g["order"][:, r]
    dT = (g["T_tgt"] - g["pool_T"][a])[:, None, None, None]
    dS = (S["tgt"] - S["pool"][a])[:, None]
    n = g["tgt"].sizes["time"]
    data = {}
    for v in DAILY_VARS:
        x = g["pool"][v][a]
        if v in fit:
            beta, gamma = fit[v]
            x = x + beta[MONTH][None] * dT + gamma[MONTH][None] * dS
        data[v] = g["tgt"][v].copy(data=x.reshape(-1, *x.shape[2:])[:n].astype("float32"))
    return compute_indices(xr.Dataset(data), g["hist"]).load()


if __name__ == "__main__":
    holdout, n_real, procs, modes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
    truth = xr.load_dataset(f"work/lite/idx_{holdout}.nc")
    names, lat = list(truth.data_vars), truth.lat.values
    with ProcessPoolExecutor(procs, initializer=_init, initargs=(holdout,)) as ex:
        for mode in modes:
            reals = list(ex.map(realization, [(mode, r) for r in range(n_real)]))
            print(f"=== hold out {holdout}, mode = {mode}")
            print("K     mean   " + " ".join(f"{n:>6s}" for n in names))
            for K in [k for k in (10, 20, 30, 50, 80, 120) if k <= n_real]:
                r = {v: nnse(truth[v].values, np.mean([x[v].values for x in reals[:K]], 0), lat) for v in names}
                print(f"{K:<4d} {np.mean(list(r.values())):6.3f}  " + " ".join(f"{r[n]:6.2f}" for n in names), flush=True)
