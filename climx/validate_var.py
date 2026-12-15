"""Lite hold-out test of daily-temperature corrections on top of the analog emulator.

usage: python -m climx.validate_var <holdout> <n_real> <procs> <mode> [<mode> ...]
mode = '+'-joined tokens: temp (mean shift beta*dGSAT), var (scale within-month daily anomalies by
exp(s*dGSAT), s = per-cell/month slope of log within-month std on GSAT, clipped +-0.15),
cen (remove half of the template month's own anomaly from its fitted mean), s9 (beta*0.9).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr

from climx import gsat
from climx.compute_indices import load_daily, compute_indices, DAILY_VARS
from climx.validate_lite import P, SCEN, HIST, load, nnse
from climx.validate_aer import daily_years, month_means, MONTH, TEMP

_G = {}


def _init(holdout):
    d, _ = load()
    train = [s for s in SCEN if s != holdout]
    coef = gsat.fit([d[s]["X"] for s in train], [d[s]["T"] for s in train])
    Tf = {s: (d[s]["X"] @ coef)[165:] for s in SCEN}
    srcs = [daily_years(P + f"train_{s}.nc") for s in train]
    pool = {v: np.concatenate([s[v] for s in srcs]) for v in DAILY_VARS}
    pool_T = np.concatenate([Tf[s] for s in train])
    Tc = pool_T - pool_T.mean()
    fit = {}
    for v in TEMP:
        mm = month_means(pool[v])                                           # (n,12,lat,lon)
        beta = np.einsum("n,nmij->mij", Tc, mm - mm.mean(0)) / (Tc ** 2).sum()
        anom = mm - (mm.mean(0) + beta[None] * Tc[:, None, None, None])     # template month anomaly from fitted mean
        lsd = np.log(np.stack([pool[v][:, MONTH == m].std(1) for m in range(12)], 1) + 1e-6)
        s = np.clip(np.einsum("n,nmij->mij", Tc, lsd - lsd.mean(0)) / (Tc ** 2).sum(), -0.15, 0.15)
        fit[v] = dict(mm=mm, beta=beta, anom=anom, s=s)
    _G.update(pool=pool, pool_T=pool_T, T_tgt=Tf[holdout], fit=fit,
              tgt=load_daily(P + f"train_{holdout}.nc"), hist=load_daily(HIST[1]))
    _G["order"] = np.argsort(np.abs(pool_T[None, :] - Tf[holdout][:, None]), axis=1, kind="stable")


def realization(job):
    mode, r = job
    tok = mode.split("+")
    g = _G
    a = g["order"][:, r]
    dT = (g["T_tgt"] - g["pool_T"][a])[:, None, None, None]
    n = g["tgt"].sizes["time"]
    data = {}
    for v in DAILY_VARS:
        x = g["pool"][v][a]
        if v in TEMP and "temp" in tok:
            f = g["fit"][v]
            if "var" in tok:
                m0 = f["mm"][a][:, MONTH]
                x = m0 + (x - m0) * np.exp(f["s"][MONTH][None] * dT)
            if "cen" in tok:
                x = x - 0.5 * f["anom"][a][:, MONTH]
            x = x + (0.9 if "s9" in tok else 1.0) * f["beta"][MONTH][None] * dT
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
            for K in [k for k in (10, 30, 80, 120) if k <= n_real]:
                r = {v: nnse(truth[v].values, np.mean([x[v].values for x in reals[:K]], 0), lat) for v in names}
                print(f"{K:<4d} {np.mean(list(r.values())):6.3f}  " + " ".join(f"{r[n]:6.2f}" for n in names), flush=True)
