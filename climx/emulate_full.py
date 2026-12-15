"""Full-resolution analog emulator: daily fields -> official indices -> mean over realizations.

usage: python -m climx.emulate_full <target> <K> <mode: none|temp|aer_lin|aer_log> <out_dir> [procs] [blocks] [first_realization]
  target = ssp245 (test) or a training scenario (held out of the analog pool for validation).
  K = 0 computes the target scenario's own ("truth") indices from its cache instead.

Realization r, target year y: the daily fields of the r-th nearest pool year in forced GSAT
(optionally shifted per cell and calendar month by beta * dGSAT), laid on the target's exact time
axis. Indices are computed by the official code on each assembled daily series; the result is the
unweighted mean over realizations.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from climx import gsat
from climx.compute_indices import compute_indices, DAILY_VARS, ORDER, REPO

LITE = os.environ.get("CLIMX_LITE", "data/lite/") + "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
CACHE = Path(os.environ.get("CLIMX_CACHE", "work/cache"))
SCEN = ["ssp126", "ssp370", "ssp585"]
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
TEMP = ["tas", "tasmax", "tasmin"]
CHUNK = int(os.environ.get("CLIMX_CHUNK", 600))
LAND_CACHE = bool(int(os.environ.get("CLIMX_LAND_CACHE", "0")))


def lite_annual_gsat(path):
    with xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as ds:
        t = ds["tas"].isel(forcing_scenario=0).weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon"))
        return t.groupby("time.year").mean().values


def forced_gsat(target):
    """Forced GSAT 2015-2100 for the pool scenarios and the target; fit excludes the target."""
    hist = [LITE + "hist_train_1850_1931.nc", LITE + "hist_train_1932_2014.nc"]
    hist_T = np.concatenate([lite_annual_gsat(p) for p in hist])
    pool = [s for s in SCEN if s != target]
    X = {s: gsat.features(gsat.load_forcings(hist[1], LITE + f"train_{s}.nc")[1]) for s in pool}
    T = {s: np.concatenate([hist_T, lite_annual_gsat(LITE + f"train_{s}.nc")]) for s in pool}
    coef = gsat.fit([X[s] for s in pool], [T[s] for s in pool])
    tpath = LITE + ("test_forcings_ssp245.nc" if target == "ssp245" else f"train_{target}.nc")
    Xt = gsat.features(gsat.load_forcings(hist[1], tpath)[1])
    return pool, np.concatenate([(X[s] @ coef)[165:] for s in pool]), (Xt @ coef)[165:]


def _coords(meta):
    t = netCDF4.num2date(np.array(meta["time"]), meta["time_units"], meta["calendar"])
    return t


def _years(a):
    a = np.asarray(a)
    pad = (-a.shape[0]) % 365
    if pad:
        a = np.concatenate([a, np.repeat(a[-1:], pad, 0)])
    return a.reshape(-1, 365, *a.shape[1:])


def so2_fields(target, pool_scen, kind):
    """Regional SO2 predictor on the lite 12x18 grid: (pool years, 12, 18) and (86, 12, 18).

    Same definition as the lite hold-out tests (climx.validate_aer): annual-mean emissions, 3x3
    smoothed, divided by the pool mean per cell; kind 'aer_log' takes log(S + 0.05).
    """
    from climx.validate_aer import so2_annual
    tpath = LITE + ("test_forcings_ssp245.nc" if target == "ssp245" else f"train_{target}.nc")
    pool = np.concatenate([so2_annual(LITE + f"train_{s}.nc") for s in pool_scen])
    tgt = so2_annual(tpath)
    scale = pool.mean(0) + 1e-30
    pool, tgt = pool / scale, tgt / scale
    if kind == "aer_log":
        pool, tgt = np.log(pool + 0.05), np.log(tgt + 0.05)
    return pool, tgt


def _land_mask():
    """(192, 288) bool: cells inside an AR6 land region, i.e. the only cells the metric scores."""
    sys.path.insert(0, str(REPO))
    import rnNSE
    return rnNSE._decode_mask()[0] >= 0


def _dataset(data, times, units):
    """Cells are independent for every index, so they are passed as a (time, cell, 1) pseudo-grid."""
    n = next(iter(data.values())).shape[1]
    return xr.Dataset({v: xr.DataArray(x[:, :, None], dims=("time", "lat", "lon"),
                                       coords=dict(time=times, lat=np.arange(n, dtype=float), lon=[0.0]),
                                       attrs=dict(units=units[v]))
                       for v, x in data.items()})


def _cells(scen, v, b, sel):
    """(time, n_sel) daily series of the selected cells of one latitude block."""
    a = np.load(CACHE / scen / f"{v}_b{b:02d}.npy")     # read whole; fancy-indexing a memmap is very slow
    if LAND_CACHE:                                      # file holds only the block's land cells, in order
        B = 8                                           # latitude rows per block (cache.BLOCK)
        land = np.flatnonzero(_land_mask()[b * B:(b + 1) * B].reshape(-1))
        pos = np.searchsorted(land, sel)
        assert np.array_equal(land[pos], sel)
        return np.ascontiguousarray(a[:, pos])
    return np.ascontiguousarray(a.reshape(a.shape[0], -1)[:, sel])


def _indices(data, times, units, hist):
    res = compute_indices(_dataset(data, times, units), hist)
    return np.stack([res[v].values[:, :, 0] for v in ORDER]).astype(np.float64)     # (15, 86, n_sel)


def work(args):
    b, target, K_list, mode, order, pool_scen, pool_T, T_tgt, out_dir, r0, S = args
    out = Path(out_dir) / f"block_{b:02d}.npz"
    if out.exists():
        return b, 0.0
    t0 = time.time()
    hm = json.loads((CACHE / "hist_base" / "meta.json").read_text())
    tsrc = next(s for s in [target] + list(pool_scen) if (CACHE / s / "meta.json").exists())
    tm = json.loads((CACHE / tsrc / "meta.json").read_text())           # all SSP runs share one time axis
    B, units, nlon = hm["block"], hm["units"], len(hm["lon"])
    times, htimes = _coords(tm), _coords(hm)
    n = len(times)
    land = _land_mask()[b * B:(b + 1) * B].reshape(-1)
    # Scored (land) cells get every realization; unscored ocean cells get a single one.
    # A continuation run (r0 > 0) adds land realizations only; its ocean cells stay 0 and are ignored.
    groups = [(np.flatnonzero(land), max(K_list) if K_list else 1), (np.flatnonzero(~land), 0 if (r0 or LAND_CACHE) else 1)]
    # Split into chunks of cells to bound memory (the pool array scales with the number of cells).
    groups = [(c, k) for sel, k in groups if len(sel) and (k or not K_list)
              for c in np.array_split(sel, -(-len(sel) // CHUNK))]
    full = {k: np.zeros((len(ORDER), 86, B * nlon), np.float32) for k in ([f"K{k}" for k in K_list] or ["K0"])}
    for sel, n_real in groups:
        if not len(sel) or (K_list and not n_real):
            continue
        hist = _dataset({v: _cells("hist_base", v, b, sel) for v in DAILY_VARS}, htimes, units)
        if not K_list:                                       # truth indices of the target itself
            full["K0"][:, :, sel] = _indices({v: _cells(target, v, b, sel) for v in DAILY_VARS}, times, units, hist)
            continue
        pool = {v: np.concatenate([_years(_cells(s, v, b, sel)) for s in pool_scen]) for v in DAILY_VARS}
        beta, gamma, dS = {}, {}, None
        if mode != "none":
            Tc = pool_T - pool_T.mean()
            sxx = (Tc ** 2).sum()
            if S is not None:                                # regional SO2 predictor of each cell (lite cell containing it)
                li, lj = (b * B + sel // nlon) // 16, (sel % nlon) // 16
                Sp, St = S[0][:, li, lj], S[1][:, li, lj]    # (pool years, n_sel), (86, n_sel)
                y = Sp - Sp.mean(0)
                syy, sxy = (y * y).sum(0), (Tc[:, None] * y).sum(0)
                det = sxx * syy - sxy ** 2
                ok = (syy > 0) & (det > 1e-3 * sxx * syy)    # S must not be collinear with GSAT
                det = np.where(ok, det, 1.0)
            for v in TEMP:
                mm = np.stack([pool[v][:, MONTH == m].mean(1) for m in range(12)], 1)
                t = mm - mm.mean(0)
                sxt = np.einsum("n,nmc->mc", Tc, t)
                if S is None:
                    beta[v] = (sxt / sxx).astype(np.float32)
                else:
                    syt = np.einsum("nc,nmc->mc", y, t)
                    beta[v] = np.where(ok, (syy * sxt - sxy * syt) / det, sxt / sxx).astype(np.float32)
                    gamma[v] = np.where(ok, (sxx * syt - sxy * sxt) / det, 0.0).astype(np.float32)
        acc = 0.0
        for r in range(n_real):
            a = order[:, r0 + r]
            dT = (T_tgt - pool_T[a]).astype(np.float32)[:, None, None]
            data = {}
            for v in DAILY_VARS:
                x = pool[v][a]
                if v in beta:
                    x = x + beta[v][MONTH][None] * dT
                if v in gamma:
                    x = x + gamma[v][MONTH][None] * (St - Sp[a]).astype(np.float32)[:, None, :]
                data[v] = x.reshape(-1, x.shape[2])[:n]
            acc = acc + _indices(data, times, units, hist)
            for k in K_list:
                if r + 1 == min(k, n_real):
                    full[f"K{k}"][:, :, sel] = acc / (r + 1)
        del pool
    np.savez(out, **{k: x.reshape(len(ORDER), 86, B, nlon) for k, x in full.items()})
    return b, time.time() - t0


if __name__ == "__main__":
    target, K, mode, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    blocks = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else list(range(int(os.environ.get("CLIMX_NBLOCKS", 24))))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    K_list = [k for k in (1, 10, 20, 30, 40, 60, 80) if k < K] + [K] if K else []
    r0 = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    if os.environ.get("CLIMX_ANALOGS"):                     # precomputed table (no lite files needed)
        z = np.load(os.environ["CLIMX_ANALOGS"])
        pool_scen, pool_T, T_tgt, order = [str(x) for x in z["pool"]], z["pool_T"], z["T_tgt"], z["order"]
        assert order.shape[1] >= r0 + K
    else:
        pool_scen, pool_T, T_tgt = forced_gsat(target)
        order = np.argsort(np.abs(pool_T[None, :] - T_tgt[:, None]), axis=1, kind="stable")[:, :r0 + max(K, 1)]
    np.savez(Path(out_dir) / "analogs.npz", order=order, pool_T=pool_T, T_tgt=T_tgt, pool=pool_scen, r0=r0)
    S = so2_fields(target, pool_scen, mode) if mode.startswith("aer") else None
    jobs = [(b, target, K_list, mode, order, pool_scen, pool_T, T_tgt, out_dir, r0, S) for b in blocks]
    with ProcessPoolExecutor(procs) as ex:
        for b, dt in ex.map(work, jobs):
            print(f"block {b} {dt:.0f}s", flush=True)
