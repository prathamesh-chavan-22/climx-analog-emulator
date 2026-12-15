"""Forced global-mean temperature (GSAT) from the prescribed forcings.

A small energy-balance-style regression: GSAT = a + sum_tau b_tau * lowpass_tau(ERF_ghg) + c * lowpass(SO2).
It is fit on the training scenarios and applied to any scenario's forcings, which gives every
(scenario, year) a comparable "warming level" used to pick analog years.
"""
import numpy as np
import xarray as xr

TAUS = (4.0, 30.0, 300.0)
DROP = ["tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind", "BC_AX", "BC_N", "SO4_PR", "OM_NI"]
GHG = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]


def _annual_forcings(ds):
    """Dataset with GHG (time_year) and SO2 (time_month, lat, lon) -> dict of 1D annual arrays."""
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    out = {v: ds[v].values.astype("float64") for v in GHG}
    w = np.cos(np.deg2rad(ds.lat))
    so2 = ds["SO2"].weighted(w).mean(("lat", "lon")).values
    out["SO2"] = so2.reshape(-1, 12).mean(1)
    return out


def load_forcings(hist_path, scen_path=None, scenario=None):
    """Annual forcing series from 1850; historical only, or historical followed by one scenario."""
    h = _annual_forcings(xr.load_dataset(hist_path, decode_times=False, drop_variables=DROP))
    years = np.arange(1850, 1850 + len(h["SO2"]))
    if scen_path is None:
        return years, h
    ds = xr.load_dataset(scen_path, decode_times=False, drop_variables=DROP)
    if scenario is not None and "forcing_scenario" in ds.dims:
        ds = ds.sel(forcing_scenario=[scenario])
    s = _annual_forcings(ds)
    years = np.arange(1850, 1850 + len(h["SO2"]) + len(s["SO2"]))
    return years, {k: np.concatenate([h[k], s[k]]) for k in h}


def _lowpass(x, tau):
    y = np.empty_like(x)
    a = 1.0 / tau
    acc = 0.0
    for i, v in enumerate(x):
        acc += a * (v - acc)
        y[i] = acc
    return y


def features(f):
    """Design matrix (n_years, n_feat) from annual forcing series starting in 1850."""
    c, m, n = f["CO2_LBC"], f["CH4_LBC"], f["N2O_LBC"]
    erf = (5.35 * np.log(c / c[0])
           + 0.036 * (np.sqrt(m * 1e9) - np.sqrt(m[0] * 1e9))
           + 0.12 * (np.sqrt(n * 1e9) - np.sqrt(n[0] * 1e9))
           + 0.26 * (f["CFC11eq_LBC"] - f["CFC11eq_LBC"][0]) * 1e9
           + 0.32 * (f["CF2CL2_LBC"] - f["CF2CL2_LBC"][0]) * 1e9)
    so2 = f["SO2"] / f["SO2"][:10].mean() - 1.0
    cols = [np.ones_like(erf)] + [_lowpass(erf, t) for t in TAUS] + [_lowpass(so2, 4.0)]
    return np.stack(cols, 1)


def fit(Xs, ys):
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef
