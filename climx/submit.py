"""Merge emulator blocks into a submission parquet, and/or score against truth with the official metric.

usage: python -m climx.submit <blocks_dir | dir:Kn,dir:Km> <Kkey e.g. K30> <out.parquet | -> [truth_blocks_dir]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from climx.compute_indices import ORDER, REPO

sys.path.insert(0, str(REPO))


def merge(d, key):
    """-> (15, 86, 192, 288)"""
    return np.concatenate([np.load(Path(d) / f"block_{b:02d}.npz")[key] for b in range(int(os.environ.get("CLIMX_NBLOCKS", 24)))], axis=2)


def combine(parts):
    """Unweighted mean over all realizations of several runs: parts = "dir:Kn,dir:Km,...".

    The first run holds the single ocean realization; later runs contribute land cells only.
    """
    from climx.emulate_full import _land_mask
    land = _land_mask()
    tot, n = 0.0, 0
    first = None
    for part in parts.split(","):
        d, key = part.split(":")
        m = merge(d, key).astype(np.float64)
        first = m if first is None else first
        tot, n = tot + m * int(key[1:]), n + int(key[1:])
    out = tot / n
    out[:, :, ~land] = first[:, :, ~land]
    return out


def frame(a):
    df = pd.DataFrame({n: a[i].reshape(-1).astype(np.float64) for i, n in enumerate(ORDER)})
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


if __name__ == "__main__":
    d, key, out = sys.argv[1:4]
    pred = combine(d) if ":" in d else merge(d, key)
    assert np.isfinite(pred).all() and pred.shape[:2] == (15, 86), pred.shape
    df = frame(pred)
    if out != "-":
        df.to_parquet(out, index=False, engine="pyarrow")
        print("wrote", out, df.shape)
    if len(sys.argv) > 4:
        import rnNSE
        sol = frame(merge(sys.argv[4], "K0"))
        print(f"{key} official nNSE = {rnNSE.score(sol.copy(), df.copy(), 'row_id'):.5f}")
        for n in ORDER:
            print(f"  {n:7s} {rnNSE.score(sol[['row_id', n]].copy(), df[['row_id', n]].copy(), 'row_id'):7.4f}")
