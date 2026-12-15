# Runs on a Colab CPU VM: one shard of full-resolution SSP2-4.5 realizations.
# usage: python full_job.py <r0> <K> <mode> <blocks,comma>
import os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
T0 = time.time()
def log(*a): print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
r0, K, mode, blocks = sys.argv[1:5]
CODE = Path("/content/climx"); os.chdir(CODE); sys.path.insert(0, str(CODE))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xclim==0.59.1", "netCDF4", "cftime", "bottleneck"], check=True)
TMP = Path("/content/scratch"); CACHE = TMP / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
NCPU = os.cpu_count()
os.environ.update(CLIMX_CACHE=str(CACHE), CLIMX_LAND_CACHE="1", CLIMX_ANALOGS=str(CODE / "work/full/analogs_ssp245_all.npz"),
                  CLIMX_CHUNK="1200", CLIMX_LITE=str(CODE / "data/lite") + "/",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
from climx import cache as C
from climx.emulate_full import _land_mask
HF = "https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/"
P = "NorESM2-MM_r1i1p1f1_with_forcing_"
os.makedirs("data/lite", exist_ok=True)
for f in ["train_ssp126", "train_ssp370", "train_ssp585", "test_forcings_ssp245"]:
    subprocess.run(["curl", "-sSL", "--retry", "10", "-o", f"data/lite/{P}subsampled_16_{f}.nc", f"{HF}lite/{P}subsampled_16_{f}.nc"], check=True)
FILES = [("hist_base", "hist_train_1932_2014.nc", 31935295647, (1960, 1991)), ("ssp126", "train_ssp126.nc", 33149273169, ()),
         ("ssp370", "train_ssp370.nc", 33122625962, ()), ("ssp585", "train_ssp585.nc", 33108711240, ())]
def conv(a):
    nc, out, yrs, v = a
    C.convert(nc, out, *yrs, land=_land_mask(), only=v)
for name, fn, size, yrs in FILES:
    nc = TMP / fn
    for attempt in range(60):
        subprocess.run(["curl", "-sSL", "--retry", "10", "-C", "-", "-o", str(nc), HF + "full/" + P + fn])
        if nc.exists() and nc.stat().st_size == size:
            break
        time.sleep(5)
    assert nc.stat().st_size == size, fn
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(conv, [(str(nc), str(CACHE / name), yrs, v) for v in C.DAILY_VARS]))
    nc.unlink()
    log("cached", name, "free GB", round(shutil.disk_usage(TMP).free / 1e9, 1))
import numpy as np
env = dict(os.environ, PYTHONPATH=str(CODE))
subprocess.run([sys.executable, "-m", "climx.emulate_full", "ssp245", "1", "temp", str(TMP / "selftest"), "1", "4", "0"], check=True, env=env)
diff = np.abs(np.load(TMP / "selftest/block_04.npz")["K1"][:, :, _land_mask()[32:40]] - np.load(CODE / "work/tmp/ref_block04_K1_land.npy"))
log("self-check max abs diff", float(diff.max())); assert diff.max() < 1e-2
out = Path("/content/out") / f"blocks_{mode}_r{int(r0):03d}"
subprocess.run([sys.executable, "-m", "climx.emulate_full", "ssp245", K, mode, str(out), str(NCPU), blocks, r0], check=True, env=env)
shutil.make_archive(str(out), "zip", out)
log("ALL DONE", sorted(os.listdir(out)))
