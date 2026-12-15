# ClimX analog emulator: one shard of realizations for SSP2-4.5 (CPU kernel, internet on).
# Header constants (R0, K, BUNDLE_B64) are prepended by kaggle_kernel/build.py.
import base64, io, json, os, shutil, subprocess, sys, tarfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

T0 = time.time()
def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)

WORK = Path("/kaggle/working")
CODE = Path("/kaggle/code_climx")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode="r:gz").extractall(CODE)
os.chdir(CODE)
sys.path.insert(0, str(CODE))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xclim==0.59.1", "netCDF4", "cftime", "bottleneck"], check=True)
import numpy as np, xarray, xclim
log("python", sys.version.split()[0], "numpy", np.__version__, "xarray", xarray.__version__, "xclim", xclim.__version__, "cpus", os.cpu_count())

cands = [p for p in ("/kaggle/tmp", "/tmp", "/kaggle/working") if os.path.isdir(p) or p == "/kaggle/tmp"]
for p in cands:
    os.makedirs(p, exist_ok=True)
    log("disk", p, {k: round(v / 1e9, 1) for k, v in shutil.disk_usage(p)._asdict().items()})
TMP = Path(max(cands[:2], key=lambda p: shutil.disk_usage(p).free)) / "climx"
CACHE = TMP / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.update(CLIMX_CACHE=str(CACHE), CLIMX_LAND_CACHE="1", CLIMX_ANALOGS=str(CODE / "analogs.npz"), CLIMX_CHUNK="1200",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")

from climx import cache as C
from climx.emulate_full import _land_mask

HF = "https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_"
FILES = [("hist_base", "hist_train_1932_2014.nc", 31935295647, (1960, 1991)),
         ("ssp126", "train_ssp126.nc", 33149273169, ()),
         ("ssp370", "train_ssp370.nc", 33122625962, ()),
         ("ssp585", "train_ssp585.nc", 33108711240, ())]

def conv(args):
    nc, out, yrs, v = args
    C.convert(nc, out, *yrs, land=_land_mask(), only=v)
    return v

for name, fn, size, yrs in FILES:
    nc = TMP / fn
    for attempt in range(60):
        subprocess.run(["curl", "-sSL", "--retry", "10", "-C", "-", "-o", str(nc), HF + fn])
        if nc.exists() and nc.stat().st_size == size:
            break
        time.sleep(5)
    assert nc.stat().st_size == size, (fn, nc.stat().st_size)
    log("downloaded", fn, "free GB", round(shutil.disk_usage(TMP).free / 1e9, 1))
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(conv, [(str(nc), str(CACHE / name), yrs, v) for v in C.DAILY_VARS]))
    nc.unlink()
    log("cached", name, "free GB", round(shutil.disk_usage(TMP).free / 1e9, 1))

# Self-check: realization 0 on block 4 must reproduce the values computed on the local machine.
env = dict(os.environ)
subprocess.run([sys.executable, "-m", "climx.emulate_full", "ssp245", "1", "temp", str(TMP / "selftest"), "1", "4", "0"], check=True, env=env)
got = np.load(TMP / "selftest" / "block_04.npz")["K1"]
land4 = _land_mask()[32:40]
ref = np.load(CODE / "ref_block04_K1_land.npy")
diff = np.abs(got[:, :, land4] - ref)
log("self-check max abs diff per index:", np.round(diff.max((1, 2)), 4).tolist())
assert diff.max() < 1e-2, "kernel results differ from the local reference"

out = WORK / f"blocks_r{R0:03d}_k{K:03d}"
order = BLOCKS
subprocess.run([sys.executable, "-m", "climx.emulate_full", "ssp245", str(K), "temp", str(out), "4", order, str(R0)], check=True, env=env)
log("done", sorted(os.listdir(out)))
