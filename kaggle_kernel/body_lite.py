# ClimX lite-grid hold-out test of emulator variants (CPU kernel, internet on, competition data attached).
import base64, glob, io, os, subprocess, sys, tarfile, time
from pathlib import Path
T0 = time.time()
CODE = Path("/kaggle/code_climx")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode="r:gz").extractall(CODE)
os.chdir(CODE)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xclim==0.59.1", "netCDF4", "cftime", "bottleneck"], check=True)
hits = glob.glob("/kaggle/input/**/*subsampled_16_hist_train_1932_2014.nc", recursive=True)
print("lite files:", hits, flush=True)
env = dict(os.environ, CLIMX_LITE=os.path.dirname(hits[0]) + "/", PYTHONPATH=str(CODE),
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
# Index maps of every lite file with the official code (truth for the hold-out, inputs for the GSAT fit).
L = env["CLIMX_LITE"] + "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
os.makedirs("work/lite", exist_ok=True)
jobs = [subprocess.Popen([sys.executable, "-m", "climx.compute_indices", L + src + ".nc", L + "hist_train_1932_2014.nc",
                          f"work/lite/idx_{dst}.nc"], env=env)
        for src, dst in [("train_ssp126", "ssp126"), ("train_ssp370", "ssp370"), ("train_ssp585", "ssp585"),
                         ("hist_train_1850_1931", "hist_1850_1931"), ("hist_train_1932_2014", "hist_1932_2014")]]
assert all(j.wait() == 0 for j in jobs)
print(f"index maps ready {(time.time() - T0) / 60:.1f} min", flush=True)
subprocess.run([sys.executable, "-m", "climx.validate_aer", HOLDOUT, str(N_REAL), "4"] + MODES, check=True, env=env)
print(f"done in {(time.time() - T0) / 60:.1f} min", flush=True)
