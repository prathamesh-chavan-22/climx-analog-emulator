# Runs on the Colab VM: lite hold-out test of emulator variants. usage: python lite_job.py <holdout> <n_real> <modes...>
import os, subprocess, sys, time
T0 = time.time()
holdout, n_real, modes = sys.argv[1], sys.argv[2], sys.argv[3:]
os.chdir("/content/climx")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xclim==0.59.1", "netCDF4", "cftime", "bottleneck"], check=True)
os.makedirs("data/lite", exist_ok=True); os.makedirs("work/lite", exist_ok=True)
P = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
files = ["hist_train_1850_1931", "hist_train_1932_2014", "train_ssp126", "train_ssp370", "train_ssp585"]
for f in files:
    subprocess.run(["curl", "-sSL", "--retry", "10", "-o", f"data/lite/{P}{f}.nc",
                    f"https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/lite/{P}{f}.nc"], check=True)
env = dict(os.environ, PYTHONPATH="/content/climx", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
jobs = [subprocess.Popen([sys.executable, "-m", "climx.compute_indices", f"data/lite/{P}{f}.nc", f"data/lite/{P}hist_train_1932_2014.nc",
                          "work/lite/idx_" + f.replace("hist_train_", "hist_").replace("train_", "") + ".nc"], env=env) for f in files]
assert all(j.wait() == 0 for j in jobs)
print(f"index maps ready {(time.time() - T0) / 60:.1f} min, cpus {os.cpu_count()}", flush=True)
subprocess.run([sys.executable, "-m", os.environ.get("CLIMX_TEST", "climx.validate_aer"), holdout, n_real, str(os.cpu_count())] + modes, check=True, env=env)
print(f"ALL DONE {(time.time() - T0) / 60:.1f} min", flush=True)
