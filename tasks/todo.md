# ClimX main track — plan

Deadline: **2026-12-15** (submissions close, leaderboard freezes). Written 2026-12-13.

## Facts that shape the plan
- Task: emulate NorESM2-MM daily fields (7 vars, 192x288) for SSP2-4.5 2015–2100 from forcings.
- Score: region-wise normalized NSE over 15 annual extreme indices, land AR6 regions only.
  0 = per-cell temporal mean of truth; all 4 official baselines are negative (-0.45 to -0.57).
- Submission: parquet, `row_id` + 15 index columns, full grid only (lite 12x18 is not submittable).
- Rules: indices must be computed from model daily fields with the official code; no direct index
  prediction or index post-processing. Unweighted mean of indices over realizations of the same
  emulator is allowed. No external climate data / pretrained climate models.
- Local machine: 4 GB GPU, 32 GB RAM, F: 183 GB free. Full training data is 171 GB.
- Unverified (need Kaggle login): sample submission schema, daily submission limit, Kaggle rules tab.

## Approach (fits two days and this hardware)
Stochastic analog emulator, no deep learning:
1. Forced response: per cell and day-of-year, regress each variable on a global warming proxy
   derived from the forcings (fit on hist + SSP1-2.6/3-7.0/5-8.5).
2. Weather: for each SSP2-4.5 year, resample whole-year daily anomaly fields from training years at
   the nearest warming level, add to the forced response -> physically consistent daily fields.
3. Run K realizations, compute the 15 indices with `src/indices_xclim.py`, take the unweighted mean.
Why: the score rewards the forced trend of each index with realistic daily variability; the
baselines fail because smooth mean fields destroy precipitation/spell statistics.

## Steps
- [x] Research competition, clone starter repo (`external/ClimX`)
- [x] Kaggle login refreshed (see memory note), sample submission fetched: 4,755,456 rows, row_id + 15 columns
- [x] Python 3.11 env (uv) with xarray/xclim/netcdf4/pyarrow
- [x] Lite validation, leave-one-scenario-out (`climx/validate_lite.py`, `climx/validate_delta.py`)
- [x] Download full SSP files + hist 1932-2014 + test forcings (~125 GB; originals deleted after the competition)
- [x] Cache daily tas/tasmax/tasmin/pr as per-latitude-block .npy (`climx/cache.py`)
- [x] Full-res hold-out (SSP3-7.0) with official `rnNSE.py` (`climx/emulate_full.py`, `climx/submit.py`)
- [x] SSP2-4.5 submissions: K=20 -> 0.0816 (13 Dec UTC), K=120 -> 0.0940 (14 Dec UTC)
- [x] Regional-aerosol shift variant tested on lite hold-outs (`climx/validate_aer.py`): rejected
- [x] Variance scaling / half-centering / 0.9 shrink tested on lite hold-out (`climx/validate_var.py`): no gain
- [x] Final slot (15 Dec UTC): nothing validated beats K=120, so `analog_temp_K120.parquet` (0.0940) is the final entry

## Findings so far (lite grid, own all-cell nNSE; not the official land-region score)
- Analog emulator, 20-30 realizations: +0.23 hold-out SSP3-7.0 (assembled daily fields on the exact
  time axis). Leaderboard top on 2026-12-13: 0.125; official baselines -0.45..-0.57.
- Year 2100 has 364 days in the data (ends Dec 30). Cells with saturated day counts score 1 instead
  of 0 when that short year is reproduced, so the emulator must run on the exact test time axis.
- Precipitation indices are ~0 at best (interannual noise); gains come from temperature indices.
- Pattern-scaling shift of daily temperatures: negligible at K<=30 (+0.004), meant for larger K.
- Historical years in the analog pool: no benefit; pool = the three SSP runs.
- Hold-out SSP1-2.6 scores ~-0.06: weak trend, forced-GSAT extrapolation error 0.4 K.

## Full-resolution results (official rnNSE.py, land AR6 regions)
- Hold-out SSP3-7.0 from SSP1-2.6 + SSP5-8.5, temperature delta: K=1 -0.120, K=10 0.138, K=20 0.158,
  K=30 0.166 (still rising). Temperature indices 0.15-0.59, precipitation indices and CSDI ~ -0.01..-0.03.
- Cost: ~20 CPU-min per realization (land cells only; ocean gets one realization, it is not scored).
- SSP2-4.5 runs: `work/full/t245_a` (realizations 1-20), `work/full/t245_b` (21-60), combined unweighted.

## Leaderboard and compute (14 Dec)
- K=20: 0.0816. K=120: 0.0940 (`submissions/analog_temp_K120.parquet`). Extrapolating 1/K noise gives a
  ceiling near 0.097 for this estimator; most teams sit at 0.105-0.108, top 0.125.
- Realizations 61-120 came from Kaggle CPU kernels `climx-emu-c1/c2/c3` (land-only cache built in the kernel,
  self-check against a local reference block); blocks agree with local ones to 0.0005.
- No compute on the laptop from 14 Dec. Kaggle CPU kernels (4 vCPU, 5 sessions) and Colab high-RAM CPU
  (8 vCPU / 50 GB / 226 GB, ~0.25 units/h; helpers in `colab/`).
- Aerosol variant (daily temperature shift = beta*dGSAT + gamma*d regional SO2), lite hold-outs, K=80:
  SSP5-8.5 0.264 vs 0.262 (temp), SSP3-7.0 0.234 vs 0.234, SSP1-2.6 0.030 vs 0.042; log form worse. Not used.

- Variance scaling, half-centering of template anomalies, 0.9 shrink (lite, hold out SSP5-8.5, K=80):
  0.264 / 0.263 / 0.263 vs 0.262 for plain temp. The SSP1-2.6 and SSP3-7.0 runs were lost (Colab idle
  timeout while the WSL CLI was stalled by another session's build); not rerun since nothing moved.
- Public notebooks (6 read): closest analog recipe scores 0.0924 with 800 members; best documented 0.10015
  (code not public); nothing explains 0.105-0.125.

## Review
- Final: 0.0940 public (120 realizations), mid-table; top 0.125, main cluster 0.105-0.108.
- What worked: official index code on the exact test time axis (364-day year 2100), land-only realizations,
  shard kernels with a self-check block, lite hold-outs to reject variants cheaply.
- What did not: every daily-field refinement tried (precipitation scaling, regional aerosol term, variance
  scaling, centering, shrink) moved the hold-out score by <= 0.003. The gap to the cluster is unexplained.
- Process misses: two kernels lost to a CRLF arg; one orphan Colab VM; three Colab VMs idled ~2 h (about
  2.7 units total spent) because the watcher's CLI call hung. Use `timeout` on every remote CLI call.
- 15 Dec, final slot (user: "nothing to lose"): 200 realizations (121-200 from kernels `climx-emu-d1..d5`) -> 0.0916,
  below K=120 (0.0940). Analogs far from the target warming level add bias faster than they remove noise,
  as the lite tests had hinted. Best entry remains `analog_temp_K120.parquet`.
