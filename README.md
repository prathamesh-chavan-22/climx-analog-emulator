# ClimX main track: analog emulator

Code for an entry in the Kaggle competition [ClimX: Extreme-aware climate model emulation](https://www.kaggle.com/competitions/climx-main-track)
(main track). Public leaderboard score: **0.0940** with 120 realizations (0.0816 with 20, 0.0916 with 200).
The top of the leaderboard was 0.125 and most teams were at 0.105-0.108, so this is a mid-table entry.

## Method

For each SSP2-4.5 year, a realization is the daily fields of a training-scenario year (SSP1-2.6, SSP3-7.0 or
SSP5-8.5, 2015-2100) whose forced global-mean temperature is close to the target's:

1. **Forced global temperature** (`climx/gsat.py`): least-squares fit of global-mean `tas` on low-passed greenhouse-gas
   forcing (time scales 4, 30, 300 years) and low-passed SO2 emissions, from the organizers' forcing data.
2. **Analog years** (`climx/emulate_full.py`): realization *r* of a target year uses the *r*-th nearest pool year in
   forced global temperature.
3. **Temperature shift**: daily `tas`, `tasmax`, `tasmin` are shifted per cell and calendar month by
   (pattern-scaling slope) x (target minus analog forced temperature). Precipitation is left as is.
4. **Indices**: the 15 indices are computed per realization with the organizers' code (`src/indices_xclim.py`,
   xclim 0.59.1) on the exact test time axis (the test period ends on 30 Dec 2100, so 2100 has 364 days).
5. **Ensemble**: unweighted mean of the indices over realizations. Nothing else is done to the indices.

Only the organizers' data is used. Land cells get all realizations; ocean cells, which are not scored, get one.

## What was tried and did not help

On held-out training scenarios (lite grid): precipitation scaling, a regional SO2 term in the temperature shift,
variance scaling of daily temperatures, partial removal of each analog year's own anomaly, and a 0.9 shrink of
the shift all changed the score by 0.003 or less. More than about 120 realizations lowered the leaderboard score.
See `tasks/todo.md` for the numbers and `tasks/lessons.md` for process notes.

## Layout

- `climx/` - emulator, cache builder, index wrapper, submission writer, validation scripts
- `kaggle_kernel/` - builds self-contained Kaggle CPU kernels that download the data, build a land-only cache and
  compute a shard of realizations (`build.py`; set your own Kaggle username in the kernel id)
- `colab/` - helper scripts for running the same jobs on Colab CPU sessions through the `colab` CLI
- `work/full/analogs_ssp245_all.npz`, `work/tmp/ref_block04_K1_land.npy` - analog table and self-check reference
  used by the kernels

## Running

Needs Python 3.11, the packages in `requirements.txt`, the official repo cloned to `external/ClimX`
(<https://github.com/IPL-UV/ClimX>), and the data from the Hugging Face dataset `isp-uv-es/ClimX`
(lite files in `data/lite/`, full files converted with `climx/cache.py`).

```
python -m climx.cache <file.nc> work/cache/<scenario>
python -m climx.emulate_full ssp245 120 temp work/full/t245 4
python -m climx.submit work/full/t245 K120 submissions/out.parquet
```

Paths and the Kaggle/Colab wrappers reflect the machine this was run on and will need adjusting.
