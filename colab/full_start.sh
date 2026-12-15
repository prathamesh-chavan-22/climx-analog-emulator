#!/bin/bash
# colab/full_start.sh <session> <r0> <K> <mode> <blocks> : start a high-RAM CPU VM and launch a full-resolution shard detached
C=$HOME/.local/bin/colab; S=$1; shift
cd /mnt/f/Kaggle/ClimX || exit 1
tar czf work/tmp/full_bundle.tgz climx/cache.py climx/compute_indices.py climx/emulate_full.py climx/gsat.py climx/validate_lite.py climx/validate_aer.py \
    external/ClimX/rnNSE.py external/ClimX/src/indices_xclim.py external/ClimX/src/index_metadata.py \
    work/full/analogs_ssp245_all.npz work/tmp/ref_block04_K1_land.npy colab/full_job.py
$C new -s "$S" --high-mem 2>&1 | tail -2
$C status -s "$S" 2>&1 | grep -q "not found" && { echo "session not created"; exit 1; }
echo "import os; os.makedirs('/content/climx', exist_ok=True)" | $C exec -s "$S" 2>&1 | tail -1
$C upload -s "$S" work/tmp/full_bundle.tgz /content/climx/bundle.tgz 2>&1 | tail -1
echo "import subprocess, os
subprocess.run(['tar','xzf','/content/climx/bundle.tgz','-C','/content/climx'], check=True)
log = open('/content/job.log','w')
subprocess.Popen(['nohup','python','-u','/content/climx/colab/full_job.py'] + '$*'.split(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print('launched', os.cpu_count(), 'cpus')" | $C exec -s "$S" 2>&1 | tail -2
