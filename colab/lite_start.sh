#!/bin/bash
# colab/lite_start.sh <session> <holdout> <n_real> <modes...> : start a high-RAM CPU VM and launch the lite test detached
C=$HOME/.local/bin/colab; S=$1; shift
cd /mnt/f/Kaggle/ClimX || exit 1
tar czf work/tmp/lite_bundle.tgz climx/compute_indices.py climx/gsat.py climx/validate_lite.py climx/validate_aer.py climx/validate_var.py \
    external/ClimX/src/indices_xclim.py external/ClimX/src/index_metadata.py colab/lite_job.py
$C new -s "$S" --high-mem 2>&1 | tail -2
$C status -s "$S" 2>&1 | grep -q "not found" && { echo "session not created"; exit 1; }
echo "import os; os.makedirs('/content/climx', exist_ok=True)" | $C exec -s "$S" 2>&1 | tail -1
$C upload -s "$S" work/tmp/lite_bundle.tgz /content/climx/bundle.tgz 2>&1 | tail -1
echo "import subprocess, os
subprocess.run(['tar','xzf','/content/climx/bundle.tgz','-C','/content/climx'], check=True)
log = open('/content/job.log','w')
subprocess.Popen(['nohup','env','CLIMX_TEST=climx.validate_var','python','/content/climx/colab/lite_job.py'] + '$*'.split(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print('launched', os.cpu_count(), 'cpus')" | $C exec -s "$S" 2>&1 | tail -2
