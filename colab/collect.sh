#!/bin/bash
# colab/collect.sh <session...> : save each job log to work/klogs, stop the VM if the job ended
C=$HOME/.local/bin/colab; cd /mnt/f/Kaggle/ClimX
for S in "$@"; do
  L=$(echo "print(open('/content/job.log').read()[-9000:])" | timeout 900 $C exec -s "$S" 2>&1 | grep -v "^\[colab\]")
  echo "$L" > work/klogs/colab_$S.log; echo "$(date +%T) $S log $(echo "$L" | wc -c) bytes"
  if echo "$L" | grep -q "ALL DONE\|Traceback\|Error\|not found"; then timeout 900 $C stop -s "$S" 2>&1 | tail -1; fi
done
timeout 900 $C sessions 2>&1 | grep "^\[climx\|^\[?\|No active"
timeout 900 $C usage 2>&1 | grep -E "balance|Active"
echo COLLECT END
