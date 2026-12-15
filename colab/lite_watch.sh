#!/bin/bash
# colab/lite_watch.sh <session...> : poll job logs; when a job ends, save its log to work/klogs and stop the VM
C=$HOME/.local/bin/colab; cd /mnt/f/Kaggle/ClimX; left="$*"
for i in $(seq 1 40); do
  sleep 240; next=""
  for S in $left; do
    L=$(echo "print(open('/content/job.log').read()[-9000:])" | $C exec -s "$S" 2>&1 | grep -v "^\[colab\]")
    if echo "$L" | grep -q "ALL DONE\|Traceback\|Error"; then
      echo "$L" > work/klogs/colab_$S.log; $C stop -s "$S" 2>&1 | tail -1; echo "$(date +%T) $S finished"
    else next="$next $S"; fi
  done
  left="$next"; [ -z "$left" ] && break
done
echo "WATCH END; still running:$left"
