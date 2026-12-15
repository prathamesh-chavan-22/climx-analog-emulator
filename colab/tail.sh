#!/bin/bash
# colab/tail.sh <session> [n lines] [logfile] : print the tail of the job log on the VM
C=$HOME/.local/bin/colab
echo "print(''.join(open('${3:-/content/job.log}').readlines()[-${2:-15}:]))" | $C exec -s "$1" 2>&1 | grep -v "^\[colab\]"
