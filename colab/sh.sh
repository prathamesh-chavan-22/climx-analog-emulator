#!/bin/bash
# colab/sh.sh <session> '<shell command>' : run a shell command on the VM and print its output
C=$HOME/.local/bin/colab; S=$1; shift
echo "import subprocess; r=subprocess.run('''$*''', shell=True, capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-1500:])" | $C exec -s "$S" 2>&1 | grep -v "^\[colab\]"
