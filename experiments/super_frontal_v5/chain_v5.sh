#!/bin/bash
# Wait for sf5-prep, fetch its JSON/log, then push sf5-train (A GPU). JSON/log downloads only (metered).
cd "$(dirname "$0")"
export KAGGLE_API_TOKEN=$(cat ~/.config/kaggle/a/access_token)
LOG=results/chain_v5.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
wait_for() {
  while true; do
    s=$(timeout 60 kaggle kernels status "$1" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | cut -d. -f2)
    say "$1 ${s:-UNKNOWN}"
    case "$s" in COMPLETE) return 0;; ERROR|CANCEL*) return 1;; esac
    sleep 600
  done
}
if wait_for satyapaladugu/sf5-prep; then
  timeout 300 kaggle kernels output satyapaladugu/sf5-prep -p results/sf5_prep --file-pattern '(\.json|\.log)$' >> "$LOG" 2>&1
  timeout 120 kaggle kernels push -p kaggle/train >> "$LOG" 2>&1 && say "pushed sf5-train" || say "push sf5-train failed"
else
  timeout 300 kaggle kernels output satyapaladugu/sf5-prep -p results/sf5_prep --file-pattern '(\.json|\.log)$' >> "$LOG" 2>&1
  say "sf5-prep failed; not pushing train"
fi
