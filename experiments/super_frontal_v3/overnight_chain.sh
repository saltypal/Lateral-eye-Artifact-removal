#!/usr/bin/env bash
# Overnight chain on Kaggle account A only (low bandwidth: status polls every 10 min,
# small pushes, downloads only JSON/log files).
#   1. wait for sf3-teacher-klados and sf3-teacher-osf to COMPLETE
#   2. push sf3-eval-inputs (CPU), wait for COMPLETE
#   3. push sf3-student-gan (GPU T4x2)
# Any ERROR/CANCEL stops the chain (no blind retries). Log: results/overnight_chain.log
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG="$HERE/results/overnight_chain.log"
mkdir -p "$HERE/results"
K="kaggle-a"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
status() {  # prints COMPLETE / RUNNING / ERROR / ... ; retries network failures
  for _ in 1 2 3; do
    s=$(timeout 60 $K kernels status "satyapaladugu/$1" 2>&1 | tail -1)
    case "$s" in *KernelWorkerStatus.*) echo "${s##*KernelWorkerStatus.}" | tr -d '"'; return;; esac
    sleep 60
  done
  echo "UNKNOWN"
}
wait_for() {  # wait until every named kernel is COMPLETE; return 1 on error
  while true; do
    all=1
    for k in "$@"; do
      s=$(status "$k")
      case "$s" in
        COMPLETE) ;;
        ERROR|CANCEL*) say "$k ended with $s; chain stopped"; return 1;;
        *) all=0;;
      esac
    done
    [ $all = 1 ] && return 0
    sleep 600
  done
}
fetch() {  # small files only
  d="$HERE/results/$2"; mkdir -p "$d"
  timeout 600 $K kernels output "satyapaladugu/$1" -p "$d" --file-pattern "$3" >> "$LOG" 2>&1
}
say "chain started"
wait_for sf3-teacher-klados sf3-teacher-osf || exit 1
say "teachers complete"
fetch sf3-teacher-klados teacher_klados '.*(e3_klados\.json|teacher_fold[0-9]\.json|\.log)$'
fetch sf3-teacher-osf teacher_osf '.*\.log$'
timeout 300 $K kernels push -p "$HERE/kaggle/evalinputs" >> "$LOG" 2>&1 && say "pushed sf3-eval-inputs" || { say "push eval-inputs failed"; exit 1; }
sleep 300
wait_for sf3-eval-inputs || exit 1
say "eval-inputs complete"
fetch sf3-eval-inputs eval_inputs '.*(eval_inputs\.json|\.log)$'
timeout 300 $K kernels push -p "$HERE/kaggle/student" >> "$LOG" 2>&1 && say "pushed sf3-student-gan" || { say "push student failed"; exit 1; }
sleep 900
s=$(status sf3-student-gan); say "student status 15 min after push: $s"
say "chain finished (student keeps running on Kaggle, ~11 h budget)"
