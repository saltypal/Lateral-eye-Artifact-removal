#!/usr/bin/env bash
# v4 chain (metered link): status polls every 15 min, JSON/log-only downloads, stops on any error.
#   klados cache done (+ AutoVMD keeps K=4 if it has run) -> push sf4-train-main -> done -> push sf4-train-ablate
cd "$(dirname "$0")"
LOG=results/chain_v4.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
status() { # $1 cli $2 kernel -> COMPLETE/RUNNING/ERROR/...
  for i in 1 2 3; do
    s=$(timeout 60 $1 kernels status "$2" 2>&1 | tail -1)
    case "$s" in *KernelWorkerStatus.*) echo "${s##*KernelWorkerStatus.}" | tr -d '"'; return;; esac
    sleep 60
  done; echo "UNKNOWN"; }
wait_done() { # $1 cli $2 kernel
  while true; do
    s=$(status "$1" "$2"); say "$2 $s"
    case "$s" in COMPLETE) return 0;; ERROR|CANCEL*) return 1;; esac
    sleep 900
  done; }
small() { # $1 cli $2 kernel $3 dir
  mkdir -p "$3"; timeout 900 $1 kernels output "$2" -p "$3" --file-pattern '(\.json|\.jsonl|\.log)$' >> "$LOG" 2>&1; }
say "chain start"
say "klados cache already COMPLETE"

sleep 300   # let the re-pushed teacher (averaged threshold) start
wait_done kaggle-a satyapaladugu/sf4-eog-teacher || { say "teacher failed; stop before GPU"; small kaggle-a satyapaladugu/sf4-eog-teacher results/eog_teacher; exit 1; }
small kaggle-a satyapaladugu/sf4-eog-teacher results/eog_teacher
say "teacher v2 done (averaged threshold); K=4/alpha=2000 kept by decision 14 Dec"
timeout 120 kaggle-a kernels push -p kaggle/trainmain >> "$LOG" 2>&1 && say "pushed sf4-train-main" || { say "push failed"; exit 1; }
sleep 600
wait_done kaggle-a satyapaladugu/sf4-train-main; rc=$?
small kaggle-a satyapaladugu/sf4-train-main results/train_main
[ $rc -eq 0 ] || say "train-main not COMPLETE (partial results kept); pushing ablations anyway"
timeout 120 kaggle-a kernels push -p kaggle/trainablate >> "$LOG" 2>&1 && say "pushed sf4-train-ablate"
sleep 600
wait_done kaggle-a satyapaladugu/sf4-train-ablate
small kaggle-a satyapaladugu/sf4-train-ablate results/train_ablate
say "chain end"
