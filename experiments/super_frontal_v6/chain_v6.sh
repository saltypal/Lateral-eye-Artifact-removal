#!/bin/bash
# Poll stage0 kernels every 15 min (status only); when one completes, push its train kernel (+ A baselines).
# On error: download only the logs. Metered connection: no outputs downloaded here.
cd "$(dirname "$0")"
declare -A U=([a]=satyapaladugu [b]=satyapaladuguplus [c]=padmajapaladugu)
declare -A DONE
tok() { cat ~/.config/kaggle/$1/access_token; }
while [ ${#DONE[@]} -lt 3 ]; do
  for acc in a b c; do
    [ -n "${DONE[$acc]}" ] && continue
    st=$(KAGGLE_API_TOKEN=$(tok $acc) timeout 60 kaggle kernels status ${U[$acc]}/sf6-stage0b-$acc 2>&1 | tail -1)
    echo "$(date '+%H:%M') $acc $st"
    if [[ "$st" == *COMPLETE* ]]; then
      mkdir -p results/stage0_$acc
      KAGGLE_API_TOKEN=$(tok $acc) timeout 300 kaggle kernels output ${U[$acc]}/sf6-stage0b-$acc -p results/stage0_$acc --file-pattern '.*(stage0|cache|baselines_fold\d|score_.*)\.json$' >/dev/null 2>&1
      KAGGLE_API_TOKEN=$(tok $acc) kaggle kernels push -p kaggle/train-$acc 2>&1 | tail -1
      if [ $acc = a ]; then for b in a1 a2; do KAGGLE_API_TOKEN=$(tok a) kaggle kernels push -p kaggle/baselines-$b 2>&1 | tail -1; done; fi
      DONE[$acc]=1
    elif [[ "$st" == *ERROR* || "$st" == *CANCEL* ]]; then
      mkdir -p results/stage0_$acc
      KAGGLE_API_TOKEN=$(tok $acc) timeout 300 kaggle kernels output ${U[$acc]}/sf6-stage0b-$acc -p results/stage0_$acc --file-pattern '.*\.log$' >/dev/null 2>&1
      echo "$acc FAILED"; DONE[$acc]=fail
    fi
  done
  [ ${#DONE[@]} -lt 3 ] && sleep 900
done
echo chain finished
