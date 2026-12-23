#!/bin/bash
# Per account: cache (CPU) -> stage0b (GPU) -> train (+ A baselines). Status polling only; downloads json/logs on finish/error.
cd "$(dirname "$0")"
declare -A U=([a]=satyapaladugu [b]=satyapaladuguplus [c]=padmajapaladugu)
S=${START:-cache}; declare -A PH=([a]=${PH_A:-$S} [b]=${PH_B:-$S} [c]=${PH_C:-$S})
tok() { cat ~/.config/kaggle/$1/access_token; }
slug() { case $2 in cache) echo sf6-cache-$1;; stage0) echo sf6-stage0b-$1;; train) echo sf6-train-$1;; esac; }
dir() { case $2 in cache) echo cache-$1;; stage0) echo stage0-$1;; train) echo train-$1;; esac; }
done_n=0
while [ $done_n -lt 3 ]; do
  done_n=0
  for acc in a b c; do
    ph=${PH[$acc]}
    [ $ph = end ] || [ $ph = fail ] && { done_n=$((done_n+1)); continue; }
    st=$(KAGGLE_API_TOKEN=$(tok $acc) timeout 60 kaggle kernels status ${U[$acc]}/$(slug $acc $ph) 2>&1 | tail -1)
    echo "$(date '+%H:%M') $acc $ph $st"
    if [[ "$st" == *COMPLETE* ]]; then
      mkdir -p results/${ph}_$acc
      KAGGLE_API_TOKEN=$(tok $acc) timeout 300 kaggle kernels output ${U[$acc]}/$(slug $acc $ph) -p results/${ph}_$acc --file-pattern '.*(stage0|cache|baselines_fold[0-9]|score_.*)\.json$|.*\.log$' >/dev/null 2>&1
      case $ph in
        cache) nxt=stage0;; stage0) nxt=train;; train) nxt=end;;
      esac
      if [ $nxt != end ]; then
        KAGGLE_API_TOKEN=$(tok $acc) kaggle kernels push -p kaggle/$(dir $acc $nxt) 2>&1 | tail -1
        if [ $nxt = train ] && [ $acc = a ]; then for b in a1 a2; do KAGGLE_API_TOKEN=$(tok a) kaggle kernels push -p kaggle/baselines-$b 2>&1 | tail -1; done; fi
      fi
      PH[$acc]=$nxt
    elif [[ "$st" == *ERROR* || "$st" == *CANCEL* ]]; then
      mkdir -p results/${ph}_$acc
      KAGGLE_API_TOKEN=$(tok $acc) timeout 300 kaggle kernels output ${U[$acc]}/$(slug $acc $ph) -p results/${ph}_$acc --file-pattern '.*\.log$' >/dev/null 2>&1
      echo "$acc $ph FAILED"; PH[$acc]=fail
    fi
  done
  [ $done_n -lt 3 ] && sleep 900
done
echo chain finished
