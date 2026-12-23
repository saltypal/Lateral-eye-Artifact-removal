"""Run train_v6 jobs over the visible GPUs, one job per GPU at a time (T4 x2 -> 2 in parallel).

  python run_queue_v6.py --jobs "main:0:0,main:1:0" --common "--cache C --stage0 S --folds F --out O"
  job = arm:fold:seed
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--common", required=True)
    ap.add_argument("--logs", default="/kaggle/working/logs")
    a = ap.parse_args()
    jobs = [j.split(":") for j in a.jobs.split(",") if j]
    ngpu = max(1, torch.cuda.device_count())
    Path(a.logs).mkdir(parents=True, exist_ok=True)
    running, done = {}, []
    while jobs or running:
        for g in range(ngpu):
            if g not in running and jobs:
                arm, fold, seed = jobs.pop(0)
                cmd = [sys.executable, "-u", "-W", "ignore", "train_v6.py", "--arm", arm, "--fold", fold, "--seed", seed,
                       *shlex.split(a.common)]
                log = open(Path(a.logs) / f"train_{arm}_f{fold}_s{seed}.log", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                running[g] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), f"{arm}:{fold}:{seed}", time.time())
                print("start", running[g][1], "gpu", g, flush=True)
        for g, (p, name, t0) in list(running.items()):
            if p.poll() is not None:
                print("end", name, "rc", p.returncode, "min", round((time.time() - t0) / 60, 1), flush=True)
                done.append((name, p.returncode))
                del running[g]
        time.sleep(20)
    print("all done", done, flush=True)


if __name__ == "__main__":
    main()
