"""Build the Super Frontal v6 Kaggle notebooks (code cloned from a pushed git commit; same setup as v5).

  python build_kaggle_v6.py   -> kaggle/<stage>/{notebook.ipynb, kernel-metadata.json}
  KAGGLE_API_TOKEN=... kaggle kernels push -p kaggle/<stage>

Per account X in a, b, c (each builds its own caches: kernel outputs are private to an account):
  v6-stage0-X (GPU)  cache_stage -> stage0_v6 folds 0-4 (+ cheap baseline rows on A)
  v6-train-X  (GPU)  run_queue_v6 over its arms (input: v6-stage0-X)
  v6-baselines-a1/a2 (A CPU)  SVMD-FCM / VME-GMETV rows (input: v6-stage0-a)
Arms: A main x seeds 0,1 | B swin, filterbank, gateoff | C ganoff, teacheroff, cnnlstm, cnnlstm_osf.
"""
import json
import shutil  # noqa: F401
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "vmd_mode_gan_20261211"))
from build_kaggle import EXTRACT, SETUP, notebook  # noqa: E402

USERS = dict(a="satyapaladugu", b="satyapaladuguplus", c="padmajapaladugu")
DATASET = f"{USERS['a']}/lateral-eye-complete-dataset"
REPO = "https://github.com/saltypal/Lateral-eye-Artifact-removal.git"
V6 = ["common6.py", "vmd_templates.py", "eye_estimate.py", "labels_v6.py", "physics_v6.py", "teacher_v6.py",
      "asr_v6.py", "folds_v6.py", "osf_folds_v6.json", "cache_stage.py", "data_v6.py", "model_v6.py", "stage0_v6.py",
      "judges_v6.py", "score_v6.py", "baselines_v6.py", "train_v6.py", "run_queue_v6.py", "requirements_v6.txt"]
EXTRA = [("experiments/super_frontal_v5/" + f, f) for f in
         ("sf_linear.py", "sf5_prep_stage.py", "klados_folds.py", "asrpy/__init__.py", "asrpy/asr.py", "asrpy/asr_utils.py")]
EXTRA += [("experiments/super_frontal_v3/common.py", "common.py"), ("experiments/super_frontal_v3/metrics.py", "metrics.py")]
EXTRA += [(f"src/eog_clean/{f}", f"src/eog_clean/{f}") for f in
          ("__init__.py", "vmd.py", "data.py", "osf_reader.py", "paper_methods.py")]
FIND = ('def find_dir(pattern):\n'
        '    hits = sorted(p.parent for p in Path("/kaggle/input").rglob(pattern))\n'
        '    assert hits, pattern + " not found under /kaggle/input"\n'
        '    return str(hits[0])\n')
PIP = ('subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements_v6.txt")], check=True)\n'
       'os.environ["OMP_NUM_THREADS"] = "1"\n')
ARMS = dict(a=[("main", s) for s in (0, 1)], b=[("swin", 0), ("filterbank", 0), ("gateoff", 0)],
            c=[("main", 0), ("cnnlstm_osf", 0)])   # v6.1 rerun (v6 C arms done 12-16)
BUDGET = dict(a=1.9, b=1.35, c=1.9)          # hours per run, so each kernel ends < 12 h on T4 x2


def layout():
    rel = str(HERE.relative_to(ROOT))
    return [(f"{rel}/{f}", f) for f in V6] + EXTRA


def git_commit():
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    dirty = run("status", "--porcelain", "--", *[str(ROOT / s) for s, _ in layout()]).stdout.strip()
    if dirty:
        raise SystemExit("commit these first:\n" + dirty)
    head = run("rev-parse", "HEAD").stdout.strip()
    if not run("branch", "-r", "--contains", head).stdout.strip():
        raise SystemExit(f"push {head[:8]} to GitHub first")
    return head


def git_setup(commit, build):
    head = SETUP.split('payload = base64')[0].replace("__SHA__", commit).replace("__BUILD__", build)
    tail = SETUP[SETUP.index('print("python"'):]
    body = (f"import shutil\nREPO, COMMIT = {REPO!r}, {commit!r}\nLAYOUT = {layout()!r}\n"
            "subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', REPO, '/kaggle/repo'], check=True)\n"
            "subprocess.run(['git', '-C', '/kaggle/repo', 'checkout', '-q', COMMIT], check=True)\n"
            "CODE = Path('/kaggle/working/code'); CODE.mkdir(parents=True, exist_ok=True)\n"
            "for src, dst in LAYOUT:\n"
            "    (CODE / dst).parent.mkdir(parents=True, exist_ok=True); shutil.copy(Path('/kaggle/repo') / src, CODE / dst)\n"
            "(CODE / 'SOURCE_SHA256.txt').write_text(COMMIT + '\\n' + BUILD + '\\n')\n"
            "print('git', COMMIT, 'build', BUILD)\n")
    return head + body + tail


def py(script, args, log, soft=False):
    a = ", ".join(f'"{x}"' if not x.startswith("@") else x[1:] for x in args)
    call = f'run([sys.executable, "-u", "-W", "ignore", "{script}", {a}], "{log}")'
    return f"try:\n    {call}\nexcept Exception as e:\n    print('FAILED', e)\n" if soft else call + "\n"


def stages():
    st = {}
    W = "/kaggle/working"
    for acc, user in USERS.items():
        st[f"cache-{acc}"] = dict(user=user, slug=f"sf6-cache-{acc}", title=f"SF6 Cache {acc.upper()}", datasets=[DATASET],
                                  kernels=[], gpu=False, cells=[
            PIP + EXTRACT + 'klados = extract("klados")\nosf = extract("Dataset1_OSF")\nncpu = str(os.cpu_count())',
            py("cache_stage.py", ["--osf", "@str(osf)", "--klados", "@str(klados)", "--folds", "osf_folds_v6.json",
                                  "--out", f"{W}/cache", "--workers", "@ncpu"], "cache.log")])
        cache_cell = (PIP + FIND + 'ncpu = str(os.cpu_count())\nhits = list(Path("/kaggle/input").rglob("cache.json"))\n'
                      'assert hits, "no cache input"\n'
                      'shutil.copytree(hits[0].parent, "/kaggle/working/cache", dirs_exist_ok=True); print("cache from", hits[0].parent)\n')
        cells = [cache_cell]
        s0 = "".join(py("stage0_v6.py", ["--cache", f"{W}/cache", "--folds", "osf_folds_v6.json", "--out", f"{W}/stage0",
                                         "--fold", str(f), "--workers", "@ncpu"], f"stage0_f{f}.log", soft=True) for f in range(5))
        cells.append(s0)
        if acc == "a":
            cells.append("".join(py("baselines_v6.py", ["--cache", f"{W}/cache", "--stage0", f"{W}/stage0", "--folds",
                                                         "osf_folds_v6.json", "--fold", str(f), "--out", f"{W}/baselines",
                                                         "--no_vmd", "--workers", "@ncpu"], f"baselines_cheap_f{f}.log")
                                 for f in range(5)))
        st[f"stage0-{acc}"] = dict(user=user, slug=f"sf6-stage0b-{acc}", title=f"SF6 Stage0b {acc.upper()}",
                                   datasets=[], kernels=[f"{user}/sf6-cache-{acc}"], gpu=True, cells=cells)
        jobs = ",".join(f"{arm}:{f}:{s}" for arm, s in ARMS[acc] for f in range(5))
        common = f"--cache @C --stage0 @S --folds osf_folds_v6.json --out {W}/runs --budget_hours {BUDGET[acc]}"
        st[f"train-{acc}"] = dict(user=user, slug=f"sf6-train-{acc}", title=f"SF6 Train {acc.upper()}", datasets=[],
                                  kernels=[f"{user}/sf6-stage0b-{acc}"], gpu=True, cells=[
            PIP + FIND + 'C = find_dir("cache.json")\nS = str(Path(find_dir("stage0.json")).parent)\n'
            f'common = {common!r}.replace("@C", C).replace("@S", S)\n'
            + py("run_queue_v6.py", ["--jobs", jobs, "--common", "@common"], "queue.log")])
    for name, folds in (("a1", (0, 1, 2)), ("a2", (3, 4))):
        st[f"baselines-{name}"] = dict(user=USERS["a"], slug=f"sf6-baselines-{name}", title=f"SF6 Baselines {name.upper()}",
                                       datasets=[], kernels=[f"{USERS['a']}/sf6-stage0b-a"], gpu=False, cells=[
            PIP + FIND + 'C = find_dir("cache.json")\nS = str(Path(find_dir("stage0.json")).parent)\nncpu = str(os.cpu_count())\n'
            + "".join(py("baselines_v6.py", ["--cache", "@C", "--stage0", "@S", "--folds", "osf_folds_v6.json", "--fold", str(f),
                                             "--out", f"{W}/baselines", "--workers", "@ncpu"], f"baselines_f{f}.log") for f in folds)])
    return st


def main():
    commit = git_commit()
    build = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    setup = git_setup(commit, build)
    receipt = dict(build=build, git_commit=commit, stages={})
    for stage, spec in stages().items():
        d = HERE / "kaggle" / stage
        d.mkdir(parents=True, exist_ok=True)
        (d / "notebook.ipynb").write_text(json.dumps(notebook([setup] + spec["cells"]), indent=1))
        meta = dict(id=f"{spec['user']}/{spec['slug']}", title=spec["title"], code_file="notebook.ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=spec["gpu"], enable_internet=True,
                    dataset_sources=spec["datasets"], kernel_sources=spec["kernels"], competition_sources=[])
        if spec["gpu"]:
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        receipt["stages"][stage] = meta
    (HERE / "kaggle" / "build.json").write_text(json.dumps(receipt, indent=1))
    print("built", build, commit)


if __name__ == "__main__":
    main()
