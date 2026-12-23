"""Build the Super Frontal V1-GAN Kaggle notebooks (code cloned from a pushed git commit).

  python build_kaggle_v1g.py   -> kaggle/<stage>/{notebook.ipynb, kernel-metadata.json}
  KAGGLE_API_TOKEN=$(cat ~/.config/kaggle/a/access_token) kaggle kernels push -p kaggle/a

Stages (each GPU account preps its own data, then trains its arms on Klados folds 0-4):
  a    (B GPU, A's weekly GPU quota is used up)  gan (main), cnnlstm -> sf1g-train-main
  b    (B GPU)  gan_k3a2000, mlp
  c    (C GPU)  mlp_k3a2000, gan_noeog
  base (A CPU)  raw, VME-GMETV, EOG regression (oracle) on the same test windows
"""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
USERS = dict(a="satyapaladugu", b="satyapaladuguplus", c="padmajapaladugu")
DATASET = f"{USERS['a']}/lateral-eye-complete-dataset"
REPO = "https://github.com/saltypal/Lateral-eye-Artifact-removal.git"
FILES = ["common_v1g.py", "prep_v1g.py", "models_v1g.py", "score_v1g.py", "train_v1g.py", "train_v2.py", "baselines_v1g.py",
         "klados_folds.py", "tv.py", "osf_split.json", "sfdata/__init__.py", "sfdata/data.py", "sfdata/osf_reader.py",
         "sfdata/vme_gmetv.py", "sfdata/sf21_model.py", "posteval_v1g.py", "posteval_v2.py", "models_v3.py", "train_v3.py", "wholehead_v3.py",
         "asr_plugin_example.py", "baselines_v4.py", "examples_v3.py", "klados_eogcorr.py", "weights/cnnlstm2_fold0.pt", "heldout_regional.py"]

SETUP = r'''import base64, hashlib, io, json, os, platform, subprocess, sys, time, zipfile
from pathlib import Path
SOURCE_SHA256 = "__SHA__"
BUILD = "__BUILD__"
payload = base64.b64decode("""__ZIP__""")
assert hashlib.sha256(payload).hexdigest() == SOURCE_SHA256, "source snapshot corrupted"
CODE = Path("/kaggle/working/code"); CODE.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(payload)).extractall(CODE)
(CODE / "SOURCE_SHA256.txt").write_text(SOURCE_SHA256 + "\n" + BUILD + "\n")
print("source", SOURCE_SHA256, "build", BUILD)
print("python", sys.version.split()[0], platform.platform(), "cpus", os.cpu_count())
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus",
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
except Exception as e:
    print("torch unavailable", e)

def run(cmd, log):
    """Stream a stage's output live and keep a copy in /kaggle/working/logs."""
    Path("/kaggle/working/logs").mkdir(exist_ok=True)
    with open(f"/kaggle/working/logs/{log}", "w") as fh:
        p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end=""); fh.write(line); fh.flush()
        if p.wait() != 0:
            raise RuntimeError(f"{cmd[1]} failed with exit code {p.returncode}")
'''

EXTRACT = r'''import fnmatch
def find_input(pattern):
    hits = [p for p in Path("/kaggle/input").rglob(pattern)]
    assert hits, f"{pattern} not found under /kaggle/input"
    return hits[0]
bundle = find_input("complete_dataset.eogbundle")
manifest = json.loads(find_input("source_manifest.json").read_text())
expected = {f["path"]: f["sha256"] for f in manifest["files"]}
DATA = Path("/kaggle/tmp/data"); DATA.mkdir(parents=True, exist_ok=True)
def extract(top):
    """Extract one top-level dataset folder and verify every file against the manifest."""
    n = 0
    with zipfile.ZipFile(bundle) as z:
        for name in z.namelist():
            parts = Path(name).parts
            if top not in parts or name.endswith("/"):
                continue
            rel = "/".join(parts[parts.index(top):])
            target = DATA / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(target, "wb") as dst:
                digest = hashlib.sha256()
                for chunk in iter(lambda: src.read(1 << 23), b""):
                    digest.update(chunk); dst.write(chunk)
            if rel in expected and digest.hexdigest() != expected[rel]:
                raise ValueError("checksum mismatch: " + rel)
            n += 1
    print("extracted", top, n, "files")
    return DATA / top
'''


def notebook(cells):
    def cell(src):
        return dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                    source=src.splitlines(keepends=True))
    return dict(nbformat=4, nbformat_minor=5, cells=[cell(c) for c in cells],
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                              language_info=dict(name="python")))


def git_commit():
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    dirty = run("status", "--porcelain", "--", *[str(HERE / f) for f in FILES]).stdout.strip()
    if dirty:
        raise SystemExit("commit these first:\n" + dirty)
    head = run("rev-parse", "HEAD").stdout.strip()
    if not run("branch", "-r", "--contains", head).stdout.strip():
        raise SystemExit(f"push {head[:8]} to GitHub first")
    return head


def git_setup(commit, build):
    rel = str(HERE.relative_to(ROOT))
    layout = [(f"{rel}/{f}", f) for f in FILES]
    head = SETUP.split('payload = base64')[0].replace("__SHA__", commit).replace("__BUILD__", build)
    tail = SETUP[SETUP.index('print("python"'):]
    body = (f"import shutil\nREPO, COMMIT = {REPO!r}, {commit!r}\nLAYOUT = {layout!r}\n"
            "subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', REPO, '/kaggle/repo'], check=True)\n"
            "subprocess.run(['git', '-C', '/kaggle/repo', 'checkout', '-q', COMMIT], check=True)\n"
            "CODE = Path('/kaggle/working/code'); CODE.mkdir(parents=True, exist_ok=True)\n"
            "for src, dst in LAYOUT:\n"
            "    (CODE / dst).parent.mkdir(parents=True, exist_ok=True); shutil.copy(Path('/kaggle/repo') / src, CODE / dst)\n"
            "(CODE / 'SOURCE_SHA256.txt').write_text(COMMIT + '\\n' + BUILD + '\\n')\n"
            "print('git', COMMIT, 'build', BUILD)\n")
    return head + body + tail


PIP = 'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vmdpy", "pymatreader"{extra}], check=True)\n'


def prep_cell(configs, no_vmd=False):
    flag = '"--no_vmd"' if no_vmd else f'"--configs", "{configs}"'
    return (EXTRACT + 'klados = extract("klados")\nosf_raw = extract("Dataset1_OSF")\n'
            + PIP.format(extra=', "pysdkit==0.5.0"' if no_vmd else "")
            + 'os.environ["OMP_NUM_THREADS"] = "1"\n'
            f'run([sys.executable, "-u", "-W", "ignore", "prep_v1g.py", "--klados", str(klados), "--osf", str(osf_raw),\n'
            f'     "--out", "/kaggle/tmp/prep", {flag}], "prep.log")\n'
            'import shutil\nshutil.copy("/kaggle/tmp/prep/prep.json", "/kaggle/working/prep.json")')


def train_cell(arms, folds=(0, 1, 2, 3, 4), script="train_v2.py"):
    lines = ['os.environ["OMP_NUM_THREADS"] = "4"']
    for f in folds:
        lines.append('try:\n'
                     f'    run([sys.executable, "-u", "-W", "ignore", "{script}", "--prep", "/kaggle/tmp/prep", "--out", "/kaggle/working/runs",\n'
                     f'         "--fold", "{f}", "--epochs", "100", "--min_epochs", "30", "--patience", "20", "--budget_min", "55", "--arms", "{arms}"], "train_fold{f}.log")\n'
                     'except RuntimeError as err:\n'
                     f'    print("FOLD {f} FAILED", err)')
    return "\n".join(lines)


def wholehead_cell(src="final"):
    """SF-GAN (attached final run) on the front + basic asrpy ASR on the 12 non-frontal channels, scored on all 19."""
    return (
        'import glob\n'
        f'src = sorted(glob.glob("/kaggle/input/**/{src}/gan3_snrbest.pt", recursive=True))[0].rsplit("/", 1)[0]; print("model", src)\n'
        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "asrpy", "mne"], check=True)\n'
        'run([sys.executable, "-u", "-W", "ignore", "wholehead_v3.py", "--prep", "/kaggle/tmp/prep", "--klados", str(klados),\n'
        '     "--run", src, "--out", "/kaggle/working/wholehead.json"], "wholehead.log")\n'
        'print(open("/kaggle/working/logs/wholehead.log").read()[-3000:])\n')


def v3_cell(jobs, budget=640, epochs=150, extra=()):
    """Run one training process per GPU in parallel. jobs: list of (arms, folds) strings, one per GPU."""
    return (
        'import torch\n'
        'n_gpu = max(torch.cuda.device_count(), 1); print("GPUs:", n_gpu)\n'
        f'jobs = {jobs!r}\n'
        'procs = []\n'
        'Path("/kaggle/working/logs").mkdir(exist_ok=True)\n'
        'for g, (arms, folds) in enumerate(jobs):\n'
        '    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % n_gpu), OMP_NUM_THREADS="2")\n'
        '    log = open(f"/kaggle/working/logs/train_gpu{g}.log", "w")\n'
        '    cmd = [sys.executable, "-u", "-W", "ignore", "train_v3.py", "--prep", "/kaggle/tmp/prep", "--out", "/kaggle/working/runs",\n'
        f'           "--folds", folds, "--arms", arms, "--budget_min", "{budget}", "--epochs", "{epochs}", "--min_epochs", "{min(60, epochs)}"] + {list(extra)!r}\n'
        '    procs.append(subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, env=env))\n'
        'for p in procs:\n'
        '    print("exit", p.wait())\n'
        'import glob\n'
        'for f in sorted(glob.glob("/kaggle/working/runs/*/train.log")):\n'
        '    print(f); print("".join(l for l in open(f) if l.startswith(("TEST", "FOLD FAILED", "eognet {"))))\n')


def v3_missing_folds_cell(epochs=50, budget=110):
    """Finish a stopped 5-fold run: copy the folds that finished (gan3.json is written last) from the attached
    kernel, train only the others, two processes in parallel. Same settings as the first run."""
    return (
        'import glob, shutil, torch\n'
        'RUNS = Path("/kaggle/working/runs"); RUNS.mkdir(parents=True, exist_ok=True)\n'
        'Path("/kaggle/working/logs").mkdir(exist_ok=True)\n'
        'missing = []\n'
        'for f in range(5):\n'
        '    hit = [Path(h).parent for h in sorted(glob.glob(f"/kaggle/input/**/runs/fold{f}/gan3.json", recursive=True))]\n'
        '    hit = [h for h in hit if all((h / n).exists() for n in ("gan3_snrbest.pt", "eognet.pt", "detector.pt"))]\n'
        '    if hit:\n'
        '        shutil.copytree(hit[0], RUNS / f"fold{f}", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*_state.pt")); print("fold", f, "reused from", hit[0])\n'
        '    else:\n'
        '        missing.append(f)\n'
        'n_gpu = max(torch.cuda.device_count(), 1); print("train folds", missing, "GPUs", n_gpu, flush=True)\n'
        'procs = []\n'
        'for g in range(2):\n'
        '    folds = ",".join(map(str, missing[g::2]))\n'
        '    if not folds:\n'
        '        continue\n'
        '    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % n_gpu), OMP_NUM_THREADS="2")\n'
        '    log = open(f"/kaggle/working/logs/train_gpu{g}.log", "w")\n'
        '    cmd = [sys.executable, "-u", "-W", "ignore", "train_v3.py", "--prep", "/kaggle/tmp/prep", "--out", str(RUNS),\n'
        f'           "--folds", folds, "--arms", "gan3", "--budget_min", "{budget}", "--epochs", "{epochs}", "--min_epochs", "{min(60, epochs)}"]\n'
        '    procs.append(subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, env=env))\n'
        'for p in procs:\n'
        '    print("exit", p.wait())\n'
        'for f in sorted(glob.glob(str(RUNS / "*/train.log"))):\n'
        '    print(f); print("".join(l for l in open(f) if l.startswith(("TEST", "FOLD FAILED", "eognet {"))))\n')


def resume_cell(src, epochs=50, lr=2e-4, budget=640, extra=()):
    """Continue gan3 from a finished run attached as kernel input; print each epoch line live in the Kaggle log."""
    return (
        'import glob\n'
        f'src = sorted(glob.glob("/kaggle/input/**/{src}/gan3_snrbest.pt", recursive=True))[0].rsplit("/", 1)[0]; print("resume from", src)\n'
        'Path("/kaggle/working/logs").mkdir(exist_ok=True)\n'
        'cmd = [sys.executable, "-u", "-W", "ignore", "train_v3.py", "--prep", "/kaggle/tmp/prep", "--out", "/kaggle/working/runs",\n'
        f'       "--folds", "-1", "--arms", "gan3", "--resume", src, "--epochs", "{epochs}", "--min_epochs", "{epochs}",\n'
        f'       "--patience", "999", "--lr", "{lr}", "--snr_mode", "real", "--budget_min", "{budget}"{"".join(f', "{x}"' for x in extra)}]\n'
        'p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n'
        'log = open("/kaggle/working/logs/train.log", "w")\n'
        'for line in p.stdout:\n'
        '    log.write(line); log.flush()\n'
        '    if " ep " in line:\n'
        '        f = line.split(); d = dict(zip(f[3::2], f[4::2]))\n'
        '        print(f"ep {f[2]}  real {d.get(\'real_snr\')}  est {d.get(\'est_snr\')}  none {d.get(\'none_snr\')} dB  lr {d.get(\'lr\')}", flush=True)\n'
        '    elif line.startswith(("TEST", "FOLD FAILED", "Traceback", "gan3 resumed")):\n'
        '        print(line, end="", flush=True)\n'
        'print("exit", p.wait())\n')


def wholehead_folds_cell(folds=(0, 1, 2, 3, 4)):
    """Held-out whole head: each fold model (trained in this notebook) on its own unseen Klados test recordings."""
    return (
        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "asrpy", "mne"], check=True)\n'
        f'for f in {list(folds)!r}:\n'
        '    try:\n'
        '        run([sys.executable, "-u", "-W", "ignore", "wholehead_v3.py", "--prep", "/kaggle/tmp/prep", "--klados", str(klados),\n'
        '             "--run", f"/kaggle/working/runs/fold{f}", "--fold", str(f), "--out", f"/kaggle/working/wholehead_fold{f}.json"],\n'
        '            f"wholehead_fold{f}.log")\n'
        '    except RuntimeError as err:\n'
        '        print("WHOLEHEAD FOLD", f, "FAILED", err)\n'
        )


def heldout_cell(protocol, groups=(("ASR,Juggler ASR", ""),)):
    """Held-out whole head with the teammate's back-channel methods: every fold model from sf3-cv5b, one protocol.
    groups: (methods, file tag); each group runs on its own, so one that fails does not stop the others."""
    return (
        'import glob\nfrom concurrent.futures import ThreadPoolExecutor\n'
        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "asrpy==0.0.8", "mne", "mne-denoise==0.0.3", "pyriemann"], check=True)\n'
        'os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"\n'
        'PY = [sys.executable, "-u", "-W", "ignore", "heldout_regional.py"]\n'
        'run(PY + ["filter", "--klados", str(klados), "--prep", "/kaggle/tmp/prep", "--out", "/kaggle/tmp/hp"], "filter.log")\n'
        + ('KD, PREP, EXTRA = "/kaggle/tmp/hp/klados", "/kaggle/tmp/hp/prep", []\n' if protocol == "hp" else
           'KD, PREP, EXTRA = str(klados), "/kaggle/tmp/prep", ["--hp_klados", "/kaggle/tmp/hp/klados"]\n') +
        f'for METHODS, TAG in {list(groups)!r}:\n'
        '    def fold(f):\n'
        '        src = str(Path(sorted(glob.glob(f"/kaggle/input/**/runs/fold{f}/gan3_snrbest.pt", recursive=True))[0]).parent)\n'
        f'        run(PY + ["eval", "--klados", KD, "--prep", PREP, "--asr", f"/kaggle/tmp/asr{{TAG}}.npz", "--run", src, "--fold", str(f), "--protocol", "{protocol}",\n'
        f'                  "--out", f"/kaggle/working/heldout_{protocol}{{TAG}}_fold{{f}}.json"] + EXTRA, f"eval{{TAG}}_fold{{f}}.log")\n'
        '    try:\n'
        '        run(PY + ["asr", "--klados", KD, "--out", f"/kaggle/tmp/asr{TAG}.npz", "--methods", METHODS], f"asr{TAG}.log")\n'
        '        with ThreadPoolExecutor(2) as ex:\n'
        '            list(ex.map(fold, range(5)))\n'
        '    except RuntimeError as err:\n'
        '        print("GROUP FAILED", METHODS, err)\n')


def pe_cell(arms, base=False):
    return ('run([sys.executable, "-u", "-W", "ignore", "posteval_v2.py", "--prep", "/kaggle/tmp/prep", "--runs", "/kaggle/input",\n'
            f'     "--arms", "{arms}", "--out", "/kaggle/working/posteval.json"' + (', "--baselines"' if base else "") + '], "posteval.log")')


def stages():
    """v2 (18 Dec, 15:00): EOG-optional SF-GAN, clean-reference judge, identity + Higuchi losses, physics mixtures."""
    base = dict(datasets=[DATASET], kernels=[])
    return {
        "a": dict(user=USERS["b"], slug="sf1g-train-main100", title="SF1G Train Main100", gpu=True, **base,
                  cells=[prep_cell("3_500"), train_cell("gan2,cnnlstm2")]),
        "b": dict(user=USERS["b"], slug="sf1g-train-b", title="SF1G Train B", gpu=True, **base,
                  cells=[prep_cell("3_500,3_2000"), train_cell("gan2_k3a2000,gan2_nopair")]),
        "c": dict(user=USERS["c"], slug="sf1g-train-c", title="SF1G Train C", gpu=True, **base,
                  cells=[prep_cell("3_500,3_2000"), train_cell("mlp2,mlp2_k3a2000,gan2_noeog")]),
        "s1": dict(user=USERS["c"], slug="sf1g-train-seed1", title="SF1G Train Seed1", gpu=True, **base,
                   cells=[prep_cell("3_500"), train_cell("gan2,cnnlstm2").replace('"--arms"', '"--seed", "1", "--arms"')]),
        "v3c": dict(user=USERS["c"], slug="sf3-train-c", title="SF3 Train C", gpu=True, datasets=[DATASET], kernels=[],
                    cells=[prep_cell("3_500"), v3_cell([("gan3", "0"), ("gan3", "1")], epochs=50)]),
        "v3c150": dict(user=USERS["c"], slug="sf3-train-c150", title="SF3 Train C150", gpu=True, datasets=[DATASET], kernels=[],
                       cells=[prep_cell("3_500"), v3_cell([("gan3", "0"), ("gan3", "1")])]),
        "v3b": dict(user=USERS["b"], slug="sf3-train-b", title="SF3 Train B", gpu=True, datasets=[DATASET], kernels=[],
                    cells=[prep_cell("3_500"), v3_cell([("gan3", "2"), ("gan3", "3")])]),
        "v3final": dict(user=USERS["a"], slug="sf3-final", title="SF3 Final", gpu=True, datasets=[DATASET], kernels=[],
                        cells=[prep_cell("3_500"), v3_cell([("gan3", "-1")], extra=("--patience", "999"))]),
        "v3r1": dict(user=USERS["a"], slug="sf3-final-r1", title="SF3 Final R1", gpu=True, datasets=[DATASET],
                     kernels=[f'{USERS["a"]}/sf3-final'], cells=[prep_cell("3_500"), resume_cell("final")]),
        "v3r2": dict(user=USERS["a"], slug="sf3-final-r2", title="SF3 Final R2", gpu=True, datasets=[DATASET],
                     kernels=[f'{USERS["a"]}/sf3-final-r1'], cells=[prep_cell("3_500"), resume_cell("final")]),
        "v3r3": dict(user=USERS["a"], slug="sf3-final-r3", title="SF3 Final R3", gpu=True, datasets=[DATASET],
                     kernels=[f'{USERS["a"]}/sf3-final-r2'], cells=[prep_cell("3_500"), resume_cell("final", epochs=150)]),
        "wh": dict(user=USERS["a"], slug="sf3-wholehead", title="SF3 Wholehead", gpu=False, datasets=[DATASET],
                   kernels=[f'{USERS["a"]}/sf3-final-r2'], cells=[prep_cell("3_500"), wholehead_cell("final")]),
        "v3r3c": dict(user=USERS["a"], slug="sf3-final-r3c", title="SF3 Final R3c", gpu=True, datasets=[DATASET],
                      kernels=[f'{USERS["a"]}/sf3-final-r2'], cells=[prep_cell("3_500"), resume_cell("final", epochs=250, budget=330)]),
        "cv5": dict(user=USERS["b"], slug="sf3-cv5", title="SF3 CV5", gpu=True, datasets=[DATASET], kernels=[],
                    cells=[prep_cell("3_500"), v3_cell([("gan3", "0,2,4"), ("gan3", "1,3")], epochs=50, budget=110),
                           wholehead_folds_cell()]),
        "cv5b": dict(user=USERS["b"], slug="sf3-cv5b", title="SF3 CV5b", gpu=True, datasets=[DATASET],
                     kernels=[f'{USERS["b"]}/sf3-cv5'],
                     cells=[prep_cell("3_500"), v3_missing_folds_cell(), wholehead_folds_cell()]),
        **{f"ho_{p}": dict(user=USERS["b"], slug=f"sf3-heldout-{p}", title=f"SF3 Heldout {p.capitalize()}", gpu=False, datasets=[DATASET],
                           kernels=[f'{USERS["b"]}/sf3-cv5b'], cells=[prep_cell("3_500"), heldout_cell(p)]) for p in ("raw", "hp")},
        **{f"hv_{p}": dict(user=USERS["b"], slug=f"sf3-heldout-variants-{p}", title=f"SF3 Heldout Variants {p.capitalize()}", gpu=False,
                           datasets=[DATASET], kernels=[f'{USERS["b"]}/sf3-cv5b'],
                           cells=[prep_cell("3_500"), heldout_cell(p, (("ASR (clean_rawdata),rASR,rASR-windowed,Adaptive ASR", "_variants"), ("E-ASR", "_easr")))])
           for p in ("raw", "hp")},
        "whr3c": dict(user=USERS["a"], slug="sf3-wholehead-r3c", title="SF3 Wholehead R3c", gpu=False, datasets=[DATASET],
                      kernels=[f'{USERS["a"]}/sf3-final-r3c'], cells=[prep_cell("3_500"), wholehead_cell("final")]),
        "ex3": dict(user=USERS["a"], slug="sf3-examples-r3c", title="SF3 Examples R3c", gpu=False, datasets=[DATASET],
                    kernels=[f'{USERS["a"]}/sf3-final-r3c'],
                    cells=[prep_cell("3_500"),
                           'import glob\n'
                           'src = sorted(glob.glob("/kaggle/input/**/final/gan3_snrbest.pt", recursive=True))[0].rsplit("/", 1)[0]; print("model", src)\n'
                           'run([sys.executable, "-u", "-W", "ignore", "examples_v3.py", "--prep", "/kaggle/tmp/prep", "--run", src,\n'
                           '     "--out", "/kaggle/working/examples.json"], "examples.log")\n']),
        "ec3": dict(user=USERS["a"], slug="sf3-eogcorr-r3c", title="SF3 Eogcorr R3c", gpu=False, datasets=[DATASET],
                    kernels=[f'{USERS["a"]}/sf3-final-r3c'],
                    cells=[prep_cell("3_500"),
                           'import glob\n'
                           'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-fuzzy", "mne", "mne-icalabel", "pysdkit==0.5.0"], check=True)\n'
                           'os.environ["OMP_NUM_THREADS"] = "1"\n'
                           'src = sorted(glob.glob("/kaggle/input/**/final/gan3_snrbest.pt", recursive=True))[0].rsplit("/", 1)[0]; print("model", src)\n'
                           'run([sys.executable, "-u", "-W", "ignore", "klados_eogcorr.py", "--prep", "/kaggle/tmp/prep", "--run", src,\n'
                           '     "--cnnlstm", "weights/cnnlstm2_fold0.pt", "--workers", str(os.cpu_count()),\n'
                           '     "--out", "/kaggle/working/klados_eogcorr.json"], "eogcorr.log")\n']),
        "base4": dict(user=USERS["c"], slug="sf3-baselines-v4", title="SF3 Baselines V4", gpu=False, datasets=[DATASET],
                      kernels=[], cells=[prep_cell("", no_vmd=True),
                                         'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-fuzzy", "mne", "mne-icalabel"], check=True)\n'
                                         'os.environ["OMP_NUM_THREADS"] = "1"\n'
                                         'run([sys.executable, "-u", "-W", "ignore", "baselines_v4.py", "--prep", "/kaggle/tmp/prep",\n'
                                         '     "--out", "/kaggle/working/baselines_out"], "baselines_v4.log")']),
        "v3r3b": dict(user=USERS["a"], slug="sf3-final-r3b", title="SF3 Final R3b", gpu=True, datasets=[DATASET],
                      kernels=[f'{USERS["a"]}/sf3-final-r2'],
                      cells=[prep_cell("3_500"), resume_cell("final", epochs=150, extra=("--multi_gpu", "--bk", "32", "--be", "24", "--br", "16"))]),
        "v3a": dict(user=USERS["a"], slug="sf3-train-a", title="SF3 Train A", gpu=True, datasets=[DATASET], kernels=[],
                    cells=[prep_cell("3_500"), v3_cell([("gan3", "4"), ("gan3_noeogpath", "0")])]),
        "pe_b": dict(user=USERS["b"], slug="sf1g-posteval-b", title="SF1G Posteval B", gpu=False, datasets=[DATASET],
                     kernels=[f'{USERS["b"]}/sf1g-train-main100', f'{USERS["b"]}/sf1g-train-b'],
                     cells=[prep_cell("3_500,3_2000"), pe_cell("gan2,cnnlstm2,gan2_k3a2000,gan2_nopair", base=True)]),
        "pe_c": dict(user=USERS["c"], slug="sf1g-posteval-c", title="SF1G Posteval C", gpu=False, datasets=[DATASET],
                     kernels=[f'{USERS["c"]}/sf1g-train-c', f'{USERS["c"]}/sf1g-sf21-gpu'],
                     cells=[prep_cell("3_500,3_2000"), pe_cell("mlp2,mlp2_k3a2000,gan2_noeog,sf21_k3a2000,sf21_k3a500")]),
        "sf21": dict(user=USERS["a"], slug="sf1g-sf21-cpu", title="SF1G SF21 CPU", gpu=False, **base,
                     cells=[prep_cell("3_500,3_2000"),
                            train_cell("sf21_k3a2000,sf21_k3a500").replace('"--arms"', '"--epochs", "25", "--arms"')]),
        "sf21g": dict(user=USERS["c"], slug="sf1g-sf21-gpu", title="SF1G SF21 GPU", gpu=True, **base,
                      cells=[prep_cell("3_500,3_2000"), train_cell("sf21_k3a2000,sf21_k3a500")]),
        "base": dict(user=USERS["a"], slug="sf1g-baselines", title="SF1G Baselines", gpu=False, **base,
                     cells=[prep_cell("", no_vmd=True),
                            'run([sys.executable, "-u", "-W", "ignore", "baselines_v1g.py", "--prep", "/kaggle/tmp/prep",\n'
                            '     "--out", "/kaggle/working"], "baselines.log")']),
    }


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
