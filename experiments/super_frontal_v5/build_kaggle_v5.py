"""Build the Super Frontal v5 Kaggle notebooks (code cloned from a pushed git commit).

  python build_kaggle_v5.py          -> kaggle/<stage>/{notebook.ipynb, kernel-metadata.json}
  KAGGLE_API_TOKEN=... kaggle kernels push -p kaggle/prep

Stages
  prep   (A CPU)  per-recording EEG-estimated EOG, VMD of it, asrpy score  -> sf5-prep
  train  (A GPU)  Super Frontal GAN (option B), X1 runs                     -> sf5-train
  oracle (A CPU)  diagnostic: trained G fed the REAL EOG + EOG regression    -> sf5-oracle
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "vmd_mode_gan_20261211"))
from build_kaggle import EXTRACT, SETUP, notebook  # noqa: E402

USER_A, USER_B, USER_C = "satyapaladugu", "satyapaladuguplus", "padmajapaladugu"
V3 = HERE.parent / "super_frontal_v3"
DATASET = f"{USER_A}/lateral-eye-complete-dataset"
OSF_KERNEL = f"{USER_A}/sf3-osf-prep"
PREP_KERNEL = f"{USER_A}/sf5-prep"
TRAIN_KERNEL = f"{USER_A}/sf5-train"
REPO = "https://github.com/saltypal/Lateral-eye-Artifact-removal.git"
FILES = ["sf_linear.py", "sf5_prep_stage.py", "sf5_train_stage.py", "klados_folds.py", "osf_raw_prep.py", "sf5_oracle_eval.py", "open_models_probe.py",
         "asrpy/__init__.py", "asrpy/asr.py", "asrpy/asr_utils.py"]
EXTRA = [(V3 / "osf_prep_stage.py", "osf_prep_stage.py"), (V3 / "common.py", "common.py")]
SRC = ["__init__.py", "vmd.py", "data.py", "osf_reader.py"]
FIND = ('def find_dir(pattern, must=None):\n'
        '    hits = sorted(p.parent for p in Path("/kaggle/input").rglob(pattern)\n'
        '                  if must is None or any(p.parent.glob(must)))\n'
        '    assert hits, pattern + " not found under /kaggle/input"\n'
        '    return str(hits[0])\n')


def git_commit():
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    paths = ([str(HERE / f) for f in FILES if (HERE / f).exists()] + [str(ROOT / "src/eog_clean" / f) for f in SRC]
             + [str(src) for src, _ in EXTRA])
    dirty = run("status", "--porcelain", "--", *paths).stdout.strip()
    if dirty:
        raise SystemExit("commit these first:\n" + dirty)
    head = run("rev-parse", "HEAD").stdout.strip()
    if not run("branch", "-r", "--contains", head).stdout.strip():
        raise SystemExit(f"push {head[:8]} to GitHub first")
    return head


def git_setup(commit, build):
    rel = str(HERE.relative_to(ROOT))
    layout = ([(f"{rel}/{f}", f) for f in FILES if (HERE / f).exists()]
              + [(f"src/eog_clean/{f}", f"src/eog_clean/{f}") for f in SRC]
              + [(str(src.relative_to(ROOT)), dst) for src, dst in EXTRA])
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


def train_cell(prep, configs, budget=2.5):
    """configs: list of (seed, tag, extra args). One sf5_train_stage call per config, sequential."""
    lines = ['import torch\nng = str(max(1, torch.cuda.device_count()))']
    for seed, tag, extra in configs:
        args = ", ".join(f'"{x}"' for x in extra + ["--seed", str(seed), "--tag", tag, "--budget_hours", str(budget)])
        lines.append(f'run([sys.executable, "-u", "-W", "ignore", "sf5_train_stage.py", "--prep", {prep}, "--out", "/kaggle/working/runs",\n'
                     f'     "--gpus", ng, "--queue", "0,1,2,3,4", {args}], "sf5_train{tag}_s{seed}.log")')
    return "\n".join(lines)


GAN = ([], "")
GAN_ADV2 = (["--adv", "0.2"], "_adv2")
NOGAN = (["--adv", "0", "--w_dom", "0"], "_nogan")
DANN = (["--adv", "0"], "_dann")
STRICT = (["--adv", "0", "--w_dom", "0", "--osf_gan", "0", "--val_osf", "0"], "_strict")
SEEDS = (0, 1)


def stages():
    return {
        "prep": dict(slug="sf5-prep", title="SF5 Prep", datasets=[DATASET], kernels=[OSF_KERNEL], cells=[
            EXTRACT + 'klados = extract("klados")', FIND,
            'osf = find_dir("split.json", must="osf_*.npz")\nos.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "sf5_prep_stage.py", "--klados", str(klados), "--osf", osf,\n'
            '     "--out", "/kaggle/working/sf5_prep", "--workers", str(os.cpu_count())], "sf5_prep.log")']),
        "train": dict(slug="sf5-train", title="SF5 Train", datasets=[], kernels=[PREP_KERNEL], gpu=True, cells=[
            FIND, 'prep = find_dir("sf5_prep.json")',
            train_cell("prep", [(sd, t, x) for x, t in (GAN, GAN_ADV2) for sd in SEEDS])]),
        "oracle": dict(slug="sf5-oracle-eog", title="SF5 Oracle EOG", datasets=[], kernels=[PREP_KERNEL, TRAIN_KERNEL], cells=[
            FIND, 'prep = find_dir("sf5_prep.json")\n'
            'run([sys.executable, "-u", "-W", "ignore", "sf5_oracle_eval.py", "open_models_probe.py", "--prep", prep, "--runs", "/kaggle/input",\n'
            '     "--out", "/kaggle/working", "--workers", str(os.cpu_count())], "sf5_oracle.log")']),
        "probe": dict(user=USER_C, slug="sf5-open-models-probe", title="SF5 Open Models Probe", datasets=[], kernels=[], cells=[
            'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)\n'
            'run([sys.executable, "-u", "-W", "ignore", "open_models_probe.py", "--out", "/kaggle/working",\n'
            '     "--src", "/kaggle/tmp/open_src"], "open_models_probe.log")']),
        "trainc": dict(user=USER_C, slug="sf5-train-c", title="SF5 Train C", datasets=[DATASET], kernels=[], gpu=True, cells=[
            EXTRACT + 'klados = extract("klados")\nosf_raw = extract("Dataset1_OSF")',
            'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymatreader"], check=True)\n'
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "osf_raw_prep.py", "--osf", str(osf_raw), "--out", "/kaggle/tmp/osf_prep",\n'
            '     "--workers", str(os.cpu_count())], "osf_raw_prep.log")\n'
            'run([sys.executable, "-u", "-W", "ignore", "sf5_prep_stage.py", "--klados", str(klados), "--osf", "/kaggle/tmp/osf_prep",\n'
            '     "--out", "/kaggle/tmp/sf5_prep", "--workers", str(os.cpu_count())], "sf5_prep.log")',
            'import shutil\nshutil.copy("/kaggle/tmp/sf5_prep/sf5_prep.json", "/kaggle/working/sf5_prep_c.json")',
            train_cell('"/kaggle/tmp/sf5_prep"', [(sd, NOGAN[1], NOGAN[0]) for sd in SEEDS])]),
        "trainb": dict(user=USER_B, slug="sf5-train-b", title="SF5 Train B", datasets=[DATASET], kernels=[], gpu=True, cells=[
            EXTRACT + 'klados = extract("klados")\nosf_raw = extract("Dataset1_OSF")',
            'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymatreader"], check=True)\n'
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "osf_raw_prep.py", "--osf", str(osf_raw), "--out", "/kaggle/tmp/osf_prep",\n'
            '     "--workers", str(os.cpu_count())], "osf_raw_prep.log")\n'
            'run([sys.executable, "-u", "-W", "ignore", "sf5_prep_stage.py", "--klados", str(klados), "--osf", "/kaggle/tmp/osf_prep",\n'
            '     "--out", "/kaggle/tmp/sf5_prep", "--workers", str(os.cpu_count())], "sf5_prep.log")',
            'import shutil\nshutil.copy("/kaggle/tmp/sf5_prep/sf5_prep.json", "/kaggle/working/sf5_prep_b.json")',
            train_cell('"/kaggle/tmp/sf5_prep"', [(sd, t, x) for x, t in (DANN, STRICT) for sd in SEEDS])]),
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
        meta = dict(id=f"{spec.get('user', USER_A)}/{spec['slug']}", title=spec["title"], code_file="notebook.ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=spec.get("gpu", False), enable_internet=True,
                    dataset_sources=spec["datasets"], kernel_sources=spec["kernels"], competition_sources=[])
        if spec.get("gpu"):
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        receipt["stages"][stage] = meta
    (HERE / "kaggle" / "build.json").write_text(json.dumps(receipt, indent=1))
    print("built", build, commit)


if __name__ == "__main__":
    main()
