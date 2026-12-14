"""Build the Super Frontal v4 prep notebooks (hashed source snapshot embedded).

  python build_kaggle_v4.py [--K 4 --alpha 2000]   -> kaggle/<stage>/{notebook.ipynb, kernel-metadata.json}
  kaggle-a kernels push -p kaggle/teacher      (A: needs the v3 OSF prep kernel output)
  kaggle-a kernels push -p kaggle/kladoscache  (A: needs the dataset)
  kaggle-b kernels push -p kaggle/autovmd      (B: needs the dataset shared with / visible to account B)

Stages (all CPU)
  teacher      EOG mode teacher targets + raw correlation tables + back-ASR cutoff  -> sf4-eog-teacher
  kladoscache  subject-grouped Klados folds + lateralised re-mix VMD caches         -> sf4-klados-cache
  autovmd      AutoVMD grid on OSF train participants, pre-registered rule          -> sf4-autovmd
"""

import argparse
import base64
import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "super_frontal_v3"
OLD = HERE.parent / "vmd_mode_gan_20261211"
ROOT = HERE.parents[1]
sys.path.insert(0, str(OLD))
from build_kaggle import EXTRACT, SETUP, notebook  # noqa: E402

USER_A, USER_B = "satyapaladugu", "satyapaladuguplus"
DATASET = f"{USER_A}/lateral-eye-complete-dataset"
OSF_KERNEL = f"{USER_A}/sf3-osf-prep"
KC_KERNEL = f"{USER_A}/sf4-klados-cache"
ET_KERNEL = f"{USER_A}/sf4-eog-teacher"
FIND = (
    'def find_dir(pattern):\n'
    '    hits = sorted(p.parent for p in Path("/kaggle/input").rglob(pattern))\n'
    '    assert hits, pattern + " not found under /kaggle/input"\n'
    '    return str(hits[0])\n'
    'cache, osf, et = find_dir("folds.json"), find_dir("split.json"), find_dir("eog_teacher.json")\n'
    'print(cache, osf, et)\n'
    'import torch; assert torch.cuda.device_count() >= 2, "expected T4 x2"')
TRAIN = ('run([sys.executable, "-u", "-W", "ignore", "student4_stage.py", "--cache", cache, "--osf", osf,\n'
         '     "--eog_teacher", et, "--out", "/kaggle/working/runs", "--gpus", "2", "--steps", "3000",\n'
         '     "--budget_hours", "10.5", "--queue", "{queue}"], "student4.log")')


def q(arms):
    return ",".join(f"{f}:{arm}:0" for arm in arms for f in range(5))
FILES = ["common4.py", "klados_folds.py", "autovmd_stage.py", "klados_cache_stage.py", "eog_teacher_stage.py",
         "osf_split.json", "student4_stage.py", "score_lib.py", "baselines_stage.py", "student_extra_stage.py"]
V3_FILES = ["common.py", "metrics.py", "teacher.py", "tv.py", "student_model.py", "student_data.py", "student_stage.py",
            "teacher_klados_stage.py", "teacher_osf_stage.py", "osf_prep_stage.py", "eval_inputs_stage.py"]
OLD_FILES = ["folds.py", "vmd_stage.py"]
SRC = ["__init__.py", "vmd.py", "data.py", "osf_reader.py", "paper_methods.py"]
PIP = ('subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pkgs}], check=True)\n'
       'print(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)')
DU = 'print(subprocess.run(["du", "-sh", "{d}"], capture_output=True, text=True).stdout)'


def stages(K, alpha):
    return {
        "teacher": dict(user=USER_A, slug="sf4-eog-teacher", title="SF4 EOG Teacher", datasets=[DATASET],
                        kernels=[OSF_KERNEL], cells=[
            PIP.format(pkgs='"meegkit==0.2.0"'),
            'prep = [p.parent for p in Path("/kaggle/input").rglob("split.json")]\n'
            'assert prep, "OSF prep output (split.json) not attached"\n'
            'prep = prep[0]; print("OSF prep", prep, len(list(prep.glob("osf_*.npz"))), "sessions")',
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "eog_teacher_stage.py", "--prep", str(prep),\n'
            '     "--out", "/kaggle/working/eog_teacher", "--workers", str(os.cpu_count())], "eog_teacher.log")\n'
            + DU.format(d="/kaggle/working/eog_teacher")]),
        "kladoscache": dict(user=USER_A, slug="sf4-klados-cache", title="SF4 Klados Cache", datasets=[DATASET],
                            kernels=[], cells=[
            EXTRACT + 'klados = extract("klados")',
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            f'run([sys.executable, "-u", "-W", "ignore", "klados_cache_stage.py", "--klados", str(klados),\n'
            f'     "--out", "/kaggle/working/klados_cache", "--K", "{K}", "--alpha", "{alpha}",\n'
            '     "--n_synth", "3000", "--workers", str(os.cpu_count())], "klados_cache.log")\n'
            + DU.format(d="/kaggle/working/klados_cache")]),
        "autovmd": dict(user=USER_B, slug="sf4-autovmd", title="SF4 AutoVMD", datasets=[DATASET], kernels=[], cells=[
            PIP.format(pkgs='"pymatreader"'),
            EXTRACT + 'osf = extract("Dataset1_OSF")',
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "autovmd_stage.py", "--osf", str(osf),\n'
            '     "--out", "/kaggle/working/autovmd", "--per_condition", "6", "--workers", str(os.cpu_count())],\n'
            '    "autovmd.log")']),
        "baselines": dict(user=USER_B, slug="sf4-baselines", title="SF4 Baselines", datasets=[DATASET], kernels=[], cells=[
            PIP.format(pkgs='"meegkit==0.2.0", "pymatreader", "PySDKit==0.5.0"'),
            EXTRACT + 'klados = extract("klados")\nosf = extract("Dataset1_OSF")',
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "baselines_stage.py", "--klados", str(klados), "--osf", str(osf),\n'
            '     "--out", "/kaggle/working/baselines", "--workers", str(os.cpu_count())], "baselines.log")']),
        "baselinesvme": dict(user=USER_B, slug="sf4-baselines-vme", title="SF4 Baselines VME", datasets=[DATASET], kernels=[], cells=[
            PIP.format(pkgs='"meegkit==0.2.0", "pymatreader", "PySDKit==0.5.0"'),
            EXTRACT + 'klados = extract("klados")\nosf = extract("Dataset1_OSF")',
            'os.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "baselines_stage.py", "--klados", str(klados), "--osf", str(osf),\n'
            '     "--out", "/kaggle/working/baselines", "--methods", "raw,vme_gmetv_front", "--workers", str(os.cpu_count())], "baselines.log")']),
        "trainmain": dict(user=USER_A, slug="sf4-train-main", title="SF4 Train Main", datasets=[], gpu=True,
                          kernels=[KC_KERNEL, OSF_KERNEL, ET_KERNEL], cells=[FIND, TRAIN.format(queue=q(("full", "no_teacher")))]),
        "studentextra": dict(user=USER_A, slug="sf4-student-extra", title="SF4 Student Extra", datasets=[],
                             kernels=[OSF_KERNEL, f"{USER_A}/sf4-train-main"], cells=[
            'osf = str(sorted(p.parent for p in Path("/kaggle/input").rglob("split.json") if any(p.parent.glob("osf_*.npz")))[0])\n'
            'runs = sorted({str(p.parent.parent) for p in Path("/kaggle/input").rglob("osf_real_test_outputs.npz")})\n'
            'print(osf, runs)\nos.environ["OMP_NUM_THREADS"] = "1"\n'
            'run([sys.executable, "-u", "-W", "ignore", "student_extra_stage.py", "--runs", *runs, "--osf", osf,\n'
            '     "--out", "/kaggle/working/student_extra", "--workers", str(os.cpu_count())], "student_extra.log")']),
        "trainablate": dict(user=USER_A, slug="sf4-train-ablate", title="SF4 Train Ablate", datasets=[], gpu=True,
                            kernels=[KC_KERNEL, OSF_KERNEL, ET_KERNEL], cells=[FIND, TRAIN.format(queue=q(("no_gan", "filterbank")))]),
    }



REPO = "https://github.com/saltypal/Lateral-eye-Artifact-removal.git"


def git_commit():
    """HEAD commit; refuses to build if the shipped files are dirty or HEAD is not on GitHub."""
    import subprocess
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    paths = ([str(HERE / f) for f in FILES] + [str(V3 / f) for f in V3_FILES] + [str(OLD / f) for f in OLD_FILES]
             + [str(ROOT / "src/eog_clean" / f) for f in SRC])
    dirty = run("status", "--porcelain", "--", *paths).stdout.strip()
    if dirty:
        raise SystemExit("commit these first:\n" + dirty)
    head = run("rev-parse", "HEAD").stdout.strip()
    if not run("branch", "-r", "--contains", head).stdout.strip():
        raise SystemExit(f"push {head[:8]} to GitHub first")
    return head


def git_setup(commit, build):
    """Notebook cell: clone the repo at `commit` and lay the files out flat in /kaggle/working/code."""
    rel = lambda base: str(base.relative_to(ROOT))  # noqa: E731
    layout = ([(f"{rel(HERE)}/{f}", f) for f in FILES] + [(f"{rel(V3)}/{f}", f) for f in V3_FILES]
              + [(f"{rel(OLD)}/{f}", f) for f in OLD_FILES] + [(f"src/eog_clean/{f}", f"src/eog_clean/{f}") for f in SRC])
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

def source_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(HERE / f, f)
        for f in V3_FILES:
            z.write(V3 / f, f)
        for f in OLD_FILES:
            z.write(OLD / f, f)
        for f in SRC:
            z.write(ROOT / "src/eog_clean" / f, f"src/eog_clean/{f}")
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--alpha", type=int, default=2000)
    a = p.parse_args()
    commit = git_commit()
    build = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    setup = git_setup(commit, build)
    sha = commit
    receipt = dict(build=build, git_commit=sha, K=a.K, alpha=a.alpha, stages={},
                   files=FILES + V3_FILES + OLD_FILES + [f"src/eog_clean/{f}" for f in SRC])
    for stage, spec in stages(a.K, a.alpha).items():
        d = HERE / "kaggle" / stage
        d.mkdir(parents=True, exist_ok=True)
        (d / "notebook.ipynb").write_text(json.dumps(notebook([setup] + spec["cells"]), indent=1))
        meta = dict(id=f"{spec['user']}/{spec['slug']}", title=spec["title"], code_file="notebook.ipynb",
                    language="python", kernel_type="notebook", is_private=True, enable_gpu=spec.get("gpu", False),
                    enable_internet=True, dataset_sources=spec["datasets"], kernel_sources=spec["kernels"],
                    competition_sources=[])
        if spec.get("gpu"):
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        receipt["stages"][stage] = meta
    (HERE / "kaggle" / "build.json").write_text(json.dumps(receipt, indent=1))
    print("built", build, sha)


if __name__ == "__main__":
    main()
