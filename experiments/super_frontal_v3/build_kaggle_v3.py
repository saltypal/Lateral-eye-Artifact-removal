"""Build the Super Frontal v3 Kaggle notebooks (account A) with an embedded, hashed source snapshot.

  python build_kaggle_v3.py      -> kaggle/<stage>/{notebook.ipynb, kernel-metadata.json}
  kaggle-a kernels push -p kaggle/<stage>

Stages (CPU)
  osfprep   E2: OSF 19-channel contract, VMD of every trial, OSF-SemiSim, participant split
  teacher   E3: regional VMD-ASR teacher development on Klados + teacher streams per fold
            (needs the existing VMD caches: kernel satyapaladugu/vmd-mode-gan-vmd-stage)
  teacherosf E3: the same on real OSF + OSF-SemiSim, H1 test, OSF teacher streams
            (needs the osfprep output)
Reuses SETUP / EXTRACT / notebook() from ../vmd_mode_gan_20261211/build_kaggle.py.
"""

import base64
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import common  # noqa: F401  (adds ../vmd_mode_gan_20261211 to sys.path)
from build_kaggle import EXTRACT, SETUP, notebook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "vmd_mode_gan_20261211"
USER = "satyapaladugu"
DATASET = f"{USER}/lateral-eye-complete-dataset"
VMD_KERNEL = f"{USER}/vmd-mode-gan-vmd-stage"
OSF_KERNEL = f"{USER}/sf3-osf-prep"
TK_KERNEL = f"{USER}/sf3-teacher-klados"
TO_KERNEL = f"{USER}/sf3-teacher-osf"
EV_KERNEL = f"{USER}/sf3-eval-inputs"
FIND = (
    'def find_dir(pattern):\n'
    '    hits = sorted(p.parent for p in Path("/kaggle/input").rglob(pattern))\n'
    '    assert hits, pattern + " not found under /kaggle/input"\n'
    '    return str(hits[0])\n'
    'cache, teach = find_dir("fold0.npz"), find_dir("teacher_fold0.npz")\n'
    'osf, osft = find_dir("split.json"), find_dir("e3_osf.json")\n'
    'print(cache, teach, osf, osft)\n')
FILES = ["common.py", "tv.py", "teacher.py", "metrics.py", "teacher_klados_stage.py", "osf_prep_stage.py",
         "teacher_osf_stage.py", "eval_inputs_stage.py", "student_model.py", "student_data.py",
         "student_stage.py"]
OLD_FILES = ["folds.py", "vmd_stage.py"]
SRC = ["__init__.py", "vmd.py", "data.py", "osf_reader.py"]
PIP = ('subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pkgs}], check=True)\n'
       'print(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)')

STAGES = {
    "osfprep": dict(slug="sf3-osf-prep", title="SF3 OSF Prep", kernels=[], cells=[
        PIP.format(pkgs='"pymatreader"'),
        EXTRACT + 'osf = extract("Dataset1_OSF")',
        'os.environ["OMP_NUM_THREADS"] = "1"\n'
        'run([sys.executable, "-u", "-W", "ignore", "osf_prep_stage.py", "--osf", str(osf),\n'
        '     "--out", "/kaggle/working/osf_prep", "--workers", str(os.cpu_count())], "osf_prep.log")\n'
        'print(subprocess.run(["du", "-sh", "/kaggle/working/osf_prep"], capture_output=True, text=True).stdout)',
    ]),
    "teacher": dict(slug="sf3-teacher-klados", title="SF3 Teacher Klados", kernels=[VMD_KERNEL], cells=[
        PIP.format(pkgs='"meegkit==0.2.0"'),
        EXTRACT + 'klados = extract("klados")\n'
        'cache = [p.parent for p in Path("/kaggle/input").rglob("fold0.npz")]\n'
        'assert cache, "VMD stage output (fold0.npz) not attached"\n'
        'cache = cache[0]; print("VMD cache", cache, sorted(p.name for p in cache.iterdir()))',
        'os.environ["OMP_NUM_THREADS"] = "1"\n'
        'run([sys.executable, "-u", "-W", "ignore", "teacher_klados_stage.py", "--klados", str(klados),\n'
        '     "--cache", str(cache), "--out", "/kaggle/working/teacher", "--workers", str(os.cpu_count())],\n'
        '    "teacher_klados.log")\n'
        'print(subprocess.run(["du", "-sh", "/kaggle/working/teacher"], capture_output=True, text=True).stdout)',
    ]),
    "teacherosf": dict(slug="sf3-teacher-osf", title="SF3 Teacher OSF", kernels=[OSF_KERNEL], cells=[
        PIP.format(pkgs='"meegkit==0.2.0"'),
        'prep = [p.parent for p in Path("/kaggle/input").rglob("split.json")]\n'
        'assert prep, "OSF prep output (split.json) not attached"\n'
        'prep = prep[0]; print("OSF prep", prep, len(list(prep.glob("osf_*.npz"))), "sessions")',
        'os.environ["OMP_NUM_THREADS"] = "1"\n'
        'run([sys.executable, "-u", "-W", "ignore", "teacher_osf_stage.py", "--prep", str(prep),\n'
        '     "--out", "/kaggle/working/teacher_osf", "--workers", str(os.cpu_count())], "teacher_osf.log")\n'
        'print(subprocess.run(["du", "-sh", "/kaggle/working/teacher_osf"], capture_output=True, text=True).stdout)',
    ]),
    "evalinputs": dict(slug="sf3-eval-inputs", title="SF3 Eval Inputs", gpu=False,
                       kernels=[VMD_KERNEL, TK_KERNEL, OSF_KERNEL, TO_KERNEL], cells=[
        PIP.format(pkgs='"meegkit==0.2.0"'),
        EXTRACT + 'klados = extract("klados")\n' + FIND,
        'os.environ["OMP_NUM_THREADS"] = "1"\n'
        'run([sys.executable, "-u", "-W", "ignore", "eval_inputs_stage.py", "--klados", str(klados), "--cache", cache,\n'
        '     "--teacher", teach, "--osf", osf, "--osf_teacher", osft, "--out", "/kaggle/working/eval_inputs",\n'
        '     "--workers", str(os.cpu_count())], "eval_inputs.log")',
    ]),
    "student": dict(slug="sf3-student-gan", title="SF3 Student GAN", gpu=True,
                    kernels=[VMD_KERNEL, TK_KERNEL, OSF_KERNEL, TO_KERNEL, EV_KERNEL], cells=[
        FIND + 'evd = find_dir("eval_klados_fold0.npz")\n'
        'import torch; assert torch.cuda.device_count() >= 2, "expected T4 x2 for DataParallel"',
        'run([sys.executable, "-u", "-W", "ignore", "student_stage.py", "--cache", cache, "--teacher", teach,\n'
        '     "--osf", osf, "--osf_teacher", osft, "--eval", evd, "--out", "/kaggle/working/student_runs",\n'
        '     "--steps", "6000", "--budget_hours", "11"], "student.log")',
    ]),
}


def source_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(HERE / f, f)
        for f in OLD_FILES:
            z.write(OLD / f, f)
        for f in SRC:
            z.write(ROOT / "src/eog_clean" / f, f"src/eog_clean/{f}")
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def main():
    data, sha = source_zip()
    build = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    setup = SETUP.replace("__SHA__", sha).replace("__BUILD__", build).replace(
        "__ZIP__", base64.b64encode(data).decode())
    receipt = dict(build=build, source_sha256=sha,
                   files=FILES + OLD_FILES + [f"src/eog_clean/{f}" for f in SRC], stages={})
    for stage, spec in STAGES.items():
        d = HERE / "kaggle" / stage
        d.mkdir(parents=True, exist_ok=True)
        (d / "notebook.ipynb").write_text(json.dumps(notebook([setup] + spec["cells"]), indent=1))
        meta = dict(id=f"{USER}/{spec['slug']}", title=spec["title"], code_file="notebook.ipynb",
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=spec.get("gpu", False), enable_internet=True,
                    dataset_sources=[DATASET], kernel_sources=spec["kernels"], competition_sources=[])
        if spec.get("gpu"):
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        receipt["stages"][stage] = meta
    (HERE / "kaggle" / "build.json").write_text(json.dumps(receipt, indent=1))
    print("built", build, sha)


if __name__ == "__main__":
    main()
