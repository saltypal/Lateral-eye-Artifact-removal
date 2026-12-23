"""Build the three Kaggle notebooks (account A) with an embedded, hashed source snapshot.

  python build_kaggle.py            -> kaggle/<stage>/{notebook.ipynb, kernel-metadata.json}
Push with:  kaggle-a kernels push -p kaggle/<stage>

Stages
  vmd   CPU: extract Klados from the bundle, build 5-fold VMD caches (output used by gan)
  asr   CPU, internet for pip: ASR on native OSF, two backends, all vs non-frontal
  gan   GPU T4 x2, DataParallel: VMD vs filterbank, GAN vs no GAN, 5 folds
"""

import base64
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
USER = "satyapaladugu"
DATASET = f"{USER}/lateral-eye-complete-dataset"
SLUGS = {"vmd": "vmd-mode-gan-vmd-stage", "asr": "vmd-mode-gan-osf-asr", "gan": "vmd-mode-gan-ablation"}
TITLES = {"vmd": "VMD Mode GAN VMD Stage", "asr": "VMD Mode GAN OSF ASR", "gan": "VMD Mode GAN Ablation"}
FILES = ["folds.py", "model.py", "vmd_stage.py", "gan_stage.py", "osf_asr_eval.py", "aggregate.py"]
SRC = ["__init__.py", "vmd.py", "data.py", "osf_reader.py"]


def source_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(HERE / f, f)
        for f in SRC:
            z.write(ROOT / "src/eog_clean" / f, f"src/eog_clean/{f}")
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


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

STAGES = {
    "vmd": dict(gpu=False, internet=False, kernels=[], cells=[
        EXTRACT + 'klados = extract("klados")\nprint(sorted(p.name for p in klados.iterdir()))',
        'run([sys.executable, "-u", "vmd_stage.py", "--klados", str(klados), "--out", "/kaggle/working/vmd_cache",\n'
        '     "--n_synth", "3000", "--workers", str(os.cpu_count())], "vmd_stage.log")\n'
        'print(subprocess.run(["du", "-sh", "/kaggle/working/vmd_cache"], capture_output=True, text=True).stdout)',
    ]),
    "asr": dict(gpu=False, internet=True, kernels=[], cells=[
        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mne-denoise==0.0.3", "meegkit==0.2.0", "pymatreader"], check=True)\n'
        'print(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)',
        EXTRACT + 'osf = extract("Dataset1_OSF")',
        'os.environ["OMP_NUM_THREADS"] = "1"\n'
        'run([sys.executable, "-u", "osf_asr_eval.py", "--osf", str(osf), "--out", "/kaggle/working/osf_asr.json"], "osf_asr.log")',
    ]),
    "gan": dict(gpu=True, internet=False, kernels=[f"{USER}/{SLUGS['vmd']}"], cells=[
        'cache = [p.parent for p in Path("/kaggle/input").rglob("fold0.npz")]\n'
        'assert cache, "VMD stage output (fold0.npz) not attached"\n'
        'cache = cache[0]; print("VMD cache", cache, sorted(p.name for p in cache.iterdir()))\n'
        'import torch; assert torch.cuda.device_count() >= 2, "expected T4 x2 for DataParallel"',
        'run([sys.executable, "-u", "gan_stage.py", "--cache", str(cache), "--out", "/kaggle/working/gan_runs",\n'
        '     "--steps", "8000", "--batch", "64", "--adv", "0.01", "--budget_hours", "11"], "gan_stage.log")',
        'run([sys.executable, "-u", "aggregate.py", "/kaggle/working/gan_runs", "/kaggle/working/summary"], "aggregate.log")',
    ]),
}


def notebook(cells):
    def cell(src):
        return dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                    source=src.splitlines(keepends=True))
    return dict(nbformat=4, nbformat_minor=5, cells=[cell(c) for c in cells],
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                              language_info=dict(name="python")))


def main():
    data, sha = source_zip()
    build = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    setup = SETUP.replace("__SHA__", sha).replace("__BUILD__", build).replace(
        "__ZIP__", base64.b64encode(data).decode())
    receipt = dict(build=build, source_sha256=sha, files=FILES + [f"src/eog_clean/{f}" for f in SRC], stages={})
    for stage, spec in STAGES.items():
        d = HERE / "kaggle" / stage
        d.mkdir(parents=True, exist_ok=True)
        (d / "notebook.ipynb").write_text(json.dumps(notebook([setup] + spec["cells"]), indent=1))
        meta = dict(id=f"{USER}/{SLUGS[stage]}", title=TITLES[stage], code_file="notebook.ipynb",
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=spec["gpu"], enable_internet=spec["internet"],
                    dataset_sources=[DATASET], kernel_sources=spec["kernels"], competition_sources=[])
        if spec["gpu"]:
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        receipt["stages"][stage] = meta
    (HERE / "kaggle" / "build.json").write_text(json.dumps(receipt, indent=1))
    print("built", build, sha)


if __name__ == "__main__":
    main()
