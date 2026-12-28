"""Colab CLI entry point. Run only in an isolated A100 High-RAM session."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

root = Path("/content/qpipe")
root.mkdir(exist_ok=True)
archive = next(p for p in (Path("/content/qpipe.tar.gz"), Path("/qpipe.tar.gz")) if p.is_file())
os.chdir(root)
subprocess.run(["tar", "-xzf", str(archive)], check=True)
hw = dict(name=torch.cuda.get_device_name(0),
          gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
          torch=str(torch.__version__),
          disk_gib=shutil.disk_usage(root).free / 2**30,
          smi=subprocess.check_output(
              ["nvidia-smi", "--query-gpu=name,memory.total,power.limit,driver_version",
               "--format=csv"], text=True),
          nvcc=subprocess.check_output(["nvcc", "--version"], text=True))
print(hw, flush=True)
assert "A100" in hw["name"] and hw["gib"] >= 75
assert hw["disk_gib"] > 70
results = root / "results"
results.mkdir(exist_ok=True)
(results / "hardware.json").write_text(json.dumps(hw, indent=2))
commit = Path("commit.txt").read_text().strip()
revision = "59d61f3ce65a6d9863b86d2e96597125219dc754"


def fetch():
    env = dict(os.environ, HF_HUB_DOWNLOAD_TIMEOUT="180", HF_XET_HIGH_PERFORMANCE="1")
    script = ("from huggingface_hub import snapshot_download; "
              f"snapshot_download('Qwen/Qwen3.5-35B-A3B', revision='{revision}', "
              "local_dir='model', allow_patterns=['*.safetensors','*.json'], max_workers=6)")
    subprocess.run([sys.executable, "-u", "-c", script], env=env, check=True, timeout=1800)


try:
    with ThreadPoolExecutor(max_workers=1) as pool:
        downloading = pool.submit(fetch)
        subprocess.run(["make", "-j4", "ARCH=80", "qwen35"], check=True, timeout=1200)
        downloading.result()
    subprocess.run(["./qwen35", "--model", "model", "--inspect"], check=True)
    subprocess.run([sys.executable, "-u", "bench.py", "--commit", commit],
                   check=True, timeout=3600)
    subprocess.run([sys.executable, "summarize.py", "results"], check=True)
finally:
    with tarfile.open(archive.with_name("qpipe-results.tar.gz"), "w:gz") as tar:
        tar.add(results, arcname="results")
