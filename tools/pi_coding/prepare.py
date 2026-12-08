"""Extract coding prompts from the pinned SWE-smith trajectory shard and fetch faulty trees."""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

DATASET = "SWE-bench/SWE-smith-trajectories"
REVISION = "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"
SHARD = "data/tool-00000-of-00008.parquet"
MANIFEST = Path(__file__).resolve().parents[2] / "benchmarks/pi-coding-tasks.json"
# First two distinct tasks per project in shard order.
PROJECTS = {
    "luozhouyang__python-string-similarity": "strsimpy",
    "vi3k6i5__flashtext": "flashtext",
    "matthewwithanm__python-markdownify": "markdownify",
    "dbader__schedule": "schedule",
}


def download(url, destination):
    part = destination.with_suffix(".part")
    with urlopen(url, timeout=180) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out)
    part.replace(destination)


def create_manifest(cache):
    import pyarrow.parquet as pq

    shard = cache / Path(SHARD).name
    if not shard.exists():
        download(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SHARD}", shard)
    cases = []
    counts = dict.fromkeys(PROJECTS, 0)
    seen = set()
    columns = ["messages", "instance_id", "traj_id"]
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=columns):
        for row in batch.to_pylist():
            instance = row["instance_id"]
            project, base, _ = instance.split(".", 2)
            if project not in PROJECTS or instance in seen:
                continue
            package = PROJECTS[project]
            if counts[project] == 2:
                continue
            user = next(m for m in json.loads(row["messages"]) if m["role"] == "user")
            issue = re.search(
                r"<pr_description>\s*(.+?)\s*</pr_description>",
                user["content"][0]["text"],
                re.DOTALL,
            )
            if not issue:
                continue
            repo = f"swesmith/{project}.{base}"
            with urlopen(
                f"https://api.github.com/repos/{repo}/branches/{instance}", timeout=30
            ) as f:
                revision = json.load(f)["commit"]["sha"]
            counts[project] += 1
            seen.add(instance)
            cases.append(
                {
                    "id": f"{package}-{counts[project]}",
                    "instance_id": instance,
                    "trajectory_id": row["traj_id"],
                    "repo": repo,
                    "commit": revision,
                    "package": package,
                    "issue": issue[1],
                }
            )
        if all(n == 2 for n in counts.values()):
            break
    if len(cases) != 2 * len(PROJECTS):
        raise ValueError("The source shard did not contain the entire workload")
    with shard.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "shard": SHARD,
        "shard_sha256": checksum,
        "tasks": cases,
    }


def fetch_tree(cache, target, repo, revision):
    if target.exists():
        return
    archive = cache / (revision + ".tar.gz")
    if not archive.exists():
        download(f"https://codeload.github.com/{repo}/tar.gz/{revision}", archive)
    # GitHub archives have one top-level directory and do not include git history.
    staging = cache / "unpacked"
    with tarfile.open(archive) as tar:
        root = Path(tar.getmembers()[0].name)
        tar.extractall(staging, filter="data")
    target.parent.mkdir(exist_ok=True)
    (staging / root).rename(target)


def fetch_trees(manifest, cache):
    for task in manifest["tasks"]:
        fetch_tree(cache, cache / "trees" / task["id"], task["repo"], task["commit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--extract-manifest", action="store_true", help="requires pyarrow")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.extract_manifest:
        manifest = create_manifest(args.cache)
        args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    else:
        manifest = json.loads(args.manifest.read_text())
    fetch_trees(manifest, args.cache)
