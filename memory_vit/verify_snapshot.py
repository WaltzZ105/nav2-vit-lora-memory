"""Verify the existing local HF snapshot against the NAV2 release ledger."""
import argparse
import gzip
import json
from pathlib import Path

from common import safe_path, sha256

RELEASE = "route_semantic_fix_29_06db8fde42"
TRAIN_SAMPLES = 9_076_146
TRAIN_EPISODES = 30_752


def verify_snapshot(root):
    receipt = json.loads((root / "UPLOAD_COMPLETE.json").read_text())
    if (receipt["release"], receipt["samples"], receipt["episodes"]) != (
        RELEASE, TRAIN_SAMPLES, TRAIN_EPISODES
    ):
        raise ValueError("The Hugging Face snapshot has an unexpected completion receipt")
    ledger = root / "CHECKSUMS.jsonl.gz"
    with gzip.open(ledger, "rt", encoding="utf-8") as stream:
        entries = {row["path"]: row for row in map(json.loads, stream)}
    if len(entries) + 1 != receipt["files"]:
        raise ValueError("The snapshot inventory has an unexpected file count")
    if sum(name.startswith("shards/") and name.endswith(".tar") for name in entries) != 20_840:
        raise ValueError("The snapshot inventory has an unexpected shard count")
    for name, entry in entries.items():
        path = safe_path(root, name)
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete released file: {name}")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    release = json.loads((root / "dataset_release.json").read_text())
    if (release["version"], release["train_samples"], release["train_episodes"]) != (
        RELEASE, TRAIN_SAMPLES, TRAIN_EPISODES
    ) or not release["complete"]:
        raise ValueError("Unexpected dataset release")
    sources = release["train_sources"]
    if len(sources) != 12 or sum(source["count"] for source in sources) != TRAIN_SAMPLES:
        raise ValueError("Unexpected manifest coverage")
    for source in sources:
        if source["sha256"] != entries[source["manifest"]]["sha256"]:
            raise ValueError(f"Manifest checksum is inconsistent: {source['manifest']}")
        if source["offsets"] not in entries:
            raise ValueError(f"Manifest byte offsets are missing: {source['offsets']}")
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    verify_snapshot(args.root.resolve(strict=True))
    print("SNAPSHOT_SHA256_VERIFIED")
