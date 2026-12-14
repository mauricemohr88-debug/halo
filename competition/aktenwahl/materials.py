"""Verify the public data files before using them in a temporary workspace."""
import hashlib
import json
from pathlib import Path

REPO = "KIVater/aktenwahl-de"
FILES = json.loads(Path(__file__).with_name("materials.json").read_bytes())


def fetch(relative, target, dataset_root):
    digest = FILES[relative]
    if dataset_root is None:
        from huggingface_hub import hf_hub_download
        src = Path(hf_hub_download(REPO, relative, repo_type="dataset", token=False))
    else:
        src = dataset_root / relative
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Different dataset file: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        out.write(data)


def training_inputs(target, dataset_root):
    for name in FILES:
        if name.startswith("reproduction/training/"):
            fetch(name, target / name.removeprefix("reproduction/training/"), dataset_root)
