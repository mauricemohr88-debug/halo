"""Run the pinned evaluation, regenerate its inputs, or reproduce its secondary audit."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from materials import fetch, FILES

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset-root", type=Path, help="Local copy of the complete HF dataset")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--audit", action="store_true", help="Check all saved decisions and intervals")
    action.add_argument("--rebuild", action="store_true", help="Recreate the panel and verify both hashes")
    args, remaining = parser.parse_known_args()
    if (args.audit or args.rebuild) and remaining:
        parser.error("Use evaluation arguments only in evaluation mode")
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="aktenwahl-") as work:
        scratch = Path(work)
        if args.rebuild:
            import hashlib
            panel = scratch / "panel"
            shutil.copytree(ROOT / "panel", panel)
            fetch("reproduction/panel/families.psv", panel / "families.psv", args.dataset_root)
            subprocess.run([sys.executable, "-B", str(panel / "generate.py")], check=True)
            for name in ("prompts.jsonl", "key.jsonl"):
                if hashlib.sha256((panel / name).read_bytes()).hexdigest() != FILES["evaluation/" + name]:
                    raise ValueError("Regenerated data differ from the frozen files")
            print("Both generated files match the original evaluation panel.")
            return
        evaluation = scratch / "evaluation"
        shutil.copytree(ROOT / "evaluation", evaluation)
        for name in ("prompts.jsonl", "key.jsonl"):
            fetch("evaluation/" + name, evaluation / name, args.dataset_root)
        if args.audit:
            evidence = scratch / "evidence"
            shutil.copytree(ROOT / "evidence", evidence)
            fetch("reproduction/evidence/blind-values.jsonl", evidence / "blind-values.jsonl", args.dataset_root)
            script = evidence / "check.py"
        else:
            script = evaluation / "release_cli.py"
        subprocess.run([sys.executable, "-B", str(script), *remaining], check=True)


if __name__ == "__main__":
    main()
