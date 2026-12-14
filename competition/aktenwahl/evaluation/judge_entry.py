"""Reproduce the three-arm measurement with one unmodified model load on one H200."""
import argparse
import json
import os
import time
from pathlib import Path

import evaluate_records as judge


def generate(prompts, paths, template, seeds):
    """Emit complete, ordered batches. No answer key is accepted by this code path."""
    from huggingface_hub import snapshot_download
    from vllm.lora.request import LoRARequest

    model = Path(snapshot_download(judge.MODEL, revision=judge.REVISION, ignore_patterns=["*/*"], token=False))
    if model.name != judge.REVISION or judge.digest(model / "tokenizer.json") != judge.TOKENIZER_HASH:
        raise ValueError("Wrong tokenizer or model revision")
    if judge.digest(template) != judge.TEMPLATE_HASH:
        raise ValueError("Different chat template")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    engine = judge.LocalVLLM(model, paths.get("old42"), template, max_model_len=6144,
                             max_adapter_rank=8, gpu_memory_utilization=.90, enable_lora_backend=True)
    requests = {}
    if "old42" in paths:
        requests["old42"] = engine.lora_request
    if "old137" in paths:
        requests["old137"] = LoRARequest("old137", 2, str(paths["old137"]))
    requests["base"] = None
    for arm, request in requests.items():
        engine.lora_request = request
        for seed in seeds:
            yield arm, seed, judge.run_model(engine, prompts, (seed,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-42", type=Path)
    parser.add_argument("--adapter-137", type=Path)
    parser.add_argument("--seed", type=int, choices=judge.SEEDS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1",
                      DO_NOT_TRACK="1", WANDB_MODE="disabled")
    start = time.monotonic()
    seeds = judge.SEEDS if args.seed is None else (args.seed,)
    prompts = judge.read_rows(args.data / "prompts.jsonl")
    paths = {}
    for name, folder in (("old42", args.adapter_42), ("old137", args.adapter_137)):
        if folder is not None:
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            paths[name] = judge.adapter_path(str(folder), None)
    batches = {name: [] for name in (*paths, "base")}
    for arm, seed, rows in generate(prompts, paths, Path(__file__).with_name("records-harmony.jinja"), seeds):
        batches[arm].extend(rows)
        print(arm, seed, len(rows), flush=True)
    keys = judge.read_rows(args.data / "key.jsonl")
    report = {name: judge.summarize(rows, keys, seeds) for name, rows in batches.items()}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"report": report, "predictions": batches, "seconds": time.monotonic() - start}, file, ensure_ascii=False)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
