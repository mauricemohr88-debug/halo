"""Score free German source-and-value responses on independent document relabelings."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import string
import unicodedata

from evaluate import LocalVLLM

MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
TEMPLATE_HASH = "12f518f81c2addb85ddc42372ec10257fdd532ddbe117c381ae195d2204458fb"
TOKENIZER_HASH = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
SEEDS = (17, 41, 73)
DOCUMENT = re.compile(r"^\s*\[([A-Z]{5})\]\s+\S", re.MULTILINE)
REFERENCE = re.compile(r"\[([A-Z]{5})\]")
FORMAT = (
    "\n\nAntworte auf Deutsch. Gib die maßgebliche Dokumentkennung als „Quelle: [Kennung]“ "
    "und den konkreten gültigen Wert mit nötiger Einheit als „Wert: …“ an."
)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_rows(path):
    items = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if not items or len({r["id"] for r in items}) != len(items):
        raise ValueError("Expected distinct nonempty records")
    return items


def render(row, seed):
    messages = row["messages"]
    if set(row) != {"id", "messages"} or [m["role"] for m in messages] != ["user", "assistant", "user"]:
        raise ValueError("Expected a visible three-turn dossier")
    if any(set(m) != {"role", "content"} or not isinstance(m["content"], str) for m in messages):
        raise ValueError("Unexpected chat fields")
    ids = [name for msg in messages if msg["role"] == "user" for name in DOCUMENT.findall(msg["content"])]
    if not 6 <= len(ids) <= 16 or len(set(ids)) != len(ids):
        raise ValueError("Expected 6–16 distinct document headers")
    # Change every mention together, including the previous answer and the proposed source.
    rng = random.Random(f"records-v1/{seed}/{row['id']}")
    mapping = {}
    for name in ids:
        new = "".join(rng.choices(string.ascii_uppercase, k=5))
        while new in ids or new in mapping.values():
            new = "".join(rng.choices(string.ascii_uppercase, k=5))
        mapping[name] = new
    def rename(match):
        return "[" + mapping[match[1]] + "]"
    turns = [dict(role=m["role"], content=REFERENCE.sub(rename, m["content"])) for m in messages]
    turns[-1]["content"] += FORMAT
    return turns, {after:before for before, after in mapping.items()}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(" .")


def parse(final):
    text = (final or "").replace("**", "").strip()
    match = re.fullmatch(
        r"Quelle[ \t]*:[ \t]*(?:\[([A-Z]{5})\]|([A-Z]{5}))[ \t]*\n+"
        r"Wert[ \t]*:[ \t]*([^\n]+?)(?:\n+Belegstelle[ \t]*:[ \t]*([^\n]+))?",
        text, re.IGNORECASE | re.ASCII,
    )
    if not match:
        return "", ""
    return (match[1] or match[2]).upper(), normalize(match[3])


def summarize(predictions, keys, seeds):
    gold = {row["id"]:row for row in keys}
    population = {(seed, uid) for seed in seeds for uid in gold}
    if not population or len(predictions) != len(population) or {(p["seed"], p["id"]) for p in predictions} != population:
        raise ValueError("Missing or repeated predictions")
    counts = {seed: Counter() for seed in seeds}
    for pred in predictions:
        truth = gold[pred["id"]]
        source, value = parse(pred["final"]) if pred["status"] == "ok" else ("", "")
        if truth["source_id"] not in pred["mapping"].values():
            raise ValueError("Unknown reference document")
        good_source = pred["mapping"].get(source) == truth["source_id"]
        accepted = {normalize(v) for v in [truth["value"], *truth["aliases"]]}
        if "" in accepted:
            raise ValueError("Blank gold value")
        good_value = value in accepted
        counts[pred["seed"]].update(n=1, source=good_source, value=good_value, joint=good_source and good_value,
                                    parsed=bool(source), complete=pred["status"]=="ok")
    total = sum(v["joint"] for v in counts.values())
    return {"per_seed":dict(counts), "joint_accuracy":total / len(predictions), "distinct_dossiers":len(gold),
            "correct":total, "responses":len(predictions)}


def run_model(engine, prompts, seeds):
    predictions = []
    for seed in seeds:
        for i in range(0, len(prompts), 16):
            rows = prompts[i:i+16]
            rendered = [render(row, seed) for row in rows]
            answers = engine.generate([turns for turns, _ in rendered], seed=seed, effort="low", temperature=0.,
                                      top_p=1., max_output_tokens=2048)
            for row, (_, mapping), answer in zip(rows, rendered, answers, strict=True):
                predictions.append(dict(id=row["id"], seed=seed, mapping=mapping, final=answer.final, status=answer.status))
    return predictions


def snapshot(name, revision, patterns):
    from huggingface_hub import snapshot_download
    if not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("Require a pinned public revision")
    folder = Path(snapshot_download(name, revision=revision, token=False, allow_patterns=patterns, ignore_patterns=["*/*"]))
    if folder.name != revision:
        raise ValueError("Hub snapshot revision differs")
    return folder


def adapter_path(name, revision):
    if not name:
        if revision:
            raise ValueError("Supply the adapter name with its revision")
        return None
    local = Path(name)
    if local.is_dir() and revision:
        raise ValueError("Specify a revision only for a public adapter")
    path = local if local.is_dir() else snapshot(name, revision, ["adapter_config.json", "adapter_model.safetensors"])
    config = json.loads((path / "adapter_config.json").read_bytes())
    if (config["base_model_name_or_path"] != MODEL or config["revision"] != REVISION or config["peft_type"] != "LORA"
            or config["r"] != 8 or config["lora_alpha"] != 16
            or set(config["target_modules"]) != {"q_proj", "k_proj", "v_proj", "o_proj"}):
        raise ValueError("Adapter lineage or architecture mismatch")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1",
                      DO_NOT_TRACK="1", WANDB_MODE="disabled")
    seeds = SEEDS if args.seed is None else (args.seed,)
    prompts = read_rows(args.prompts)
    for row in prompts:
        render(row, seeds[0])
    template = Path(__file__).with_name("records-harmony.jinja")
    model = snapshot(MODEL, REVISION, None)
    if digest(template) != TEMPLATE_HASH or digest(model / "tokenizer.json") != TOKENIZER_HASH:
        raise ValueError("Unexpected tokenizer or template")
    adapter = adapter_path(args.adapter, args.adapter_revision)
    engine = LocalVLLM(model, adapter, template, max_model_len=6144, max_adapter_rank=8, gpu_memory_utilization=.90, enable_lora_backend=True)
    predictions = run_model(engine, prompts, seeds)
    report = summarize(predictions, read_rows(args.key), seeds)
    report.update(base=MODEL, revision=REVISION, prompts_sha256=digest(args.prompts), key_sha256=digest(args.key),
                  adapter_sha256=digest(adapter/"adapter_model.safetensors") if adapter else None)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"report":report, "predictions":predictions}, out, ensure_ascii=False)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
