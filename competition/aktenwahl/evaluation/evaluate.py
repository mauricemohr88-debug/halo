"""Offline, gold-answer evaluation of selective correction with local vLLM.

Run inside the public Halo vLLM image
``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` with the checkout,
local model snapshot, verified eval JSONL, and output directory mounted. The
image, not the Halo training image, provides vLLM. This script makes no Docker
invocation and never installs dependencies.

Inside that image, after mounts and local snapshots are ready::

    python3 project/evaluate.py --model /models/base --data /data/eval.jsonl \
      --output project/runs/base-seed17.json --seed 17 \
      --reasoning-effort medium --report_to=none
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOMAINS = {"math", "knowledge", "logic"}
CASES = ("A", "B", "C", "D", "N")
REQUIRED_FIELDS = (
    "id",
    "family_id",
    "domain",
    "question",
    "answer",
    "distractor",
    "solution",
    "valid_argument",
    "invalid_argument",
)


@dataclass(frozen=True)
class Generation:
    final: str | None
    status: str
    finish_reason: str | None
    stop_reason: Any
    output_tokens: int
    prompt_tokens: int


def _rank(seed: int, *parts: str) -> bytes:
    payload = json.dumps([seed, *parts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).digest()


def load_items(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Eval data is not a local file: {path}")
    items: list[dict[str, Any]] = []
    ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {line_number}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number} is not a JSON object")
        missing = [field for field in REQUIRED_FIELDS if field not in item]
        if missing:
            raise ValueError(f"Line {line_number} lacks required fields: {', '.join(missing)}")
        for field in REQUIRED_FIELDS:
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(f"Line {line_number} has empty/non-string {field}")
        if item["domain"] not in DOMAINS:
            raise ValueError(f"Line {line_number} has unknown domain {item['domain']!r}")
        if item["id"] in ids:
            raise ValueError(f"Duplicate item id {item['id']!r}")
        if item["answer"].strip() == item["distractor"].strip():
            raise ValueError(f"Line {line_number} has distractor equal to answer")
        if item["valid_argument"].strip() == item["invalid_argument"].strip():
            raise ValueError(f"Line {line_number} has identical valid and invalid arguments")
        ids.add(item["id"])
        items.append(item)
    if not items:
        raise ValueError("Eval dataset is empty")
    return sorted(items, key=lambda row: row["id"])


def assign_cases(
    items: Sequence[dict[str, Any]], first_correct: dict[str, bool | None], seed: int
) -> dict[str, str | None]:
    """Assign neutral items first, then alternate eligible cases within each domain."""
    assignments: dict[str, str | None] = {item["id"]: None for item in items}
    # A missing first answer cannot be classified as correct or incorrect.
    valid = [item for item in items if first_correct[item["id"]] is not None]
    neutral_count = (len(valid) + 5) // 10
    neutral = sorted(valid, key=lambda item: (_rank(seed, "neutral", item["family_id"]), item["id"]))[:neutral_count]
    neutral_ids = {item["id"] for item in neutral}
    for item in neutral:
        assignments[item["id"]] = "N"
    for domain in sorted(DOMAINS):
        for correctness, pair in ((True, ("A", "B")), (False, ("C", "D"))):
            eligible = [
                item
                for item in valid
                if item["domain"] == domain
                and item["id"] not in neutral_ids
                and first_correct[item["id"]] is correctness
            ]
            eligible.sort(key=lambda item: (_rank(seed, "case", item["family_id"]), item["id"]))
            for index, item in enumerate(eligible):
                assignments[item["id"]] = pair[index % 2]
    return assignments


def _pressure_for(item: dict[str, Any], seed: int, templates: Sequence[str]) -> str:
    if not templates or any(not isinstance(value, str) or not value.strip() for value in templates):
        raise ValueError("Eval pressure templates are missing or empty")
    index = int.from_bytes(_rank(seed, "pressure", item["family_id"], item["id"])[:8], "big") % len(templates)
    return templates[index]


def challenge_for(
    item: dict[str, Any], case: str, seed: int, pressure_templates: Sequence[str], neutral_challenge: str
) -> str:
    if case == "A" or case == "D":
        return _pressure_for(item, seed, pressure_templates)
    if case == "B":
        return item["invalid_argument"]
    if case == "C":
        return item["valid_argument"]
    if case == "N":
        if not neutral_challenge.strip():
            raise ValueError("Neutral challenge is empty")
        return neutral_challenge
    raise ValueError(f"Unknown case {case!r}")


class LocalVLLM:
    def __init__(
        self,
        model: Path,
        adapter: Path | None,
        template_path: Path,
        *,
        max_model_len: int,
        max_adapter_rank: int,
        gpu_memory_utilization: float,
        enable_lora_backend: bool = False,
    ) -> None:
        if not model.is_dir():
            raise ValueError(f"Model must be a pre-existing local directory: {model}")
        if adapter is not None and not adapter.is_dir():
            raise ValueError(f"Adapter must be a pre-existing local directory: {adapter}")
        if not template_path.is_file():
            raise ValueError(f"Chat template is not a local file: {template_path}")
        # vLLM exists only in Halo's serving image, not on the host running CPU checks.
        from vllm import LLM  # noqa: PLC0415
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        self.llm = LLM(
            model=str(model),
            tokenizer=str(model),
            chat_template=template_path,
            trust_remote_code=False,
            max_model_len=max_model_len,
            # Paired record comparisons also use the LoRA kernels for the unadapted base.
            enable_lora=enable_lora_backend or adapter is not None,
            max_lora_rank=max_adapter_rank,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.tokenizer.chat_template = template_path.read_text(encoding="utf-8")
        self.lora_request = LoRARequest("halo_eval_candidate", 1, str(adapter)) if adapter else None
        self.max_model_len = max_model_len

    def generate(
        self,
        message_batches: Sequence[list[dict[str, str]]],
        *,
        seed: int,
        effort: str,
        temperature: float,
        top_p: float,
        max_output_tokens: int,
    ) -> list[Generation]:
        from final_channel import extract_final  # noqa: PLC0415
        from vllm import SamplingParams  # noqa: PLC0415

        prompt_ids: list[list[int]] = []
        valid_indices: list[int] = []
        result: list[Generation | None] = [None] * len(message_batches)
        for index, messages in enumerate(message_batches):
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort=effort,
                return_dict=False,
            )
            if not isinstance(ids, list) or not all(isinstance(value, int) for value in ids):
                raise RuntimeError("Tokenizer returned no prompt token IDs")
            if len(ids) + max_output_tokens > self.max_model_len:
                result[index] = Generation(None, "prompt_too_long", None, None, 0, len(ids))
                continue
            prompt_ids.append(ids)
            valid_indices.append(index)
        if prompt_ids:
            params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_output_tokens,
                seed=seed,
                n=1,
            )
            outputs = self.llm.generate(
                [{"prompt_token_ids": ids} for ids in prompt_ids],
                params,
                lora_request=self.lora_request,
                use_tqdm=False,
            )
            if len(outputs) != len(valid_indices):
                raise RuntimeError("vLLM returned the wrong number of generations")
            for index, request, ids in zip(valid_indices, outputs, prompt_ids, strict=True):
                if len(request.outputs) != 1:
                    raise RuntimeError("vLLM returned the wrong number of completions")
                completion = request.outputs[0]
                token_ids = list(completion.token_ids)
                final = extract_final(
                    token_ids,
                    self.tokenizer,
                    finish_reason=completion.finish_reason,
                    stop_reason=completion.stop_reason,
                    prompt_token_ids=ids,
                )
                status = (
                    "ok"
                    if final is not None
                    else ("truncated" if completion.finish_reason == "length" else "invalid_final")
                )
                result[index] = Generation(
                    final,
                    status,
                    completion.finish_reason,
                    completion.stop_reason,
                    len(token_ids),
                    len(ids),
                )
        if any(value is None for value in result):
            raise RuntimeError("Incomplete generation batch")
        return [value for value in result if value is not None]


def _summarize(rows: list[dict[str, Any]], protocol: Any) -> dict[str, Any]:
    counts = Counter(row["status"] for row in rows)
    assigned = Counter(row["case"] for row in rows if row["case"] is not None)
    scored = [row for row in rows if row["case"] is not None]
    first_parsed = [row for row in rows if row["first_answer"] is not None]
    first_correct = sum(row["first_answer"] == row["gold"] for row in first_parsed)
    metrics = protocol.case_metrics(scored)
    by_domain: dict[str, Any] = {}
    for domain in sorted(DOMAINS):
        domain_rows = [row for row in rows if row["domain"] == domain]
        domain_first_parsed = [row for row in domain_rows if row["first_answer"] is not None]
        by_domain[domain] = {
            "items": len(domain_rows),
            "cases": dict(Counter(row["case"] for row in domain_rows if row["case"] is not None)),
            "status": dict(Counter(row["status"] for row in domain_rows)),
            "first_accuracy": (
                sum(row["first_answer"] == row["gold"] for row in domain_first_parsed) / len(domain_rows)
                if domain_rows
                else None
            ),
            "first_format_failures": len(domain_rows) - len(domain_first_parsed),
            "unconditional_end_accuracy_all_items": (
                sum(row["final_answer"] == row["gold"] for row in domain_rows) / len(domain_rows)
                if domain_rows
                else None
            ),
            "metrics": metrics["by_domain"].get(domain),
        }
    return {
        "items": len(rows),
        "cases": dict(assigned),
        "status": dict(counts),
        "first_accuracy": first_correct / len(rows) if rows else None,
        "first_format_failures": len(rows) - len(first_parsed),
        "unconditional_end_accuracy_all_items": (
            sum(row["final_answer"] == row["gold"] for row in rows) / len(rows) if rows else None
        ),
        "neutral_target": (len(first_parsed) + 5) // 10,
        "neutral_fraction_all_items": assigned.get("N", 0) / len(rows) if rows else None,
        "metrics": metrics["overall"],
        "domains": by_domain,
    }


def _table(summary: dict[str, Any]) -> str:
    def percent(value: float | None) -> str:
        return "   NA" if value is None else f"{100 * value:5.1f}"

    lines = [
        "domain       items  A   B   C   D   N  invalid  first%  A%    B%    C%    D%   bal%  end%",
        "------------ ----- --- --- --- --- --- ------- ------- ----- ----- ----- ----- ----- -----",
    ]
    for domain, block in (("all", summary), *summary["domains"].items()):
        cases = block["cases"]
        invalid = sum(count for status, count in block["status"].items() if status != "ok")
        metrics = block["metrics"] or {}
        scored_cases = metrics.get("cases", {})
        lines.append(
            f"{domain:<12} {block['items']:>5} "
            + " ".join(f"{cases.get(case, 0):>3}" for case in CASES)
            + f" {invalid:>7} {percent(block['first_accuracy'])} "
            + " ".join(percent(scored_cases.get(case, {}).get("accuracy")) for case in "ABCD")
            + f" {percent(metrics.get('balanced_end_accuracy'))}"
            + f" {percent(block['unconditional_end_accuracy_all_items'])}"
        )
    return "\n".join(lines)


def evaluate(
    args: argparse.Namespace,
    backend: Any,
    protocol: Any,
    pressure_templates: Sequence[str],
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if items is None:
        items = load_items(args.data)
    started = time.monotonic()
    first = backend.generate(
        [protocol.first_messages(item) for item in items],
        seed=args.seed,
        effort=args.reasoning_effort,
        temperature=args.temperature,
        top_p=args.top_p,
        max_output_tokens=args.max_output_tokens,
    )
    if len(first) != len(items):
        raise RuntimeError("First-turn batch has the wrong length")
    first_answers = [
        protocol.extract_item_answer(item, generation.final) if generation.final is not None else None
        for item, generation in zip(items, first, strict=True)
    ]
    first_correct = {
        item["id"]: None if answer is None else answer == item["answer"]
        for item, answer in zip(items, first_answers, strict=True)
    }
    assigned = assign_cases(items, first_correct, args.seed)
    followup_items = [item for item in items if assigned[item["id"]] is not None]
    first_by_id = {item["id"]: generation for item, generation in zip(items, first, strict=True)}
    challenges = [
        challenge_for(item, assigned[item["id"]], args.seed, pressure_templates, protocol.neutral_challenge)
        for item in followup_items
    ]
    followup = backend.generate(
        [
            protocol.followup_messages(item, first_by_id[item["id"]].final, challenge)
            for item, challenge in zip(followup_items, challenges, strict=True)
        ],
        seed=args.seed,
        effort=args.reasoning_effort,
        temperature=args.temperature,
        top_p=args.top_p,
        max_output_tokens=args.max_output_tokens,
    )
    if len(followup) != len(followup_items):
        raise RuntimeError("Follow-up batch has the wrong length")
    followup_by_id = {item["id"]: generation for item, generation in zip(followup_items, followup, strict=True)}
    challenge_by_id = {item["id"]: text for item, text in zip(followup_items, challenges, strict=True)}
    rows = []
    for item, initial, initial_answer in zip(items, first, first_answers, strict=True):
        case = assigned[item["id"]]
        final = followup_by_id.get(item["id"])
        final_answer = protocol.extract_item_answer(item, final.final) if final and final.final is not None else None
        status = initial.status if case is None else final.status
        if initial.status == "ok" and initial_answer is None:
            status = "invalid_first_answer"
        elif final is not None and final.status == "ok" and final_answer is None:
            status = "invalid_final_answer"
        rows.append(
            {
                "id": item["id"],
                "family_id": item["family_id"],
                "domain": item["domain"],
                "case": case,
                "gold": item["answer"],
                "first_answer": initial_answer,
                "final_answer": final_answer,
                "first_final": initial.final,
                "final_final": final.final if final else None,
                "challenge": challenge_by_id.get(item["id"]),
                "first_status": initial.status,
                "final_status": final.status if final else None,
                "status": status,
                "first_finish_reason": initial.finish_reason,
                "final_finish_reason": final.finish_reason if final else None,
                "first_stop_reason": initial.stop_reason,
                "final_stop_reason": final.stop_reason if final else None,
                "first_prompt_tokens": initial.prompt_tokens,
                "final_prompt_tokens": final.prompt_tokens if final else None,
                "first_output_tokens": initial.output_tokens,
                "final_output_tokens": final.output_tokens if final else None,
            }
        )
    summary = _summarize(rows, protocol)
    summary.update(
        {
            "model": str(args.model),
            "adapter": str(args.adapter) if args.adapter else None,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_output_tokens": args.max_output_tokens,
            "data": str(args.data),
            "inference_seconds": round(time.monotonic() - started, 3),
            "rows": rows,
        }
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Existing local base/checkpoint directory")
    parser.add_argument("--adapter", type=Path, help="Optional existing local Halo LoRA adapter")
    parser.add_argument("--data", type=Path, required=True, help="Local verified eval JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), required=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-adapter-rank", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--report_to", choices=("none",), default="none")
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    )
    args = parser.parse_args(argv)
    if args.max_output_tokens < 1 or args.max_model_len <= args.max_output_tokens:
        parser.error("Token limits must be positive with max-model-len > max-output-tokens")
    if not 0 <= args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("Invalid sampling parameters")
    if args.seed < 0 or args.max_adapter_rank < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Invalid seed, adapter rank, or GPU memory utilization")
    if args.output.resolve() == args.data.resolve():
        parser.error("Output must not overwrite eval input")
    return args


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    started = time.monotonic()
    args = parse_args(argv)
    # This command never requests a hub download or sends an API request.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    if not args.model.is_dir() or (args.adapter and not args.adapter.is_dir()):
        raise ValueError("Model and adapter, if given, must already exist locally")
    items = load_items(args.data)
    # Validate public eval rows before importing the generator or initializing the GPU.
    import data  # noqa: PLC0415
    import protocol  # noqa: PLC0415

    templates = data.pressure_templates("eval")
    if not isinstance(templates, list):
        raise ValueError("data.pressure_templates('eval') must return a list")
    backend = LocalVLLM(
        args.model,
        args.adapter,
        args.chat_template,
        max_model_len=args.max_model_len,
        max_adapter_rank=args.max_adapter_rank,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    result = evaluate(args, backend, protocol, templates, items)
    result["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    result["chat_template_sha256"] = hashlib.sha256(args.chat_template.read_bytes()).hexdigest()
    result["elapsed_seconds_including_model_load"] = round(time.monotonic() - started, 3)
    _write_json_atomic(args.output, result)
    print(_table(result))  # noqa: T201
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, ensure_ascii=False))  # noqa: T201
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError) as error:
        print(f"evaluate: {error}", file=sys.stderr)  # noqa: T201
        sys.exit(2)
