"""Original finite-tensor and complete-step export checks."""
import hashlib
import json
import math
MODEL = "unsloth/gpt-oss-20b-BF16"

REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"

TEMPLATE_SHA = "12f518f81c2addb85ddc42372ec10257fdd532ddbe117c381ae195d2204458fb"

FROZEN_MANIFEST_SHA256 = None

FROZEN_TRAIN_SHA256 = None

CASES = {"A": 2, "B": 2, "C": 2, "D": 2, "N": 1}

PROJECTIONS = {"q_proj": (2880, 4096), "k_proj": (2880, 512), "v_proj": (2880, 512), "o_proj": (4096, 2880)}

TARGETS = set(PROJECTIONS)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def check_output(output, *, steps=None):
    from safetensors import safe_open

    steps = sum(CASES.values()) if steps is None else steps
    checkpoint = output / f"checkpoint-{steps}"
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    expected = list(range(1, steps + 1))
    losses = [entry for entry in state["log_history"] if "loss" in entry]
    if state["global_step"] != expected[-1] or [row["step"] for row in losses] != expected:
        raise ValueError("Pilot did not record every planned update")
    if not all(math.isfinite(float(entry[key])) for entry in losses for key in ("loss", "grad_norm")):
        raise ValueError("Nonfinite loss or gradient in pilot")
    if any(float(entry["grad_norm"]) <= 0 for entry in losses):
        raise ValueError("An update had no measurable gradient")
    adapter = json.loads((checkpoint / "adapter_config.json").read_bytes())
    if (
        adapter["base_model_name_or_path"] != MODEL
        or adapter.get("revision") not in (None, REVISION)
        or set(adapter["target_modules"]) != TARGETS
        or adapter["r"] != 8
        or adapter["lora_alpha"] != 16
    ):
        raise ValueError("Saved adapter disagrees with training config")
    weights = checkpoint / "adapter_model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        keys = set(tensors.keys())
        expected_shapes = {
            f"base_model.model.model.layers.{layer}.self_attn.{module}.lora_{side}.weight": shape
            for layer in range(24)
            for module, (inputs, outputs) in PROJECTIONS.items()
            for side, shape in (("A", (8, inputs)), ("B", (outputs, 8)))
        }
        if keys != set(expected_shapes):
            raise ValueError("Missing or unexpected GPT-OSS attention adapter weights")
        nonzero_b = False
        for key in keys:
            tensor = tensors.get_tensor(key)
            if tensor.shape != expected_shapes[key]:
                raise ValueError(f"Adapter tensor dimensions differ from pinned GPT-OSS: {key}")
            if not tensor.isfinite().all():
                raise ValueError(f"Nonfinite adapter tensor {key}")
            if ".lora_B." in key and tensor.count_nonzero():
                nonzero_b = True
        if not nonzero_b:
            raise ValueError("Every LoRA B matrix is still zero")
    return {
        "steps": state["global_step"],
        "base": MODEL,
        "base_revision": REVISION,
        "adapter_sha256": sha(weights.read_bytes()),
        "manifest_sha256": FROZEN_MANIFEST_SHA256,
        "train_sha256": FROZEN_TRAIN_SHA256,
        "template_sha256": TEMPLATE_SHA,
    }
