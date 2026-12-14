"""Restore the pinned 448-step checkpoint immediately before Halo creates its optimizer."""

import hashlib
import json
from pathlib import Path
import runpy
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def restore(model, reference):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    def state():
        return get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)

    current = state()
    require(set(current) == set(reference), "Adapter matrix keys differ")
    trainable = {name.replace(".default.", ".") for name, value in model.named_parameters() if value.requires_grad}
    require(trainable == set(reference), "Trainable parameters differ from parent matrices")
    require(all(t.shape == current[k].shape and torch.isfinite(t).all().item() for k,t in reference.items()), "Invalid parent matrix")
    load = set_peft_model_state_dict(model, reference, adapter_name="default")
    require(not load.unexpected_keys, "Unexpected warm-start parameters")
    verified = state()
    for name, actual in verified.items():
        expected = reference[name].to(dtype=actual.dtype, device="cpu")
        require(torch.equal(actual.detach().cpu(), expected), f"Warm-start divergence in {name}")
    return len(verified)


def fingerprint(ids):
    encoded = json.dumps(ids, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class BatchAudit:
    def __init__(self, collator, train_dataset):
        self.collator = collator
        self.sequence = [fingerprint(row["input_ids"]) for row in train_dataset]
        self.reference_labels = [fingerprint(row["labels"]) for row in train_dataset]
        self.rows = 0
        self.nonpadding = 0
        self.padded = 0

    def __call__(self, examples):
        batch = self.collator(examples)
        ids, mask, labels = batch["input_ids"], batch["attention_mask"].bool(), batch["labels"]
        require(tuple(ids.shape) == (2, 1024), "Microbatch tensor dimensions differ")
        require((labels[~mask] == -100).all().item(), "Padding participates in loss")
        for i in range(len(examples)):
            row = ids[i][mask[i]].tolist()
            target = labels[i][mask[i]].tolist()
            pos = next(i for i,v in enumerate(target) if v!=-100)
            require(pos>0 and target[pos:]==row[pos:] and len(target)-pos>=6,"Invalid final-answer mask")
            require(fingerprint(target)==self.reference_labels[self.rows % len(self.sequence)],"Native output mask differs from frozen labels")
            require(fingerprint(row) == self.sequence[self.rows % len(self.sequence)], "Actual sample order changed")
            self.nonpadding += len(row)
            self.rows += 1
        self.padded += ids.numel()
        return batch


def main():
    import torch
    from halo.entrypoints import script
    from transformers import set_seed
    source, recipe, inputs, out = map(Path, sys.argv[1:])
    original = script.run_trainer

    def checked(trainer, *args, **kwargs):
        require(trainer.state.global_step == 0 and (trainer.optimizer is None or not trainer.optimizer.state), "Optimizer already advanced")
        require(len(trainer.train_dataset) == 216 and trainer.args.dataloader_num_workers == 0, "Training size or workers changed")
        from safetensors.torch import load_file
        checkpoint = inputs / "adapter_model.safetensors"
        require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == "35c4b9b94680c0760705469c8694e13bcfbf87e7176f2f6283bb93a98f9af2aa", "Checkpoint changed")
        matrices = restore(trainer.model, load_file(str(checkpoint)))
        require(matrices == 192, "Expected 192 LoRA matrices")
        audit = BatchAudit(trainer.data_collator, trainer.train_dataset)
        trainer.data_collator = audit
        seed = int(trainer.args.seed)
        require(seed in (42,137) and seed==trainer.args.data_seed,"Unexpected run seed")
        set_seed(seed)
        rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        cuda_rng = hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
        print(f"HALO_SOURCE_448_RESTORED matrices={matrices} epoch=0 optimizer_state=empty",flush=True)
        result = original(trainer,*args,**kwargs)
        require(audit.rows == 432 and audit.padded == 432*1024, "Batch count or token slots changed")
        stats = dict(matrices_exact_before_first_step=matrices, optimizer_initial_state="empty", rng_cpu=rng,
                     rng_cuda=cuda_rng, audited_rows=audit.rows, attended_tokens=audit.nonpadding,
                     padded_token_slots=audit.padded, order_verified=True)
        out.write_text(json.dumps(stats,sort_keys=True))
        return result

    script.run_trainer = checked
    entry = source/"scripts/training/sft.py"
    sys.argv = [str(entry), str(recipe)]
    runpy.run_path(str(entry),run_name="__main__")


if __name__ == "__main__":
    main()
