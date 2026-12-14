# Aktenwahl

White Circle Halo Competition · ft-gpt-oss · Team lead: @mauricemohr88-debug

Use the public Halo checkout at `37fee13fca39a47b7ee4d3b357ec468f66b514ff` with its corresponding 1.3.0 runtime. Training uses the native SFT environment. For generation use the matching vLLM environment on one H200. No additional installations are part of evaluation. All public downloads explicitly disable credentials. Outputs must be outside the checkout.

## Portable command

The full command in [SUBMISSION.md](../SUBMISSION.md) works from the base checkout and the submitted checkout. It downloads the public jury archive without authentication, checks its SHA-256, extracts into temporary storage and launches the same measurement for all three models. The code below is a shorter alternative inside the submitted tree.

## Evaluate

From the repository root, create a unique scratch directory with `WORK=$(mktemp -d)`. For the complete comparison use

```bash
python -B competition/aktenwahl/run.py --output "$WORK/predictions.json"
```

Add `--model base`, `--model 42` or `--model 137` to score just one model. Add `--seed 17`, `--seed 41` or `--seed 73` to select one relabelling. The default compares both adapters and the unchanged base with all three seeds. It holds the chat template, LoRA-capable backend, batch size 16 and decoding fixed. The project’s automatic metric requires both the correct source and a normalized exact value. The renderer never passes the answers to inference.

To rescore archived responses without a GPU, add `--replay`. For a completely offline run, also add `--dataset-root /path/to/aktenwahl-de` pointing to a local snapshot of the [dataset](https://huggingface.co/datasets/KIVater/aktenwahl-de). Without it, the wrapper downloads the two test files anonymously and verifies their hashes in temporary storage. It verifies the archive hashes, document mappings and coverage. This is separate from fresh generation. The same script accepts `--check-only --local-models /path/to/adapter-folders` with directories `old42/` and `old137/` to verify local weights and inputs.

## Rebuild and train

The training wrapper fetches three fixed source tables from the same public dataset or uses a local copy with `--dataset-root`. It checks the hashes before running the deterministic generator. No generation model is called. The helper regenerates the source-selection parent data and both final training orders in new scratch space. It checks hashes before invoking the native Halo entry point. Warm-starting from the historical parent is deliberate. Floating-point retraining can change weight bytes.

```bash
python -B competition/aktenwahl/retrain.py --seed 42 --work "$WORK/check" --check-only
python -B competition/aktenwahl/retrain.py --seed 42 --work "$WORK/parent" --parent-only
python -B competition/aktenwahl/retrain.py --seed 42 --work "$WORK/fit42"
python -B competition/aktenwahl/retrain.py --seed 137 --work "$WORK/fit137"
```

The first command checks native training inputs without starting training. By default the command downloads the full model snapshot and parent. For offline input validation, use `--check-only --dataset-root /path/to/aktenwahl-de` with `--snapshot` pointing to the pinned revision folder and `--parent` to the archived parent folder. Training requires the complete revision, including all model weights, in the active Hugging Face Hub cache under its original model ID. An arbitrary tokenizer-only folder is sufficient only for input checks. The default online path populates the cache before training. The last three commands train models and require GPU time. The historical parent used 448 optimizer steps and one epoch, each continuation used 54 steps and two epochs. The two continuations start independently. They do not build on one another.

Run `python -B competition/aktenwahl/run.py --rebuild` to regenerate the test set from the source table and compare both hashes. For offline use, add `--dataset-root /path/to/aktenwahl-de`. The test set is excluded from training.

## Materials

- [Unsloth BF16 conversion](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) of OpenAI GPT-OSS-20B. Its exact revision, tokenizer, template and adapter hashes are pinned. The original OpenAI-format checkpoint was not substituted.
- [White Circle Halo](https://github.com/whitecircle/halo/tree/37fee13fca39a47b7ee4d3b357ec468f66b514ff). Halo and its bundled components retain their own license terms.
- Fictional, authored and procedurally generated data. The generator is deterministic and does not call an external model.

## Independent audit

After the automatic replay, run `python -B competition/aktenwahl/run.py --audit` from the submitted repository. It reconstructs the blinded packets, verifies the per-case judgments against the saved adjudications, and verifies all paired counts and bootstrap intervals. See [the analysis plan](evidence/README.md).

The generation runtime is `public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`. It includes vLLM. The training runtime is separate. Use the original Halo 1.3.0 source and the pinned model revision for the historical result. No performance claim is made for other versions.
