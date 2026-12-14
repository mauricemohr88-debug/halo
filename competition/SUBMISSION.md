# Aktenwahl · ft-gpt-oss

Team lead: @mauricemohr88-debug · Public fork branch: `codex/halo-ft-aktenwahl` · No partner tracks

Model: `unsloth/gpt-oss-20b-BF16`

[Report](https://huggingface.co/spaces/KIVater/aktenwahl) · [LoRA 137](https://huggingface.co/KIVater/aktenwahl-gpt-oss-20b) · [Training and evaluation data](https://huggingface.co/datasets/KIVater/aktenwahl-de) · [X post](https://x.com/KI_Vater/status/2132319756439159033)

## What changed

I used Halo SFT to teach GPT-OSS to choose a source and copy its current field value after an objection. A source-selection stage precedes a German dialogue stage. A third valid document makes blind agreement and blind persistence both fail. The same fresh synthetic records and renamed IDs were used across all models.

## Result

On 360 fictional German cases, three document-ID permutations produced 1,080 presentations per model. One H200, batch 16, context 6,144, greedy decoding with low reasoning effort and a 2,048-token output limit. The released adapter uses training seed 137.

| Correct source and value | Base | LoRA 42 | LoRA 137 |
|---|---:|---:|---:|
| Normalized exact | 894 | 982 | 998 |
| Including equivalent wording | 927 | 985 | 998 |

I kept 137. Exact matches improved for text, while numeric accuracy fell from 511 to 499 out of 540. The adapter followed 33 incorrect proposals versus 24 for the base. The semantic review is secondary. Performance on real records remains unknown.

## Reproduce

Run on the matching Halo vLLM image, with public Hub access. The measured comparison used 10 billed minutes including startup. Network fetch time may vary.

```bash
python -B -c 'from huggingface_hub import hf_hub_download
from pathlib import Path
import tempfile,hashlib,zipfile,subprocess,sys
asset=Path(hf_hub_download("KIVater/aktenwahl-de","jury.zip",repo_type="dataset",token=False))
if hashlib.sha256(asset.read_bytes()).hexdigest()!="693a7ae11ae1b9ad378ff352561269f80696800a01b40852f41dacc3a3d0f3da":raise ValueError("Different evaluation archive")
with tempfile.TemporaryDirectory() as work:
    with zipfile.ZipFile(asset) as f:
        if not all(Path(i).name==i and i not in (".","..") for i in f.namelist()):raise ValueError("Bad package")
        f.extractall(work)
    dest=Path(tempfile.mkdtemp(prefix="aktenwahl-"))/"aktenwahl.json"
    subprocess.run([sys.executable,"-B",str(Path(work)/"release_cli.py"),"--output",str(dest),*sys.argv[1:]],check=True)
    print("Saved",dest)
'
```

## Builds on

[Halo](https://github.com/whitecircle/halo/tree/37fee13fca39a47b7ee4d3b357ec468f66b514ff) · [Unsloth BF16 conversion](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) · [OpenAI GPT-OSS](https://huggingface.co/openai/gpt-oss-20b)

## Acknowledgment

- Rules read and accepted by: @mauricemohr88-debug, 2026-12-01
