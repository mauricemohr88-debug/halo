"""One-command evaluation or complete offline replay with a verified release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=[17, 41, 73])
    parser.add_argument('--model', choices=['all', 'base', '42', '137'], default='all')
    parser.add_argument('--local-models', type=Path)
    parser.add_argument('--replay', action='store_true', help='Score the archived generations without calling a model')
    parser.add_argument('--check-only', action='store_true', help='Validate the complete material without inference')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.replay and args.check_only:
        parser.error('Choose one offline mode')
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(ROOT):
        raise ValueError('Specify an output outside the evaluation source folder')
    from pathlib import PurePosixPath
    info = json.loads((ROOT / 'spec.json').read_text())
    for name, value in info['files'].items():
        if '..' in PurePosixPath(name).parts or PurePosixPath(name).is_absolute() or digest(ROOT / name) != value:
            raise ValueError('Bad package file ' + name)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
                      WANDB_MODE='disabled', VLLM_NO_USAGE_STATS='1', PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0, str(ROOT))
    import evaluate_records as judge
    if (judge.MODEL, judge.REVISION) != (info['model'], info['revision']):
        raise ValueError('Base mismatch')
    seeds = judge.SEEDS if args.seed is None else (args.seed,)
    prompts = judge.read_rows(ROOT / 'prompts.jsonl')
    wanted = ['old42', 'old137', 'base'] if args.model == 'all' else [
        ('old' + args.model) if args.model != 'base' else 'base']
    for q in prompts:
        for seed in seeds:
            judge.render(q, seed)
    if args.replay:
        os.environ['HF_HUB_OFFLINE'] = '1'
        import gzip
        data = json.loads(gzip.decompress((ROOT / 'outputs.json.gz').read_bytes()))
        keys = judge.read_rows(ROOT / 'key.jsonl')
        scores = {}
        for label in wanted:
            predictions = [r for r in data if r['side']==label and r['seed'] in seeds]
            for i, pred in enumerate(predictions):
                q = prompts[i % len(prompts)]
                if pred['id'] != q['id'] or judge.render(q, pred['seed'])[1] != pred['mapping']:
                    raise ValueError('Unmatched archived presentation')
            scores[label] = judge.summarize(predictions, keys, seeds)
        with output.open('x') as out:
            json.dump({'replay':True,'report':scores}, out, sort_keys=True)
        print(json.dumps(scores, sort_keys=True))
        return
    resolved = {}
    for label in wanted:
        if label == 'base':
            continue
        if args.local_models:
            folder = args.local_models.resolve() / label
        else:
            from huggingface_hub import snapshot_download
            repo = info['adapter_repo']
            folder = Path(snapshot_download(repo, allow_patterns=[f'{label}/*'], token=False)) / label
        for name, value in info['adapters'][label].items():
            if digest(folder / name) != value:
                raise ValueError('Adapter digest mismatch for ' + label)
        resolved[label] = judge.adapter_path(str(folder), None)
    if args.check_only:
        with output.open('x') as out:
            json.dump({'inference':False,'labels':wanted,'cases':len(prompts),'seeds':seeds}, out)
        print('Verified inputs and adapter provenance. No inference.')
        return
    if args.model == 'all':
        command = [sys.executable,'-B',str(ROOT / 'judge_entry.py'),'--data',str(ROOT),'--adapter-42',
                   str(resolved['old42']),'--adapter-137',str(resolved['old137']),'--output',str(output)]
    else:
        command = [sys.executable,'-B',str(ROOT / 'evaluate_records.py'),'--prompts',str(ROOT / 'prompts.jsonl'),
                   '--key',str(ROOT / 'key.jsonl'),'--output',str(output)]
        if resolved:
            command += ['--adapter',str(resolved[wanted[0]])]
    if args.seed is not None:
        command.extend(['--seed',str(args.seed)])
    subprocess.run(command, check=True, timeout=1650)


if __name__ == '__main__':
    run()
