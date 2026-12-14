"""Replay the source-selection parent without provider orchestration or evaluation."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--timeout-seconds', type=int, default=2600)
    args = parser.parse_args()
    args.snapshot, args.source, args.work = [p.resolve() for p in (args.snapshot, args.source, args.work)]
    if not 1 <= args.timeout_seconds <= 2600:
        parser.error('Timeout must be between 1 and 2600 seconds')
    args.work.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / 'lineage.json').read_text())
    if args.snapshot.name != manifest['base']['revision']:
        raise ValueError('Snapshot revision differs')
    for name, digest in manifest['parent']['native'].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Pinned native source differs: ' + name)
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_TOKEN_PATH='/dev/null', WANDB_MODE='disabled')
    sys.path[:0] = [str(ROOT / 'parent'), str(args.source)]
    import parent_native
    _, stats = parent_native.setup(args.snapshot, args.work, args.source)
    expected = manifest['parent']['native_stats']
    if stats != expected:
        raise ValueError('Parent native labels, masks or data differ from the historical run')
    print(json.dumps({'stage': 'parent', 'native_preflight': stats, 'training_started': False}, sort_keys=True))
    if args.check_only:
        return
    print('Starting native Halo parent SFT', flush=True)
    subprocess.run([sys.executable, str(args.source / 'scripts/training/sft.py'), str(args.work / 'effective.yaml')],
                   cwd=args.source, check=True, timeout=args.timeout_seconds)
    import export_audit
    export_audit.check_output(args.work / 'trainer', steps=448)
    checkpoint = args.work / 'trainer/checkpoint-448'
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    steps = [v for v in state['log_history'] if 'loss' in v]
    if state['global_step'] != 448 or not math.isclose(state['epoch'], 1.0) or [v['step'] for v in steps] != list(range(1, 449)):
        raise ValueError('Parent training did not complete the exact 448 steps')
    if not all(math.isfinite(v['loss']) and math.isfinite(v['grad_norm']) for v in steps):
        raise ValueError('Nonfinite parent training metric')
    if steps[-1]['num_unmasked_output_tokens_seen'] != 3584:
        raise ValueError('Parent target coverage differs')
    if json.loads((checkpoint / 'training_provenance.json').read_text()).get('gpt_oss_attention_sinks') != 'live':
        raise ValueError('Attention sink policy differs')
    output = args.work / 'adapter'
    output.mkdir()
    cfg = json.loads((checkpoint / 'adapter_config.json').read_text())
    cfg['revision'] = manifest['base']['revision']
    (output / 'adapter_config.json').write_text(json.dumps(cfg, sort_keys=True) + '\n')
    shutil.copyfile(checkpoint / 'adapter_model.safetensors', output / 'adapter_model.safetensors')
    observed = hashlib.sha256((output / 'adapter_model.safetensors').read_bytes()).hexdigest()
    print(json.dumps({'parent_export_sha256': observed,
                      'historical_parent_sha256': manifest['parent']['adapter_sha256'],
                      'historical_bytes_match': observed == manifest['parent']['adapter_sha256']}, sort_keys=True))


if __name__ == '__main__':
    main()
