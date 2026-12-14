"""Regenerate the complete two-stage training release without evaluation material."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT / 'parent'))
    from mixed import materialize
    from pointer import wire
    protocol = json.loads((ROOT / 'parent/protocol.json').read_text())
    work = ROOT / 'data/parent'
    work.mkdir(parents=True, exist_ok=True)
    records, stats = materialize(work, protocol)
    raw = b''.join(wire(row) + b'\n' for row in records)
    if hashlib.sha256(raw).hexdigest() != protocol['mixed_sha']:
        raise ValueError('Parent training stream changed')
    (work / 'train-pointer.jsonl').write_bytes(raw)
    for script in ('numbers/build.py', 'numbers/validate.py', 'fit/build.py'):
        subprocess.run([sys.executable, '-B', str(ROOT / 'final' / script)], check=True, cwd=ROOT)
    manifest = json.loads((ROOT / 'lineage.json').read_text())
    for seed, item in manifest['candidates'].items():
        path = ROOT / f'final/fit/train-{seed}.jsonl'
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['train_sha256']:
            raise ValueError('Final training stream changed')
    print(json.dumps({'parent': stats, 'final_unique_rows': 216, 'final_orders': [42, 137]}, sort_keys=True))


if __name__ == '__main__':
    main()
