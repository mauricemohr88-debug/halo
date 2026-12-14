"""Rebuild one historical candidate with the pinned parent or check the input path on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / 'training'
SOURCE = ROOT.parents[1]
MODEL = 'KIVater/aktenwahl-gpt-oss-20b'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=(42,137),required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--parent-only',action='store_true')
    parser.add_argument('--dataset-root',type=Path,help='Local copy of the complete HF dataset')
    args=parser.parse_args()
    work=args.work.resolve()
    if work.is_relative_to(SOURCE):
        parser.error('Choose an output path outside the source checkout')
    work.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',
                      PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
    meta=json.loads((TRAIN/'lineage.json').read_bytes())
    # Many training helpers emit intermediate files. Keep them outside the checkout.
    temp=work/'recipe'
    shutil.copytree(TRAIN,temp)
    from materials import training_inputs
    training_inputs(temp,args.dataset_root)
    subprocess.run([sys.executable,'-B',str(temp/'rebuild_training.py')],check=True,cwd=work,timeout=240)
    if args.snapshot:
        base=args.snapshot.resolve()
    else:
        from huggingface_hub import snapshot_download
        base=Path(snapshot_download(meta['base']['model'],revision=meta['base']['revision'],token=False,ignore_patterns=['*/*']))
    if base.name!=meta['base']['revision']:
        raise ValueError('Wrong public model revision')
    common=['--snapshot',str(base),'--source',str(SOURCE)]
    if args.check_only:
        common.append('--check-only')
    if args.parent_only or args.check_only:
        subprocess.run([sys.executable,'-B',str(temp/'replay_parent.py'),*common,'--work',str(work/'parent')],
                       cwd=work,check=True,timeout=2750)
        if args.parent_only:
            return
    if args.parent:
        parent=args.parent.resolve()
    else:
        from huggingface_hub import snapshot_download
        parent=Path(snapshot_download(MODEL,token=False,allow_patterns=['parent/*']))/'parent'
    for name,pin in json.loads(
            (temp/'final/fit'/str(args.seed)/'train-manifest.json').read_bytes())['initial_files'].items():
        if hashlib.sha256((parent/name).read_bytes()).hexdigest()!=pin:
            raise ValueError('Unverified parent ' + name)
    subprocess.run([sys.executable,'-B',str(temp/'final/replay_train.py'),*common,'--seed',str(args.seed),
                    '--checkpoint',str(parent),'--work',str(work/'candidate')],cwd=work,check=True,timeout=1650)


if __name__=='__main__':
    main()
