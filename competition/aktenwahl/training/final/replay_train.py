"""Start one warm-started source-448 LoRA fit in the pinned native Halo image."""
from pathlib import Path
import argparse,hashlib,json,sys,os,shutil
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[137,42],required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=Path('/workspace'))
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    work=args.work.resolve()
    folder=ROOT/'fit'
    seed=folder/str(args.seed)
    recipe=json.loads((seed/'train-manifest.json').read_bytes())
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_TOKEN_PATH='/dev/null',WANDB_MODE='disabled',HALO_NATIVE_SOURCE=str(args.source.resolve()))
    snapshot=args.snapshot
    if args.check_only and not snapshot:
        parser.error('--check-only requires a local --snapshot')
    if not snapshot:
        from huggingface_hub import snapshot_download
        snapshot=Path(snapshot_download(recipe['model'],revision=recipe['revision'],ignore_patterns=['*/*'],token=False))
    work.mkdir(parents=True,exist_ok=False)
    ins=work/'inputs'
    ins.mkdir()
    shutil.copyfile(folder/f'train-{args.seed}.jsonl',ins/'train.jsonl')
    for name,digest in recipe['initial_files'].items():
        original=args.checkpoint/name
        if hashlib.sha256(original.read_bytes()).hexdigest()!=digest:
            raise ValueError('Invalid source adapter')
        shutil.copyfile(original,ins/name)
    sys.path[:0]=[str(folder),str(args.source.resolve())]
    import training
    if args.check_only:
        stats=training.prepare(seed,snapshot,ins,args.source.resolve(),work,'joint')
        proof=json.dumps(stats,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
        expected=json.loads((ROOT/'expected.json').read_bytes())['preflight'][str(args.seed)]
        if hashlib.sha256(proof).hexdigest()!=expected:
            raise ValueError('Native tokenization, mask, padding or counts differ')
        print('Native replay preflight',stats['tokenized_train_sha256'])
    else:
        out,proof=training.run(seed,snapshot,ins,'joint')
        (out/'training-proof.json').write_text(json.dumps(proof,sort_keys=True))
        print('Verified adapter export',out,proof['adapter_sha256'])
if __name__=='__main__':main()
