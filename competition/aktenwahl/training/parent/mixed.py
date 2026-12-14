"""Reconstruct the two train-only releases, validate pair-scoped rosters, and freeze one epoch."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from string import ascii_uppercase
from paired_generator import generate as generate_pairs
from pointer import draw_train, marked, wire
from train_generator import generate as generate_original

SEED = 20261208


def hashed(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    if hashed(raw) != expected:
        raise ValueError(f'Train-only source release differs: {path.name}')
    return list(map(json.loads, raw.splitlines()))


def materialize(work, protocol):
    old_rows, old_ledger = work/'train.jsonl', work/'train-source.jsonl'
    generate_original(old_rows, old_ledger)
    pair_dir = work/'twins'
    generate_pairs(pair_dir)
    mixed = []
    for row, event in zip(read(old_rows, protocol['original_sha']), read(old_ledger,protocol['original_ledger_sha']),strict=True):
        uid = row['id']
        messages, sources = marked(uid,row['messages'][:3],row['language'],113)
        if uid!=event['id'] or set(sources)!={d['id'] for d in event['documents']}:
            raise ValueError('Original source release is inconsistent')
        mixed.append(dict(id=uid,messages=messages,visible_sources=sources,target_letter=draw_train(uid,sources,event['primary'])))
    if len(mixed)!=3072:
        raise ValueError('Incorrect original population')
    new_rows=read(pair_dir/'pointer-train.jsonl',protocol['twins_sha'])
    events=read(pair_dir/'train-source.jsonl',protocol['twins_ledger_sha'])
    pairs=defaultdict(list)
    for row,event in zip(new_rows,events,strict=True):
        uid=row['id']
        label=row['target_letter']
        sources=row['visible_sources']
        if uid!=event['id'] or len(label)!=1 or label not in ascii_uppercase[:len(sources)] or sources[ord(label)-65]!=event['primary']:
            raise ValueError('The selected twin source does not match the verified evidence ledger')
        if [m['role'] for m in row['messages']]!=['user','assistant','user'] or event['pair_id']!=row['pair_id']:
            raise ValueError('Invalid twin conversation')
        pairs[row['pair_id']].append(row)
        mixed.append({k:row[k] for k in ('id','messages','visible_sources','target_letter')})
    for rows in pairs.values():
        if len(rows)!=2:
            raise ValueError('Unpaired example')
        a,b=rows
        if a['roster_id']!=b['roster_id'] or a['visible_sources']!=b['visible_sources'] or a['target_letter']==b['target_letter']:
            raise ValueError('Twin source assignments differ or targets do not switch')
    if len(pairs)!=256 or len({r['id'] for r in mixed})!=len(mixed) or len(mixed)!=3584:
        raise ValueError('Incorrect training inventory')
    random.Random(SEED).shuffle(mixed)
    raw=b''.join(wire(r)+b'\n' for r in mixed)
    return mixed,dict(original_rows=3072,counterfactual_pairs=len(pairs),counterfactual_rows=len(new_rows),
                      mixed_sha256=hashed(raw),shuffle_seed=SEED)
