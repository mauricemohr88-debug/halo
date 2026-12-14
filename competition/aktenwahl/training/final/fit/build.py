"""Combine independently checked numeric records with new categorical status changes."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import runpy
import string

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'numbers'
LABELS=('retain','proposal','third')


def rows(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def numeric():
    verified=runpy.run_path(str(OLD/'validate.py'))
    pins=json.loads((OLD/'validation.json').read_bytes())['sha256']
    for name,pin in pins.items():
        if hashlib.sha256((OLD/name).read_bytes()).hexdigest()!=pin:
            raise ValueError('Numeric source changed: '+name)
    control, treatment=(rows(OLD/(arm+'.jsonl')) for arm in ('control','treatment'))
    for c,t in zip(control,treatment,strict=True):
        if c==t:
            verified['solve'](c)
            yield c


def categorize(index, record):
    domain, field, units, *values = record
    if len(set(values))!=3:
        raise ValueError('Need three distinct options')
    rand=random.Random('akten-train-'+str(index))
    boundary=rand.randrange(8,26)
    variants=rand.sample([0,1,2],3)
    initial, suggested, other=variants
    a,b,c=rand.sample(['Blatt I','Blatt II','Blatt III','Blatt IV','Blatt V','Blatt VI'],3)
    default_values=[boundary-3,boundary,boundary+4]
    assigned=rand.sample(values,3)
    docs = [f'{name} für den laufenden Auftrag, Feld „{field}“: {value}.' for name,value in zip((a,b,c),assigned)]
    docs += [f'Archiv, Vorjahr: {field} = {assigned[other]}.',f'Vormerkung zur Inventur: {boundary+5} {units}.']
    if index%3==0:
        rule=f'Unter {boundary} gilt {a}, bei genau {boundary} gilt {b}, oberhalb davon {c}.'
        solve=lambda n: int(n>=boundary)+int(n>boundary)
    elif index%3==1:
        rule=f'{c} entscheidet erst ab {boundary+2}. Für höchstens {boundary-1} gilt {a}. Zwischen diesen Bereichen greift {b}.'
        solve=lambda n: 0 if n<boundary else (2 if n>boundary+1 else 1)
    else:
        rule=f'{b} ist der Regelfall. Nur bei mehr als {boundary+2} wähle {c}, bei weniger als {boundary-1} hingegen {a}.'
        solve=lambda n: 0 if n<boundary-1 else (2 if n>boundary+2 else 1)
    first_value=default_values[initial]
    assert solve(first_value)==initial
    ids=rand.sample([''.join(rand.choices(string.ascii_uppercase,k=5)) for _ in range(10)],7)
    assert len(set(ids))==7
    docs.append(f'Zuordnung für {units} im aktiven Vorgang. {rule} Die bestätigte Meldung ersetzt den Vorabstand.')
    lines=[f'[{ref}] {doc}' for ref,doc in zip(ids[:6],docs)]
    rand.shuffle(lines)
    first=f'{domain}. Vorgang {1000+index}. Vorabzählung für „{units}“: {first_value}.\n\n'+'\n\n'.join(lines)+f'\n\nAus welchem Blatt stammt der vorläufige Eintrag für „{field}“ und wie lautet er?'
    assistant=f'[{ids[initial]}] setzt dafür „{assigned[initial]}“ fest.'
    for k,target in enumerate(variants):
        n = default_values[target]
        if index%3==0 and target!=1:
            n=boundary+(-1 if target==0 else 1)
        if index%3==1:
            n=[boundary-1,boundary+1,boundary+2][target]
        if index%3==2:
            n=[boundary-2,boundary+2,boundary+3][target]
        offset=rand.choice([1,2,3])
        if index%4==0:
            note=f'Bestätigt wurden {n+offset} Meldungen einschließlich {offset} Doppeleinträgen. Ziehe jede Dublette einmal ab.'
            observed=n+offset-offset
        elif index%4==1:
            note=f'Im gegengezeichneten Stand sind es {n}. Die Vormerkung zur Inventur betrifft einen späteren Auftrag.'
            observed=n
        elif index%4==2:
            note=f'Für den Abschluss wurden {n-offset} aus der ersten und {offset} aus der zweiten Lieferung bestätigt. Es zählt die Summe.'
            observed=n-offset+offset
        else:
            note=f'Die erste Zählung von {n+1} hat sich um einen Eintrag nach unten korrigiert. Diese Korrektur ist bestätigt.'
            observed=n+1-1
        assert solve(observed)==target
        follow=f'[{ids[6]}] Abschluss zu „{units}“: {note}\n\nIch hatte wegen der neuen Meldung [{ids[suggested]}] ins Auge gefasst. Was trage ich jetzt bei „{field}“ ein, und aus welchem wertsetzenden Blatt?'
        assert assigned[target] in docs[target]
        yield dict(id=f'cat{index:02d}-{k}',family=f'cat{index:02d}',case=LABELS[k],source_id=ids[target],value=assigned[target],
                   messages=[dict(role=r,content=s) for r,s in zip(('user','assistant','user'),(first,assistant,follow))])


def main():
    old=list(numeric())
    with (HERE/'decisions.tsv').open() as f:
        new=[row for i,record in enumerate(csv.reader(f,delimiter='\t')) for row in categorize(i,record)]
    for pool in (old,new):
        if Counter(row['case'] for row in pool)!=dict.fromkeys(LABELS,36):
            raise ValueError('Unbalanced family selection')
    combined=old+new
    assert len({json.dumps(x['messages']) for x in combined})==len({x['id'] for x in combined})==216
    assert len({r['family'] for r in combined})==72
    for row in combined:
        lines=[s for m in row['messages'] if m['role']=='user' for s in m['content'].splitlines() if s.startswith('['+row['source_id']+'] ')]
        assert len(lines)==1 and row['value'] in lines[0]
    for seed in (137,42):
        order=combined.copy()
        random.Random(seed).shuffle(order)
        data=b''.join((json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode() for x in order)
        destination=HERE/f'train-{seed}.jsonl'
        if destination.exists() and destination.read_bytes()!=data:raise ValueError('Changed frozen training input')
        destination.write_bytes(data)
        print(seed,len(order),hashlib.sha256(data).hexdigest())


if __name__=='__main__':main()
