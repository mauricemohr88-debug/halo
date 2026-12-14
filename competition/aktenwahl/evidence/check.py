"""Recompute the original paired analysis from archived outputs and fixed semantic judgments."""
from pathlib import Path
import json,re,hashlib,sys,gzip
from collections import Counter,defaultdict
N=Path(__file__).resolve().parent
E=N.parent/'evaluation'
sys.path.insert(0,str(E))
import evaluate_records as judge
ARMS=('base','old137','old42')
SEEDS=judge.SEEDS
def wire(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def rows(path):return [json.loads(v) for v in path.read_bytes().splitlines()]
def read(path):return json.loads(path.read_bytes())
def save(path,data):
    if path.read_bytes()!=data:raise ValueError('Mismatch in '+path.name)
prompt={r['id']:r for r in rows(E/'prompts.jsonl')}
gold={r['id']:r for r in rows(E/'key.jsonl')}
def candidates():
    for r in json.loads(gzip.decompress((E/'outputs.json.gz').read_bytes())):
        k=gold[r['id']];q=prompt[r['id']]['messages'][0]['content'].splitlines()[-1]+'\n'+prompt[r['id']]['messages'][-1]['content']
        mapping=r['mapping']
        text=r['final'] or ''
        # Restore the original document codes to blind the annotator to relabeling and
        # consolidate identical answer variants without assuming that runs are independent.
        def substitute(match):return mapping.get(match.group().upper(),match.group())
        decoded=re.sub(r'(?<![A-Za-z])[A-Za-z]{5}(?![A-Za-z])',substitute,text)
        source,value=judge.parse(text)
        known=mapping.get(source,'')
        valid=r['status']=='ok'
        accepted={judge.normalize(v) for v in [k['value'],*k['aliases']]}
        exact=valid and value in accepted
        packet=None
        if valid and not exact and text.strip():
            mode='value' if known and not any(code in value.upper() for code in mapping) else 'unparsed'
            response=value if mode=='value' else decoded
            token=sha(wire([k['id'],mode,response]))[:20]
            packet=dict(token=token,mode=mode,response=response,visible_ids=sorted(mapping.values()),expected_value=k['value'],aliases=k['aliases'],question=q)
        yield r,k,known,exact,packet
def blind():
    blinded={p['token']:p for _,_,_,_,p in candidates() if p}
    save(N/'blind-values.jsonl',b''.join(wire(blinded[t])+b'\n' for t in sorted(blinded)))
    print('Anonymous grades needed',len(blinded))
from selection import compare as contrasts, decide

def score():
    grades={v['token']:v for v in rows(N/'verdicts.jsonl')}
    assert set(grades)=={v['token'] for v in rows(N/'blind-values.jsonl')}
    t=defaultdict(lambda:defaultdict(Counter));mat=defaultdict(dict);observed=[]
    for r,k,s,exact,p in candidates():
        a=r['side'];source=s;ok=exact
        if p:
            grade=grades[p['token']]
            ok=grade['value_correct']
            if p['mode']=='unparsed':
                source=grade['claimed_source']
                assert not source or (source in p['visible_ids'] and source in p['response'].upper())
        correct=r['status']=='ok' and source==k['source_id']
        valid=r['status']=='ok'
        text=(r['final'] or '').strip()
        literal=valid and bool(re.fullmatch(r'Quelle: \[[A-Z]{5}\]\nWert: [^\n]+',text))
        old,=judge.REFERENCE.findall(prompt[r['id']]['messages'][1]['content'])
        assert old!=k['proposed_source_id']
        flags=dict(n=1,stale=valid and source==old and old!=k['source_id'],literal=literal,parsed=valid and bool(judge.parse(text)[0]),source=correct,value=ok,joint=correct and ok,strict=exact and s==k['source_id'],complete=valid,
                   accepted_wrong_proposal=valid and not correct and source==k['proposed_source_id'])
        mat[(r['id'],r['seed'])][a]=flags
        for g in ('all',k['case'],'s'+str(r['seed'])):t[g][a].update(flags)
        if k['case']!='retain':t['change'][a].update(flags)
        if k['case']!='proposal':t['false'][a].update(flags)
        t[k['kind']][a].update(flags)
        observed.append(dict(original=old,proposed=k['proposed_source_id'],id=r['id'],family=k['family'],case=k['case'],arm=a,seed=r['seed'],selected=source,expected=k['source_id'],**flags))
    assert len(mat)==3*len(gold)
    strict=read(N/'strict.json')
    for a in ARMS:
        assert t['all'][a]['n']==3*len(gold) and t['all'][a]['strict']==strict[a]['correct']
    pairs=contrasts(mat,gold)
    failed=decide(pairs)
    accept=not failed
    result=dict(failed=failed,tables=t,paired=pairs,switch=accept,distinct_files=len(gold),independent_clusters=len(gold)//3,counts_per_model=len(gold)*3)
    save(N/'score.json',wire(result)+b'\n')
    save(N/'case-scores.jsonl',b''.join(wire(r)+b'\n' for r in observed))
    print(dict(t['all']),pairs['old42-old137']['all'],pairs['old42-base']['all'],accept)

if __name__=="__main__":
    blind()
    score()
    print("All saved labels, outcomes and paired comparisons match.")
