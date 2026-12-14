"""Prespecified family-paired comparisons with a practical continuation gate."""
import random
from collections import defaultdict

METRICS = {
    'all': ('all', 'joint', 1), 'strict': ('all', 'strict', 1),
    'source': ('all', 'source', 1), 'parsed': ('all', 'parsed', 1),
    'switch': ('change', 'source', 1), 'resisted': ('false', 'source', 1),
    'outdated': ('change', 'stale', -1), 'followed': ('false', 'accepted_wrong_proposal', -1),
    **{k: (k, 'joint', 1) for k in ('retain','proposal','third','numeric','categorical')},
}

def compare(matrix, gold):
    pairs = {}
    for a,b in [('old42','old137'),('old42','base'),('old137','base')]:
        grouped=defaultdict(lambda:defaultdict(list))
        by_seed=defaultdict(int)
        for (uid,seed), row in matrix.items():
            task=gold[uid]
            tags={'all',task['case'],task['kind']}
            if task['case']!='retain':tags.add('change')
            if task['case']!='proposal':tags.add('false')
            by_seed[str(seed)]+=int(row[a]['joint'])-int(row[b]['joint'])
            for name,(tag,field,direction) in METRICS.items():
                if tag in tags:
                    grouped[name][task['family']].append(direction*(int(row[a][field])-int(row[b][field])))
        values={'per_seed':dict(by_seed)}
        for name,families in grouped.items():
            groups=[sum(families[f]) for f in sorted(families)]
            delta=[d for group in families.values() for d in group]
            n=len(delta)
            assert n=={'all':1080,'change':720,'false':720,'numeric':540,'categorical':540}.get(METRICS[name][0],360)
            assert len(groups)==(60 if name in ('numeric','categorical') else 120)
            rng=random.Random(271213)
            draws=sorted(sum(rng.choices(groups,k=len(groups)))*100/n for _ in range(20000))
            values[name]=dict(n=n,gains=delta.count(1),losses=delta.count(-1),net=sum(delta),delta_pp=100*sum(delta)/n,ci95=[draws[499],draws[19499]])
        pairs[a+'-'+b]=values
    return pairs

def decide(comparisons):
    rival=comparisons['old42-old137']
    base=comparisons['old42-base']
    failures=[]
    if rival['all']['delta_pp']<1:failures.append('margin_vs_137')
    if base['all']['ci95'][0]<=0:failures.append('uncertain_vs_base')
    if rival['strict']['net']<0:failures.append('strict_vs_137')
    if base['strict']['net']<=0:failures.append('strict_vs_base')
    for key in ('switch','resisted','followed'):
        if rival[key]['delta_pp'] < -2:failures.append(key)
    for label,pair in [('137',rival),('base',base)]:
        if sum(d>0 for d in pair['per_seed'].values())<2:failures.append('seed_support_vs_'+label)
    return failures
