"""Secondary robustness check. Count one win per family and adjust for both adapters."""
from collections import Counter,defaultdict
from pathlib import Path
import json, random
def run():
    data=Path(__file__).with_name('case-scores.jsonl')
    rows=[json.loads(line) for line in data.read_bytes().splitlines()]
    result={}
    for metric in ('joint','strict'):
        totals=defaultdict(Counter)
        presentations=Counter()
        for row in rows:
            key=row['family']
            presentations[key,row['arm']]+=1
            totals[key][row['arm']]+=row[metric]
        assert len(totals)==120 and len(presentations)==360 and set(presentations.values())=={9}
        contrast={}
        for a,b in [('old137','base'),('old42','base'),('old42','old137')]:
            d=[totals[k][a]-totals[k][b] for k in sorted(totals)]
            clean=[(sum(d)-x)*100/(119*9) for x in d]
            rng=random.Random(271213)
            draws=sorted(sum(rng.choices(d,k=120))*100/1080 for _ in range(20000))
            stats=dict(leading=sum(x>0 for x in d),tied=d.count(0),trailing=sum(x<0 for x in d),
                       leave_one_family_out_pp=[min(clean),max(clean)],paired_delta_pp=sum(d)*100/1080)
            if b=='base':
                # Bonferroni for the two seed-to-base comparisons, within each metric.
                stats['paired_interval_97_5']=[draws[249],draws[19749]]
            contrast[a+'-'+b]=stats
        result[metric]=contrast
    print(json.dumps(result,sort_keys=True,indent=2))
if __name__=='__main__':run()
