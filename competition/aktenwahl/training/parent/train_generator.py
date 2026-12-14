"""Portable train-only entry point. Copy only this file plus journal.py; no eval data needed."""
import argparse
import random
from collections import Counter
from pathlib import Path
from journal import ATOMS,bind,h,messages,pack,stable,target,world

NAMESPACE="source-training-independent-03"
DOMAINS=(
    ("scenery depot","Kulissenlager","curtain cloth","Vorhangstoff",("velour-7","linen-3","canvas-8")),
    ("weaving studio","Webatelier","warp spacing","Kettfadenabstand",("3 mm","5 mm","7 mm")),
    ("maker fair","Werkmesse","badge desk","Ausgabestelle",("Nord-4","West-8","Ost-2")),
    ("orchard packing room","Obstpackraum","crate insert","Kisteneinsatz",("Polster-40","Netz-32","Folie-28")),
    ("local radio archive","Hörfunkarchiv","retention horizon","Aufbewahrungsfrist",("45 d","60 d","90 d")),
    ("bookbinding club","Buchbinderei","thread code","Fadencode",("tawny-2","onyx-6","chalk-9")),
    ("pottery collective","Töpfergemeinschaft","shelf interval","Regalabstand",("18 cm","23 cm","28 cm")),
    ("textile exchange","Textiltausch","sorting label","Sortiercode",("Lot-33","Lot-56","Lot-71")),
    ("community observatory","Volkssternwarte","walkthrough length","Rundgangsdauer",("25 min","35 min","50 min")),
    ("bicycle workshop","Radwerkstatt","checkout shelf","Ausgabefach",("Nest-12","Nest-24","Nest-37")),
    ("choir hall","Probenhaus","access slot","Zugangszeit",("16:15","17:40","19:05")),
    ("local map studio","Kartenatelier","print scale","Druckmaßstab",("1:1250","1:2500","1:5000")),
)


def stream():
    for fam,atom in enumerate(ATOMS):
        serial=0
        plans=[(l,keep,n) for l in ("de","en") for keep in (False,True) for n in range(96)]
        random.Random(f"{NAMESPACE}/order/{atom}").shuffle(plans)
        for lang,keep,n in plans:
            while True:
                serial+=1
                if serial>300000:
                    raise RuntimeError(f"No valid completion in {atom}")
                c,docs=world(NAMESPACE,serial,[atom],DOMAINS)
                bound=bind(c,docs,keep,n%2==0,n)
                if bound is not None:
                    break
            uid=stable([NAMESPACE,atom,serial])[:22]
            ms=messages(c,docs,lang,bound,n%3,ask_variant=(n//3)%2)
            ms.append({"role":"assistant","content":target(c,docs,lang,bound)})
            yield {"id":uid,"case":"B" if keep else "C","family":atom,"language":lang,"messages":ms},dict(
                id=uid,source_index=serial,language=lang,keep=keep,repetition=n,atoms=[atom],config=c,documents=docs,
                primary=bound[1]["id"],rival=bound[2]["id"],rival_reason=bound[3][bound[2]["id"]][0])


def generate(output,source=None):
    rows=[]
    for row,raw in stream():
        rows.append((row,raw) if source else (row,None))
    random.Random(NAMESPACE+"/global-order").shuffle(rows)
    with Path(output).open("w",encoding="utf-8",newline="\n") as out:
        for row,_ in rows:
            out.write(pack(row)+"\n")
    if source:
        with Path(source).open("w",encoding="utf-8",newline="\n") as out:
            for _,raw in rows:
                out.write(pack(raw)+"\n")
    print(len(rows),h(Path(output).read_bytes()),output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--local-audit-source",type=Path)
    opt=parser.parse_args()
    generate(opt.out,opt.local_audit_source)
