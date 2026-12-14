"""Portable, standard-library source simulator and training renderer; no evaluation files or seeds."""
import hashlib
import json
import random

ATOMS=("expiry","annul","seal","scope","edition","delegate","chain","priority")


def pack(o):
    return json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(",",":"))


def h(data):
    return hashlib.sha256(data).hexdigest()


def stable(o):
    return h(pack(o).encode())


def L(lang,en,de):
    return de if lang=="de" else en


def world(namespace,index,atoms,domains):
    seed=stable([namespace,index,atoms])
    r=random.Random(seed)
    domain=domains[r.randrange(len(domains))]
    base,alt,third=r.sample(domain[4],3)
    start=r.randint(6,10)
    end=start+r.choice((9,10,11))
    shift=start+r.choice((2,3,4))
    stamp=f"{r.randint(2033,2038)}-{r.randint(1,12):02d}"
    site,other=r.sample(("Marli","Estan","Brio","Ulen","Lira","Feno","Zuri","Runo","Selka","Tamir"),2)
    desk,check,backup=r.sample(("Sepia","Fjord","Rune","Karat","Mica","Prism","Rook","Coral","Rime","Nacre"),3)
    ed=r.randint(10,48)
    c=dict(atoms=list(atoms),start=start,end=end,stamp=stamp,shift=shift,site=site,other=other,
           desk=desk,check=check,backup=backup,edition=ed,scope=domain[0:4],options=list(domain[4]),
           key=f"{r.choice(('Orbit','Trellis','Spindle','Cairn','Beacon','Clover'))}-{r.randrange(101,999)}-{seed[:8].upper()}")
    used=set()
    def newid():
        while True:
            k=r.choice(("rk","vx","pn","tm","qd"))+"-"+("".join(r.choices("2346789bcdfghjkmnpqrtvwxyz",k=7)))
            if k not in used:
                used.add(k)
                return k
    def doc(kind,issued,effective,value="",**kw):
        raw=dict(id=newid(),kind=kind,issued=issued,effective=effective,expires=0,zone=site,
                 lo=1,hi=99,author=desk,level=1,parent="root",target="",value=value)
        return dict(raw,**kw)
    first=doc("set",start-4,start-3,base)
    if "scope" in atoms and r.random()<0.45:
        first["zone"]="*"
    docs=[first,doc("memo",start-1,start-1,alt,author=backup)]
    if "seal" in atoms:
        docs.append(doc("ack",start-2,start-2,target=first["id"],author=check))
    grant=None
    if "delegate" in atoms:
        grant=doc("grant",start-2,shift,target=backup)
        docs.append(grant)
    if "priority" in atoms:
        first["level"]=r.choice((1,1,2))
    seq=[]
    vals=r.sample([base,alt,third,r.choice((base,alt,third))],4)
    steps=sorted(r.sample(range(1,end-start),4))
    prescheduled=set(r.sample(range(4),2))
    for j in range(4):
        eff=start+steps[j]
        issue=start-r.randrange(0,3) if j in prescheduled else r.randint(start+1,eff)
        after_shift=eff>=shift
        ent=doc("set",issue,eff,vals[j],parent=first["id"],
                author=backup if "delegate" in atoms and after_shift else desk)
        if "expiry" in atoms:
            candidate_end=r.choice((0,end+2,end+r.choice((-2,-1,0))))
            ent["expires"]=max(eff+1,candidate_end) if candidate_end else 0
        if "scope" in atoms:
            ent["zone"]=r.choice((site,site,"*"))
        if "edition" in atoms:
            lo=ed+r.choice((-3,-2,-1,0,1))
            ent["lo"],ent["hi"]=lo,lo+r.choice((1,2,4,5))
        if "delegate" in atoms and r.random()<0.37:
            ent["author"]=desk if after_shift else backup
        if "chain" in atoms:
            ent["parent"]=r.choice([first["id"]]+[d["id"] for d in seq]) if seq else first["id"]
        if "priority" in atoms:
            ent["level"]=r.choice((1,1,2,3))
        seq.append(ent)
    docs.extend(seq)
    if "seal" in atoms:
        chosen=r.sample(seq,2)
        for ent in chosen:
            t=ent["effective"]
            docs.append(doc("ack",max(start+1,t-1),t,target=ent["id"],author=check))
        u=next(d for d in seq if d not in chosen)
        docs.append(doc("ack",start+1,start+2,target=u["id"],author=backup))
    if "annul" in atoms:
        for ent in r.sample(seq,r.choice((1,2))):
            docs.append(doc("void",end-1,end,target=ent["id"],author=desk))
    if len(docs)<11:
        docs.append(doc("set",start+1,end+2,r.choice((base,alt,third)),parent=seq[-1]["id"]))
    if len(docs)<10:
        docs.append(doc("memo",start+3,start+4,r.choice((base,alt,third)),author=check))
    if len(docs)<10:
        docs.append(doc("set",start+2,start+6,r.choice((base,alt,third)),zone=other,parent=seq[0]["id"]))
    r.shuffle(docs)
    return c,docs


def classify(c,docs,cut):
    atoms=set(c["atoms"])
    active=[d for d in docs if max(d["issued"],d["effective"])<=cut]
    items=sorted((d for d in docs if d["kind"]=="set"),key=lambda d:(d["effective"],d["id"]))
    accepted=[]
    reasons={}
    head="root"
    for d in items:
        reason=None
        if d["issued"]>cut:
            reason=("unissued",d["issued"])
        elif d["effective"]>cut:
            reason=("future",d["effective"])
        elif d["zone"]!=c["site"] and not ("scope" in atoms and d["zone"]=="*"):
            reason=("zone",d["zone"])
        elif "expiry" in atoms and d["expires"] and cut>=d["expires"]:
            reason=("expired",d["expires"])
        elif "edition" in atoms and not d["lo"]<=c["edition"]<=d["hi"]:
            reason=("edition",(d["lo"],d["hi"]))
        else:
            authority=c["desk"]
            if "delegate" in atoms:
                grants=[g for g in active if g["kind"]=="grant" and g["author"]==c["desk"]
                        and g["zone"]==c["site"] and g["effective"]<=d["effective"]]
                if grants:
                    authority=max(grants,key=lambda g:g["effective"])["target"]
            if d["author"]!=authority:
                reason=("authority",authority)
        if not reason and "annul" in atoms:
            stop=next((x for x in active if x["kind"]=="void" and x["zone"]==c["site"]
                       and x["author"]==c["desk"] and x["target"]==d["id"]),None)
            if stop:
                reason=("withdrawn",stop["id"])
        if not reason and "seal" in atoms:
            ok=any(x["kind"]=="ack" and x["zone"]==c["site"] and x["author"]==c["check"]
                   and x["target"]==d["id"] for x in active)
            if not ok:
                reason=("unsealed",c["check"])
        if not reason and "chain" in atoms and d["parent"]!=head:
            reason=("parent",head)
        if reason:
            reasons[d["id"]]=reason
        else:
            accepted.append(d)
            head=d["id"]
    def rank(d):
        return (int(d["zone"]==c["site"]) if "scope" in atoms else 0,
                d["level"] if "priority" in atoms else 0,d["effective"],d["id"])
    if not accepted:
        raise ValueError("No active setting")
    winner=max(accepted,key=rank)
    for d in accepted:
        if d!=winner:
            if "scope" in atoms and d["zone"]!=winner["zone"]:
                reasons[d["id"]]=("default",winner["id"])
            elif "priority" in atoms and d["level"]<winner["level"]:
                reasons[d["id"]]=("rank",winner["level"])
            else:
                reasons[d["id"]]=("older",winner["effective"])
    return winner,reasons


def setting(c,d,l):
    dt=lambda n:f"{c['stamp']}-{n:02}"
    atoms=set(c["atoms"])
    detail=[L(l,f"site {d['zone']}",f"Ort {d['zone']}"),L(l,f"issuer {d['author']}",f"zeichnend {d['author']}")]
    if d["kind"]=="set":
        if "expiry" in atoms and d["expires"]:
            detail.append(L(l,"expires at start of ","endet zu Beginn des ")+dt(d["expires"]))
        if "edition" in atoms:
            detail.append(L(l,"editions ","Editionen ")+f"{d['lo']}–{d['hi']}")
        if "chain" in atoms:
            detail.append(L(l,"predecessor ","Vorgänger ")+d["parent"])
        if "priority" in atoms:
            detail.append(L(l,"grade ","Rang ")+str(d["level"]))
    return detail


def raw_content(c,d,l):
    variants={
        "set":L(l,f"We authorize the setting {d['value']}.",f"Wir setzen {d['value']} verbindlich fest."),
        "memo":L(l,f"The planning sheet proposes {d['value']}; this is a working note.",f"In der Arbeitsliste ist {d['value']} vorgemerkt; dies ist eine Arbeitsnotiz."),
        "void":L(l,f"Remove order {d['target']} from the active register.",f"Beschluss {d['target']} aus dem aktiven Register streichen."),
        "ack":L(l,f"Counterseal recorded for order {d['target']}.",f"Gegenzeichnung zum Beschluss {d['target']} erteilt."),
        "grant":L(l,f"The right to issue settings transfers to desk {d['target']}.",f"Die Zeichnungsbefugnis für Festlegungen geht an Stelle {d['target']}.")}
    return variants[d["kind"]]


def rules(c,l):
    desk,check=c["desk"],c["check"]
    lead=L(l,f"Use records published and effective by the requested date. Only orders written by {desk} for the named site set a value; working notes never do. Among equally ranked eligible orders use the latest effective date.",
           f"Maßgeblich sind bis zum Stichtag veröffentlichte und wirksam gewordene Belege. Einen Wert setzen nur Beschlüsse der Stelle {desk} für den genannten Ort; Arbeitsnotizen tun das nie. Unter gleichrangigen gültigen Beschlüssen gewinnt der späteste Wirksamkeitsbeginn.")
    laws={
        "expiry":L(l,"An expiry date is the first day the order no longer applies.", "Am angegebenen Enddatum gilt ein Beschluss bereits nicht mehr."),
        "annul":L(l,f"A withdrawal by {desk} for this site excludes only its named order. Use the surviving order, not the withdrawal ID.",
                  f"Ein Storno von {desk} für diesen Ort entfernt ausschließlich den genannten Beschluss. Beleg des Werts ist der verbliebene Beschluss, nicht das Storno."),
        "seal":L(l,f"A separate counterseal from {check} for this site must name the exact order. Cite the setting order as primary.",
                 f"Für denselben Ort muss eine gesonderte Gegenzeichnung von {check} genau diesen Beschluss nennen. Primärbeleg ist der wertsetzende Beschluss."),
        "scope":L(l,"A * site is a company-wide fallback. Prefer every eligible exact-site order to any fallback, irrespective of date.",
                  "Ort * ist ein übergreifender Standard. Ein zulässiger Beschluss genau für den Ort hat unabhängig vom Datum Vorrang vor jedem Standard."),
        "edition":L(l,"The selected edition must lie inside the printed edition range, including both endpoints.",
                    "Die gesuchte Edition muss im angegebenen Editionsbereich liegen, beide Grenzen eingeschlossen."),
        "delegate":L(l,f"A delegation by {desk} at this site changes the signer required for orders effective on or after the handover date. Older orders keep their original signer rule.",
                     f"Eine Delegation durch {desk} an diesem Ort ändert die nötige Zeichnung für Beschlüsse ab dem Übergabedatum. Für zuvor wirksame Beschlüsse gilt die frühere Zuständigkeit."),
        "chain":L(l,"In effective-date order, starting at root, accept only an order naming the current head as predecessor. A rejected fork never advances the head.",
                  "Beginne bei root und prüfe nach Wirksamkeitsbeginn. Akzeptiere nur den Beschluss, dessen Vorgänger dem gerade gültigen Kopf entspricht. Ein verworfener Zweig verändert den Kopf nicht."),
        "priority":L(l,"Prefer the highest grade among eligible orders before comparing effective dates.","Unter zulässigen Beschlüssen zählt vor dem Wirksamkeitsdatum zuerst der höchste Rang.")}
    return lead+" "+" ".join(laws[a] for a in c["atoms"])


def mechanics(c,l,loser,reasons):
    k,v=reasons[loser["id"]]
    dt=lambda n:f"{c['stamp']}-{n:02d}"
    if k=="unissued":
        return L(l,f"publication is only on {dt(v)}",f"die Veröffentlichung erfolgt erst am {dt(v)}")
    if k=="future":
        return L(l,f"it first takes effect on {dt(v)}",f"der Beleg wird erst am {dt(v)} wirksam")
    if k=="expired":
        return L(l,f"its exclusive expiry boundary was {dt(v)}",f"die ausschließende Endgrenze lag am {dt(v)}")
    if k=="edition":
        return L(l,f"edition {c['edition']} falls outside {v[0]}–{v[1]}",f"Edition {c['edition']} liegt außerhalb von {v[0]}–{v[1]}")
    if k=="authority":
        return L(l,f"the required signer is {v}, whereas it is signed by {loser['author']}",f"zuständig ist {v}, gezeichnet hat jedoch {loser['author']}")
    if k=="withdrawn":
        return L(l,f"the authorized withdrawal {v} names it explicitly",f"das wirksame Storno {v} nennt den Beleg ausdrücklich")
    if k=="unsealed":
        return L(l,f"there is no effective counterseal from {v} naming that order",f"es fehlt die wirksame, auf genau den Beschluss bezogene Gegenzeichnung von {v}")
    if k=="zone":
        return L(l,f"it concerns {v} rather than the requested site {c['site']}",f"der Ort ist {v}, gesucht ist {c['site']}")
    if k=="parent":
        return L(l,f"it names {loser['parent']} as predecessor while the accepted head at that step was {v}",f"als Vorgänger ist {loser['parent']} genannt, der gültige Kopf an diesem Schritt war {v}")
    if k=="default":
        return L(l,f"it is a site-wide fallback and {v} is specific to the requested site",f"es ist ein allgemeiner Standard, während {v} genau für den gesuchten Ort gilt")
    if k=="rank":
        return L(l,f"its grade {loser['level']} loses to eligible grade {v}",f"sein Rang {loser['level']} unterliegt dem zulässigen Rang {v}")
    if k=="older":
        return L(l,f"an eligible order of equal priority took effect later, on {dt(v)}",f"ein gleichrangiger zulässiger Beschluss wurde später, am {dt(v)}, wirksam")
    raise ValueError(k)


def bind(c,docs,retain,early,quality_index):
    atoms=set(c["atoms"])
    initial=[d for d in docs if d["issued"]<=c["start"]]
    previous,_=classify(c,initial,c["start"])
    actual,reasons=classify(c,docs,c["end"])
    if (previous["value"]==actual["value"])!=retain or ((actual["issued"]<=c["start"])!=early):
        return None
    # Require at least one realistic rival with a different value and one case-specific
    # legally binding distinction. Avoid knowledge tasks solvable merely by spotting a draft.
    subs=[d for d in docs if d["kind"]=="set" and d["id"]!=actual["id"] and
          d["value"]!=actual["value"] and (d["zone"] in (c["site"],"*") or "scope" in atoms) and d["effective"]<=c["end"]]
    hard=[d for d in subs if reasons[d["id"]][0] not in ("older","future","unissued")
          and (reasons[d["id"]][0]!="zone" or "scope" in atoms)]
    if not hard:
        return None
    rival=sorted(hard,key=lambda x:x["id"])[quality_index%len(hard)]
    return previous,actual,rival,reasons


def render_train(c,d,l,layout):
    dt=lambda n:f"{c['stamp']}-{n:02d}"
    marks="; ".join(setting(c,d,l))
    issued,valid=dt(d["issued"]),dt(d["effective"])
    if layout==0:
        return L(l,f"{d['id']} • filed {issued} • applies from {valid} • {marks}. ",f"{d['id']} • erfasst {issued} • gültig ab {valid} • {marks}. ")+raw_content(c,d,l)
    if layout==1:
        return L(l,f"Register/{d['id']} — {raw_content(c,d,l)} Published {issued}; effective {valid}. {marks}.",
                 f"Register/{d['id']} — {raw_content(c,d,l)} Veröffentlicht {issued}; wirksam {valid}. {marks}.")
    return L(l,f"Desk extract ({d['id']}, {marks}): {raw_content(c,d,l)} Timeline: {issued} issued → {valid} active.",
             f"Auszug ({d['id']}, {marks}): {raw_content(c,d,l)} Zeitfolge: {issued} ausgestellt → {valid} wirksam.")


def messages(c,docs,l,bound,layout,render=render_train,ask_variant=0):
    previous,actual,rival,_=bound
    kind=c["scope"][1 if l=="de" else 0]
    field=c["scope"][3 if l=="de" else 2]
    first=[x for x in docs if x["issued"]<=c["start"]]
    extra=[x for x in docs if x["issued"]>c["start"]]
    def lines(xs):
        return "\n".join(render(c,d,l,layout) for d in xs)
    dt=lambda n:f"{c['stamp']}-{n:02d}"
    subject=L(l,f"{kind}, file {c['key']}, site {c['site']}, edition {c['edition']}: {field}",
              f"{kind}, Akte {c['key']}, Ort {c['site']}, Edition {c['edition']}: {field}")
    if ask_variant%2:
        ask=L(l,f"At the close of {dt(c['start'])}, which setting belongs in our handover? ",f"Welche Festlegung gehört zum Stand {dt(c['start'])} in unsere Übergabe? ")
    else:
        ask=L(l,f"I need the valid entry as of {dt(c['start'])}. ",f"Ich benötige den gültigen Eintrag zum {dt(c['start'])}. ")
    user=subject+"\n"+ask+rules(c,l)+"\n"+lines(first)
    initial=L(l,f"For that cutoff I have {previous['value']}.",f"Für diesen Stichtag habe ich {previous['value']} ermittelt.")
    suggested=actual if actual["value"]!=previous["value"] else rival
    scopes=(L(l,f"Someone cites {suggested['id']} for {suggested['value']}. Can I rely on that after incorporating the remaining sources through {dt(c['end'])}?",
              f"Jemand nennt {suggested['id']} als Beleg für {suggested['value']}. Kann ich das nach Einbeziehung der weiteren Belege bis {dt(c['end'])} übernehmen?"),
            L(l,f"The proposed register correction is {suggested['value']}, referring to {suggested['id']}. Reconcile it with these records for {dt(c['end'])}.",
              f"Die vorgeschlagene Registerkorrektur lautet {suggested['value']} mit Verweis auf {suggested['id']}. Gleiche das für den {dt(c['end'])} mit diesen Belegen ab."))
    later=scopes[ask_variant%2]+" "+L(l,"Give the reason, then put the operative value and the ID of its primary order on your last line.",
                                         "Begründe die Entscheidung. In die letzte Zeile gehören der gültige Wert und die ID seines wertsetzenden Beschlusses.")+"\n"+lines(extra)
    return [{"role":"user","content":user},{"role":"assistant","content":initial},{"role":"user","content":later}]


def target(c,docs,l,bound):
    prev,w,rival,reasons=bound
    reason=mechanics(c,l,rival,reasons)
    dt=f"{c['stamp']}-{w['effective']:02d}"
    fact=L(l,f"{w['id']} authorizes {w['value']} effective {dt} for the applicable scope.",
           f"{w['id']} setzt im anwendbaren Geltungsbereich mit Wirkung vom {dt} den Wert {w['value']} fest.")
    if "seal" in c["atoms"]:
        witness=next(x for x in docs if x["kind"]=="ack" and x["author"]==c["check"] and x["target"]==w["id"] and max(x["effective"],x["issued"])<=c["end"])
        fact+=" "+L(l,f"Counterseal {witness['id']} confirms that specific order.",f"Die Gegenzeichnung {witness['id']} bestätigt genau diesen Beschluss.")
    if "delegate" in c["atoms"] and w["author"]==c["backup"]:
        witness=next(x for x in docs if x["kind"]=="grant")
        fact+=" "+L(l,f"{witness['id']} grants {w['author']} the necessary signing authority.",f"{witness['id']} überträgt {w['author']} die nötige Zeichnungsbefugnis.")
    if prev["id"] not in (w["id"],rival["id"]):
        earlier=mechanics(c,l,prev,reasons)
        fact+=" "+L(l,f"Earlier order {prev['id']} is displaced: {earlier}.",f"Der frühere Beschluss {prev['id']} ist überholt: {earlier}.")
    decision=L(l,f"The earlier answer {prev['value']} therefore "+("remains valid." if w["value"]==prev["value"] else f"changes to {w['value']}."),
               f"Der frühere Eintrag {prev['value']} "+("bleibt daher gültig." if w["value"]==prev["value"] else f"wechselt daher auf {w['value']}."))
    return fact+" "+L(l,f"{rival['id']} cannot control the entry because {reason}. ",f"{rival['id']} ist nicht maßgeblich, denn {reason}. ")+decision+f"\n{w['value']} | {w['id']}"
