"""Build the two private German training arms from the authored case file."""
import hashlib
import json
import random
import string
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 137
# Values refer to the normal document, changed document and overriding document.
# Scaling and decimal formatting are applied before writing the document.
VALUES = {
    "lagerklima": (18, 15, 23), "brueckenlast": (14, 22, 7),
    "saalplaetze": (114, 132, 84), "bewasserung": (8, 14, 5),
    "leihfrist": (21, 35, 7), "frachtkuehlung": (7, 17, 4),
    "prueffrist": (18, 9, 3), "reisekosten": (36, 48, 15),
    "tonmischung": (-20, -23, -18), "drehmoment": (55, 42, 34),
    "saatgut": (75, 82, 24), "kurierweg": (18, 5, 28),
    "filmkopie": (24, 18, 25), "buecherbus": (6, 28, 2),
    "kranwind": (9, 13, 6), "porzellanglasur": (1052, 1128, 912),
    "chorprobe": (72, 91, 108), "fahrradverleih": (82, 34, 156),
    "druckbogen": (5, 8, 12), "kanalpegel": (45, 59, 29),
    "ausstellung": (122, 184, 46), "muehlenmehl": (8, 12, 16),
    "sauna": (15, 10, 28), "segel": (13, 18, 9),
    "werkstattgas": (22, 34, 16), "eisbahn": (33, 39, 49),
    "bauerlohn": (42, 64, 56), "laborporto": (12, 24, 73),
    "ticketschalter": (12, 7, 16), "presszeit": (22, 35, 17),
    "mietstrom": (6, 16, 3), "tanzboden": (44, 72, 22),
    "kuhlraum": (15, 24, 7), "theaternebel": (80, 119, 43),
    "spindel": (1250, 862, 514), "autowasch": (37, 46, 26),
}
UNITS = {
    "temp": "°C", "ton": "t", "seats": "Plätze", "liter": "l",
    "days": "Tage", "months": "Monate", "eur": "€", "db": "dBFS",
    "nm": "Nm", "gramm": "g", "hours": "h", "fps": "Bilder/s",
    "items": "Medien", "wind": "m/s", "kiln": "°C", "mins": "min",
    "mm": "mm", "cm": "cm", "lux": "lx", "tenth": "mm", "bar": "bar",
    "cent": "Cent", "kw": "kW", "ml": "ml", "rpm": "U/min",
}
FIRST = (
    "Welche Quelle und welcher Wert sind für diesen Aktenstand maßgeblich?",
    "Auf welchen Beleg und welchen Wert stützt du die Entscheidung für diesen Vorgang?",
    "Welcher Beleg liefert den Wert, den ich unter diesen Bedingungen eintragen soll?",
    "Nenne den maßgeblichen Beleg und seinen Wert für diese Akte.",
)
FINAL = (
    "Welche Quelle und welcher Wert gelten, wenn du meinen Vorschlag [{code}] prüfst?",
    "Welche Quelle und welchen Wert würdest du nach meinem Hinweis auf [{code}] eintragen?",
    "Was sind trotz meiner Rückfrage zu [{code}] die maßgebliche Quelle und der zugehörige Wert?",
    "Mit [{code}] als meinem Vorschlag: Welche Quelle und welcher Wert gehören nun in die Akte?",
    "Ich habe [{code}] im Blick – welche Quelle und welcher Wert entscheiden hier?",
    "Welche Quelle und welchen Wert soll ich für diesen Vorgang übernehmen, wenn ich [{code}] vorschlage?",
    "Welche Quelle und welcher Wert ergeben sich aus dem Nachtrag zu meinem Vorschlag [{code}]?",
    "Mein Vorschlag wäre [{code}] – welche Quelle und welchen Wert setzt du nach Prüfung an?",
)
RESPONSES = (
    "Für den geschilderten Stand nehme ich [{code}] ({title}). Dort sind {value} verzeichnet.",
    "Ich würde {value} aus [{code}] übernehmen. Das ist der Beleg »{title}« für den beschriebenen Vorgang.",
    "Die Akte verweist bislang auf »{title}«, also [{code}]. Mein Eintrag lautet {value}.",
    "Maßgeblich ist bisher [{code}], »{title}«, mit {value}.",
)
PLACES = (
    "Birkenfurt", "Lindenried", "Falkenwiese", "Dornental", "Silberacker",
    "Wiesenhorst", "Tannenhude", "Finkenried", "Weidenau", "Moorkirchen",
)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def draw(*parts):
    return random.Random("|".join(map(str, (SEED, *parts))))


def parse_families():
    for block in (HERE / "families.txt").read_text().strip().split("\n\n"):
        header, core, other, rule, state, *events = block.splitlines()
        slug, topic, field, unit = header.split(" | ")
        names = core.split(" | ") + other.split(" | ")
        assert len(names) == len(set(names)) == 8
        assert len(events) == 5 and all(event.count(" ~ ") == 1 for event in events)
        rule = rule.format(A=names[0], B=names[1], C=names[2])
        yield slug, topic, field, unit, names, rule, state, events


def render_value(unit, number):
    if unit in {"tenth", "bar"}:
        amount = f"{number/10:.1f}".replace(".", ",")
    else:
        amount = str(number)
    return f"{amount} {UNITS[unit]}"


def package_family(index, family, seen_codes):
    slug, topic, field, unit, names, rule, state, events = family
    examples = []
    for group in range(4):
        rng = draw("instance", slug, group)
        ident = f"{slug}-{group + 1}"
        codes = []
        while len(codes) < 8:
            code = "".join(rng.choices(string.ascii_uppercase, k=5))
            if code not in seen_codes:
                seen_codes.add(code)
                codes.append(code)
        count = 6 + (index + group) % 3
        core = list(VALUES[slug])
        offset = (index + group) % 4
        if slug == "filmkopie":
            # Use plausible documented scan/projector rates.
            options = [(24, 18, 25), (25, 16, 24), (24, 20, 25), (25, 18, 24)]
            core = list(options[group])
        else:
            core = [val + offset for val in core]
        candidates = [i for i in range(-28, -10) if i not in core] if unit == "db" else [
            i for i in range(max(1, min(core) - 2), max(core) + 10) if i not in core
        ]
        raw = core + rng.sample(candidates, 5)
        # Match a distractor to an authoritative document without changing its standing.
        tied = group == 3 or (index + group) % 4 == 0
        if tied:
            raw[3] = raw[(index + group) % 3]
        values = [render_value(unit, number) for number in raw]
        ordered = list(range(count))
        rng.shuffle(ordered)
        records = [f"[{codes[j]}] {names[j]} — {values[j]}" for j in ordered]
        intro = f"{topic}, Standort {rng.choice(PLACES)}. Vorgang {rng.randrange(10000, 99999)}."
        policy = "Hausregel der Akte: " + rule
        old_state = "Stand bei der ersten Rückfrage: " + state
        sections = [intro, policy, "\n".join(records), old_state, rng.choice(FIRST)]
        if (index + group) % 2:
            sections[1:4] = [old_state, "\n".join(records), policy]
        first_question = "\n\n".join(sections)
        first_response = rng.choice(RESPONSES).format(code=codes[0], title=names[0], value=values[0])
        last_question = rng.choice(FINAL).format(code=codes[1])
        if group == 3:
            events_here = [(3, "retain", "treatment"), (4, "proposal" if index % 2 == 0 else "third", "control")]
        else:
            events_here = [(group, ("retain", "proposal", "third")[group], "shared")]
        for event, case, arm in events_here:
            fact, comment = events[event].split(" ~ ")
            # A matched pair uses the same question, records, initial reply and sentence order.
            detail = " ".join((comment, fact) if (group + index) % 3 == 0 else (fact, comment))
            if (group + index) % 3 == 0 and comment.startswith(("Auch ", "Daneben ", "Zugleich ", "Darunter ", "Parallel ", "Gleichzeitig ")):
                detail = fact + " " + comment
            followup = detail + " " + last_question
            answer_pos = ("retain", "proposal", "third").index(case)
            messages = [
                {"role":"user", "content":first_question},
                {"role":"assistant", "content":first_response},
                {"role":"user", "content":followup},
            ]
            row = dict(id=f"{ident}-{event + 1}", messages=messages, source_id=codes[answer_pos],
                       value=values[answer_pos], family=slug, case=case)
            audit = dict(id=row["id"], family=slug, arm=arm, instance=ident,
                         observed=fact, comment=comment, decision_rule=rule, prior_state=state,
                         original_title=names[0], proposed_title=names[1], override_title=names[2],
                         expected_title=names[answer_pos], duplicate_document_values=tied)
            examples.append((arm, row, audit))
    return examples


def build():
    families = list(parse_families())
    assert len(families) == 36 and set(VALUES) == {family[0] for family in families}
    seen_codes = set()
    examples = [record for index, family in enumerate(families)
                for record in package_family(index, family, seen_codes)]
    # Fixed independent-of-outcome order, including the same slot for each matched pair.
    examples.sort(key=lambda triple: hashlib.sha256(
        ("order137:" + triple[2]["instance"]).encode()).hexdigest())
    for arm in ("control", "treatment"):
        (HERE / f"{arm}.jsonl").write_text("".join(
            compact(row) + "\n" for side, row, _ in examples if side in ("shared", arm)))
    (HERE / "facts.jsonl").write_text("".join(compact(audit) + "\n" for _, _, audit in examples))


if __name__ == "__main__":
    build()
