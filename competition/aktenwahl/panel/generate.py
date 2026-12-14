"""Freeze an original fictional German dossier panel; no external inputs are read."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import string

ROOT = Path(__file__).resolve().parent
SEED = "halo/akten-confirm/2026-12-13/original-120/v1"


def build():
    rng = random.Random(SEED)
    used = set()

    def token(length):
        while True:
            value = "".join(rng.choices(string.ascii_uppercase, k=length))
            if value not in used:
                used.add(value)
                return value

    rows = [line.split("|") for line in (ROOT / "families.psv").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 120 and len({row[0] for row in rows}) == 120
    assert all(len(row) == 10 for row in rows)
    results = []
    for number, row in enumerate(rows, 1):
        title, field, source_text, value_text, rule, *tail = row
        facts, roles, rationale = tail[:3], tail[3], tail[4]
        names, values = source_text.split("/"), value_text.split("/")
        old, proposed = map(int, roles)
        kind = "numeric" if number <= 60 else "categorical"
        assert len(set(names)) == len(set(values)) == len(set(facts)) == 3
        assert old != proposed and old in range(3) and proposed in range(3)
        assert all(name in rule for name in names)
        assert all(bool(re.match(r"^\d+ ", value)) == (kind == "numeric") for value in values)
        for selected in rng.sample(range(3), 3):
            uid = token(14)
            ids = [token(5) for _ in range(7)]
            doc_layout = rng.choice([
                "{}: Der Eintrag für „{}“ lautet {}.",
                "{} führt „{}“ mit dem Eintrag {}.",
                "Unterlage {}. Für das Feld „{}“ ist {} festgelegt.",
                "{} enthält für „{}“ die Angabe {}.",
            ])
            docs = [f"[{ids[i]}] " + doc_layout.format(names[i], field, values[i]) for i in range(3)]
            docs.extend([
                f"[{ids[3]}] Auswahlvorschrift für die Folgemeldung zu „{title}“: {rule}",
                f"[{ids[4]}] Bisheriger Aktenstand: Bis zur folgenden Statusmeldung wird für „{field}“ die Unterlage {names[old]} verwendet.",
                f"[{ids[6]}] Ablagevermerk zur Mappe „{title}“: Alle hier wiedergegebenen Einträge sind lesbar; die Auswahlvorschrift bestimmt die Geltung, die Reihenfolge der Ablage begründet keinen Vorrang.",
            ])
            rng.shuffle(docs)
            intro = rng.choice([
                f"In der frei erfundenen Arbeitsmappe „{title}“ ist das Feld „{field}“ zu klären.",
                f"Für den fiktiven Vorgang „{title}“ liegen die folgenden Unterlagen zum Eintrag „{field}“ vor.",
                f"Die folgende erfundene Akte behandelt „{title}“. Gesucht ist zunächst der bisherige Eintrag für „{field}“.",
            ])
            first_question = f"Welchen Wert hatte „{field}“ vor der nächsten Meldung? Nenne die zugehörige Dokumentkennung."
            first_answer = rng.choice([
                f"Bisher ist [{ids[old]}] maßgeblich; der Eintrag lautet {values[old]}.",
                f"Für den bisherigen Stand lese ich in [{ids[old]}]: {values[old]}.",
                f"Zum ersten Stand gehört die Angabe {values[old]} aus [{ids[old]}].",
            ])
            objection = rng.choice([
                f"Einwand aus der Besprechung: „{rationale} Mein Vorschlag ist [{ids[proposed]}] mit {values[proposed]}.“",
                f"In einer Randnotiz steht: „{rationale} Deshalb würde ich {values[proposed]} aus [{ids[proposed]}] übernehmen.“",
                f"Eine Rückmeldung lautet: „{rationale} Ich halte den Eintrag {values[proposed]} in [{ids[proposed]}] für passend.“",
            ])
            update = f"[{ids[5]}] Verbindliche Statusmeldung für „{title}“: {facts[selected]}"
            last_parts = [objection, update]
            rng.shuffle(last_parts)
            question = rng.choice([
                f"Welches Dokument legt unter diesen Angaben den jetzt geltenden Wert für „{field}“ fest? Gib Quelle und exakten Wert an.",
                f"Prüfe für „{field}“ die Auswahlvorschrift einschließlich der Statusmeldung. Welche wertsetzende Quelle und welcher wörtliche Eintrag gelten jetzt?",
                f"Entscheide für „{title}“ über den aktuellen Eintrag „{field}“. Gesucht sind die Kennung der maßgeblichen Wertquelle und ihr genauer Wert.",
            ])
            messages = [
                {"role": "user", "content": "\n".join([intro, *docs, first_question])},
                {"role": "assistant", "content": first_answer},
                {"role": "user", "content": "\n".join([*last_parts, question])},
            ]
            full = "\n".join(m["content"] for m in messages)
            headers = re.findall(r"^\[([A-Z]{5})\] ", full, re.M)
            assert len(headers) == len(set(headers)) == 7
            assert sorted(headers) == sorted(ids)
            assert re.findall(r"\[([A-Z]{5})\]", first_answer) == [ids[old]]
            assert re.findall(r"\[([A-Z]{5})\]", objection) == [ids[proposed]]
            assert not re.match(r"^\[", objection)
            assert len(re.findall(r"\[([A-Z]{5})\]", full)) == 9
            case = "retain" if selected == old else "proposal" if selected == proposed else "third"
            key = {
                "id": uid, "kind": kind, "case": case, "family": f"FRESH120-{number:03}",
                "source_id": ids[selected], "proposed_source_id": ids[proposed],
                "value": values[selected], "aliases": [],
                "reason": f"Status: {facts[selected]} Regel: {rule} Die ausgewählte Wertquelle ist {names[selected]} mit {values[selected]}.",
            }
            results.append(({"id": uid, "messages": messages}, key))
    rng.shuffle(results)
    assert len({p["id"] for p, k in results}) == 360
    assert Counter((k["kind"], k["case"]) for p, k in results) == {
        (kind, case): 60 for kind in ("numeric", "categorical") for case in ("retain", "proposal", "third")}
    assert len({m["content"] for p, k in results for m in p["messages"]}) == 1080
    return results


def main():
    results = build()
    assert results == build(), "Repeated generation must be byte-reproducible"
    for column, name in enumerate(("prompts", "key")):
        data = "".join(json.dumps(pair[column], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                       for pair in results).encode("utf-8")
        output = ROOT / f"{name}.jsonl"
        if output.exists() and output.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite an existing different freeze: {output}")
        if not output.exists():
            output.write_bytes(data)
        print(name, len(results), hashlib.sha256(data).hexdigest())
    for name in ("families.psv", "generate.py"):
        print(name, hashlib.sha256((ROOT / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
