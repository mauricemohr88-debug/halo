"""Generate train-only matched source-selection histories using the existing simulator."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
from string import ascii_uppercase
import sys

HERE = Path(__file__).resolve().parent
import journal
import pointer
from train_generator import DOMAINS

NAMESPACE = "moze-causal-evidence-training-dec08-v1"
SEED = 113


def edits(atom, cfg, documents):
    """Offer two plausible values for one late field that may affect the rule."""
    for i, d in enumerate(documents):
        if not cfg["start"] < d["issued"] <= cfg["end"] or d["effective"] > cfg["end"]:
            continue
        if atom == "annul" and d["kind"] == "void":
            yield i, "author", cfg["desk"], cfg["backup"]
        if atom == "seal" and d["kind"] == "ack":
            yield i, "author", cfg["check"], cfg["backup"]
        if d["kind"] != "set":
            continue
        if atom == "expiry" and d["effective"] < cfg["end"]:
            yield i, "expires", cfg["end"], cfg["end"] + 1
        if atom == "scope":
            yield i, "zone", cfg["site"], "*"
        if atom == "edition":
            v = cfg["edition"]
            if d["lo"] <= v - 1:
                yield i, "hi", v - 1, v
            if d["hi"] >= v + 1:
                yield i, "lo", v, v + 1
        if atom == "delegate" and d["effective"] >= cfg["shift"]:
            yield i, "author", cfg["desk"], cfg["backup"]
        if atom == "chain":
            older = sorted(x["id"] for x in documents if x["kind"] == "set" and x["effective"] < d["effective"])
            for a, b in combinations(["root", *older], 2):
                yield i, "parent", a, b
        if atom == "priority":
            yield i, "level", 1, 2
            yield i, "level", 2, 3


def make_pair(atom, index, language, repeat):
    cfg, documents = journal.world(NAMESPACE, index, [atom], DOMAINS)
    initial = [d for d in documents if d["issued"] <= cfg["start"]]
    previous, _ = journal.classify(cfg, initial, cfg["start"])
    proposals = list(edits(atom, cfg, documents))
    random.Random(journal.stable([NAMESPACE, atom, index, "edits"])).shuffle(proposals)
    for i, field, a, b in proposals:
        variants = []
        for value in (a, b):
            docs = [dict(d) if j != i else dict(d, **{field: value}) for j, d in enumerate(documents)]
            current, reasons = journal.classify(cfg, docs, cfg["end"])
            variants.append((docs, current, reasons))
        keep = [v for v in variants if v[1]["value"] == previous["value"]]
        change = [v for v in variants if v[1]["value"] != previous["value"]]
        if len(keep) != 1 or len(change) != 1:
            continue
        (before, wb, rb), (after, wc, rc) = keep[0], change[0]
        if wb["id"] == wc["id"]:
            raise ValueError("A field edit changed the setting of a single source")
        pair_id = journal.stable([NAMESPACE, atom, index])[:24]
        rows = []
        for case, own, winner, loser_id, reasons in (
            ("B", before, wb, wc["id"], rb), ("C", after, wc, wb["id"], rc)
        ):
            loser = next(d for d in own if d["id"] == loser_id)
            bound = previous, winner, loser, reasons
            messages = journal.messages(cfg, own, language, bound, repeat % 3, ask_variant=(repeat // 3) % 2)
            messages.append({"role": "assistant", "content": journal.target(cfg, own, language, bound)})
            uid = journal.stable([pair_id, case])[:24]
            row = dict(id=uid, pair_id=pair_id, case=case, family=atom, language=language, messages=messages)
            event = dict(id=uid, pair_id=pair_id, source_index=index, language=language, keep=case == "B",
                         config=cfg, documents=own, primary=winner["id"], rival=loser_id,
                         rival_reason=reasons[loser_id][0], changed_record=own[i]["id"], changed_field=field)
            rows.append((row, event))
        return rows
    return None


def balanced_positions(count, width, rng):
    """Give equally many target opportunities per letter in each complete block."""
    for offset in range(0, count, width):
        left = rng.sample(range(width), width)
        right = rng.sample(range(width), width)
        while any(a == b for a, b in zip(left, right)):
            rng.shuffle(right)
        yield from zip(left[:count-offset], right[:count-offset])


def assign_rosters(pairs):
    by_width = defaultdict(list)
    for pair in pairs:
        by_width[len(pair[0][1]["documents"])].append(pair)
    for width, group in sorted(by_width.items()):
        rng = random.Random(journal.stable([NAMESPACE, width, "counterbalance"]))
        rng.shuffle(group)
        for pair, (letter_b, letter_c) in zip(group, balanced_positions(len(group), width, rng), strict=True):
            row_b, event_b = pair[0]
            event_c = pair[1][1]
            visible = pointer.documents(row_b["messages"][:3])
            # Counterbalance both labels; neither the pair ID nor this permutation nonce enters model text.
            for nonce in range(10000):
                roster_id = journal.stable([row_b["pair_id"], "permutation", nonce])[:24]
                order = sorted(visible, key=lambda uid: journal.stable(["halo-source-pointer-v1", roster_id, SEED, uid]))
                if (order[letter_b], order[letter_c]) == (event_b["primary"], event_c["primary"]):
                    break
            else:
                raise ValueError("Could not realize the scheduled letter allocation")
            for row, event in pair:
                row["roster_id"] = event["roster_id"] = roster_id
                marked, docids = pointer.marked(roster_id, row["messages"][:3], row["language"], SEED)
                assert docids == order
                answer = pointer.draw_train(row["id"], docids, event["primary"])
                yield row, event, dict(id=row["id"], pair_id=row["pair_id"], roster_id=roster_id,
                                      messages=marked, visible_sources=order, target_letter=answer)


def data():
    pairs = []
    for atom in journal.ATOMS:
        index = 0
        plans = [(language, repeat) for language in ("de", "en") for repeat in range(16)]
        random.Random(NAMESPACE + "/plan/" + atom).shuffle(plans)
        for language, repeat in plans:
            while index < 10000:
                index += 1
                pair = make_pair(atom, index, language, repeat)
                if pair:
                    pairs.append(pair)
                    break
            else:
                raise RuntimeError(f"No valid completion in {atom}")
    rows = list(assign_rosters(pairs))
    random.Random(NAMESPACE + "/rows").shuffle(rows)
    return rows


def write_frozen(path, contents):
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Existing frozen file differs: {path.name}")
    else:
        path.write_bytes(contents)


def generate(out):
    rows = data()
    out.mkdir(parents=True, exist_ok=True)
    for pos, name in enumerate(("train.jsonl", "train-source.jsonl", "pointer-train.jsonl")):
        raw = "".join(journal.pack(row[pos]) + "\n" for row in rows).encode()
        write_frozen(out / name, raw)
        print(name, len(rows), journal.h(raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    generate(parser.parse_args().out)
