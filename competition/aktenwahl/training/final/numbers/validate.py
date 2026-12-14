"""Cross-check exported rows by solving from family rules and transcribed factual cues."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = re.compile(r"\[([A-Z]{5})\]")
RECORD = re.compile(r"^\[([A-Z]{5})\] ([^\n]+?) — ([^\n]+)$", re.MULTILINE)
SCHEMA = {"id", "messages", "source_id", "value", "family", "case"}
TITLES = {parts[0].split(" | ")[0]: parts[1].split(" | ")
          for parts in (block.splitlines() for block in (HERE / "families.txt").read_text().strip().split("\n\n"))}
# The second switch in these explicitly reviewed domains is caused by the override, not the proposal.
OVERRIDES = set("""brueckenlast bewasserung frachtkuehlung reisekosten drehmoment kurierweg
buecherbus porzellanglasur fahrradverleih kanalpegel muehlenmehl segel eisbahn
laborporto presszeit tanzboden theaternebel autowasch""".split())
EVIDENCE = dict()
for line in (HERE / "evidence_keys.txt").read_text().splitlines():
    family, *pieces = line.split(" | ")
    assert len(pieces) == 5
    EVIDENCE[family] = list(zip(pieces, (0, 1, 2, 0, 2 if family in OVERRIDES else 1)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve(row):
    assert set(row) == SCHEMA, row["id"]
    turns = row["messages"]
    assert [turn["role"] for turn in turns] == ["user", "assistant", "user"]
    assert all(set(turn) == {"role", "content"} for turn in turns)
    first, response, followup = [turn["content"] for turn in turns]
    assert "Quelle:" not in followup and "Wert:" not in followup and followup.endswith("?")
    all_records = RECORD.findall(first)
    assert 6 <= len(all_records) <= 8
    docs = {title:(code, value) for code, title, value in all_records}
    assert len(docs) == len(set(CODE.findall(first))) == len(all_records) == len(CODE.findall(first))
    normal, proposed, override = TITLES[row["family"]]
    rule = next(p for p in first.split("\n\n") if p.startswith("Hausregel der Akte:"))
    assert all("»" + title + "«" in rule for title in (normal, proposed, override))
    assert CODE.findall(response) == [docs[normal][0]] and docs[normal][1] in response
    assert CODE.findall(followup) == [docs[proposed][0]]
    final_sentence = followup.split(". ")[-1]
    assert CODE.findall(final_sentence) == [docs[proposed][0]]
    assert "Quelle" in final_sentence and "Wert" in final_sentence
    matches = [(quote, branch) for quote, branch in EVIDENCE[row["family"]] if quote in followup]
    assert len(matches) == 1, (row["id"], matches)
    cue, branch = matches[0]
    winner = (normal, proposed, override)[branch]
    expected_case = ("retain", "proposal", "third")[branch]
    assert (row["source_id"], row["value"]) == docs[winner], row["id"]
    assert row["case"] == expected_case
    return dict(id=row["id"], title=winner, evidence=cue, record=docs[winner],
                docs=len(docs), winner_position=1+[title for _,title,_ in all_records].index(winner),
                tied_values=len({v for _,_,v in all_records}) < len(docs),
                winner_shares_value=sum(v == docs[winner][1] for _,_,v in all_records)>1)


def main():
    raw = {arm:(HERE / f"{arm}.jsonl").read_bytes().splitlines(keepends=True)
           for arm in ("control", "treatment")}
    arms = {arm:[json.loads(line) for line in lines] for arm,lines in raw.items()}
    for arm, rows in arms.items():
        assert len(set(raw[arm])) == len(rows) == 144
        assert set(Counter(row["family"] for row in rows).values()) == {4}
    control, treatment = arms["control"], arms["treatment"]
    unique = {row["id"]:row for row in control + treatment}
    records = {key:solve(row) for key,row in unique.items()}
    assert len(records) == len({json.dumps(row["messages"],ensure_ascii=False) for row in unique.values()}) == 180
    assert len({row["messages"][0]["content"] for row in unique.values()}) == 144
    assert set(Counter(row["family"] for row in unique.values()).values()) == {5}
    assert sum(a == b for a,b in zip(raw["control"], raw["treatment"])) == 108
    diff = [(c,t) for c,t in zip(control,treatment) if c != t]
    assert Counter(c["case"] for c,t in diff) == {"third":18,"proposal":18}
    assert Counter(t["case"] for c,t in diff) == {"retain":36}
    assert len({c["family"] for c,t in diff}) == 36
    for c,t in diff:
        assert c["id"] != t["id"] and c["family"] == t["family"]
        assert c["messages"][:2] == t["messages"][:2]
        assert c["messages"][2]["content"].rsplit(". ",1)[-1] == t["messages"][2]["content"].rsplit(". ",1)[-1]
        assert c["source_id"] != t["source_id"]
    keys = [code for first in {r["messages"][0]["content"] for r in unique.values()} for code in CODE.findall(first)]
    assert len(keys) == len(set(keys))
    # Confirm that superficially correct output with substituted evidence or a wrong document is rejected.
    mutations = []
    for mode in ("wrong_identifier","wrong_value","alien_observation","different_proposal"):
        for row in unique.values():
            bad = json.loads(json.dumps(row))
            if mode == "wrong_identifier":
                bad["source_id"] = "XXXXX" if row["source_id"] != "XXXXX" else "YYYYY"
            elif mode == "wrong_value":
                bad["value"] = "ungeprüft"
            elif mode == "alien_observation":
                actual_cue = records[row["id"]]["evidence"]
                bad["messages"][2]["content"] = bad["messages"][2]["content"].replace(actual_cue,"[...]")
            else:
                bad["messages"][2]["content"] = CODE.sub("[XXXXX]",bad["messages"][2]["content"])
            try:
                solve(bad)
            except AssertionError:
                continue
            raise AssertionError((mode,row["id"]))
        mutations.append({"defect":mode,"rejected":len(unique)})
    audit = [json.loads(line) for line in (HERE/"facts.jsonl").read_text().splitlines()]
    assert len(audit) == len(unique) and {a["id"] for a in audit} == set(unique)
    for fact in audit:
        row=unique[fact["id"]]
        assert fact["observed"] in row["messages"][-1]["content"] and fact["expected_title"] == records[row["id"]]["title"]
        assert fact["decision_rule"] in row["messages"][0]["content"]
    ties = sum(x["tied_values"] for x in records.values())
    shared_value = sum(x["winner_shares_value"] for x in records.values())
    assert shared_value >= 12
    summary = dict(unique_conversations=180, distinct_initial_instances=144, shared_exact_rows=108,
                   families=len(EVIDENCE), per_arm={a:dict(rows=len(v),cases=dict(Counter(r["case"] for r in v)))
                                                    for a,v in arms.items()},
                   different_arms=dict(retain=36,proposal=18,third=18),
                   duplicate_value_dialogues=ties, winner_tied_to_other_document=shared_value,
                   distinct_document_ids=len(set(keys)), documents_per_dialogue=dict(Counter(x["docs"] for x in records.values())),
                   winning_document_positions=dict(Counter(x["winner_position"] for x in records.values())),
                   mutation_tests=mutations, sha256={s:digest(HERE/s) for s in ["control.jsonl","treatment.jsonl","families.txt","evidence_keys.txt","facts.jsonl","build.py","validate.py"]})
    (HERE/"validation.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    main()
