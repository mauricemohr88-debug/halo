"""Render source selection solely from visible record headers, before consulting any truth label."""

import hashlib
import json
from pathlib import Path
import re
from string import ascii_uppercase


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


HEADER = re.compile(r'^(?:\[([A-Z]{5})\]|([a-z]{2}-[a-z0-9]{7}) •|Register/([a-z]{2}-[a-z0-9]{7})|(?:Desk extract|Auszug) \(([a-z]{2}-[a-z0-9]{7})[,;)])')
SUFFIX = {
    'de':'Wähle für den Eintrag genau den Beleg, der den gültigen Wert am gefragten Stichtag verbindlich festlegt. Antworte in dieser Quellenprüfung ausschließlich mit dem einzelnen Buchstaben vor diesem Beleg.',
    'en':'For this entry, select the single record that actually establishes the operative value at the requested cutoff. For this source check, answer only with the single letter printed before that record.',
}


def documents(messages):
    docs = []
    for msg in messages:
        if msg['role'] != 'user':
            continue
        for line in msg['content'].splitlines():
            match = HEADER.match(line)
            if match:
                docs.append(next(g for g in match.groups() if g))
    if not 6 <= len(docs) <= 16 or len(set(docs)) != len(docs):
        raise ValueError('Expected independent document headers with distinct IDs')
    return docs


def marked(uid, messages, language, seed):
    if [m['role'] for m in messages] != ['user','assistant','user'] or language not in SUFFIX:
        raise ValueError('Invalid source-history schema')
    docs = documents(messages)
    order = sorted(docs, key=lambda source: hashlib.sha256(wire(['halo-source-pointer-v1',uid,seed,source])).digest())
    letters = {source: ascii_uppercase[i] for i,source in enumerate(order)}
    result = []
    for msg in messages:
        parts = []
        for line in msg['content'].splitlines():
            header = HEADER.match(line) if msg['role']=='user' else None
            if header:
                source = next(g for g in header.groups() if g)
                line = '(' + letters[source] + ') ' + line
            parts.append(line)
        result.append(dict(role=msg['role'],content='\n'.join(parts)))
    result[-1]['content'] += '\n\n'+SUFFIX[language]
    return result,order


def prefix(tokenizer, messages):
    base = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, reasoning_effort='low', return_dict=False)
    final = tokenizer.encode('<|channel|>final<|message|>', add_special_tokens=False)
    if final != [tokenizer.convert_tokens_to_ids('<|channel|>'),*tokenizer.encode('final',add_special_tokens=False),tokenizer.convert_tokens_to_ids('<|message|>')]:
        raise ValueError('Unexpected Harmony final channel')
    return list(base)+final


def letter_tokens(tokenizer, count):
    out=[]
    for letter in ascii_uppercase[:count]:
        ids=tokenizer.encode(letter,add_special_tokens=False)
        if len(ids)!=1 or tokenizer.decode(ids)!=letter:raise ValueError('Label is not exactly one observed BPE token')
        out.extend(ids)
    if len(set(out))!=count:raise ValueError('Overlapping source labels')
    return out


def draw_train(id_, docs, governing_id):
    # The source-letter assignment is independent of the label. Only this lookup sees the verified answer.
    if governing_id not in docs:raise ValueError('Governing document was not among the visible source lines')
    return ascii_uppercase[docs.index(governing_id)]
