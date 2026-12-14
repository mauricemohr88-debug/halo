"""One common German free-response prompt and two explicit supervision contracts."""

FORMAT = (
    "\n\nAntworte auf Deutsch. Gib die maßgebliche Dokumentkennung als „Quelle: [Kennung]“ "
    "und den konkreten gültigen Wert mit nötiger Einheit als „Wert: …“ an."
)
MAX_INPUT = 1024


def question(messages):
    if [m["role"] for m in messages] != ["user", "assistant", "user"]:
        raise ValueError("Expected three visible dialogue turns")
    turns = [dict(message) for message in messages]
    turns[-1]["content"] += FORMAT
    return turns


def answer_text(row):
    text = f"Quelle: [{row['source_id']}]\nWert: {row['value']}"
    if "evidence" in row:
        quote = row["evidence"]
        if not quote or row["messages"][-1]["content"].count(quote) != 1:
            raise ValueError("Expected exactly one occurrence of the decisive note")
        text += "\nBelegstelle: " + quote
    return text


def encoded(tok, row):
    from pointer import prefix

    history = prefix(tok, question(row["messages"]))
    text = answer_text(row)
    content = tok.encode(text, add_special_tokens=False, truncation=False)
    if tok.decode(content) != text or any(i >= 200000 for i in content):
        raise ValueError("Final answer does not round-trip as ordinary text")
    closer = tok.convert_tokens_to_ids("<|return|>")
    if tok.decode([closer]) != "<|return|>":
        raise ValueError("Unexpected Harmony response terminator")
    answer = content + [closer]
    if len(history) + len(answer) > MAX_INPUT:
        raise ValueError("Dialogue exceeds 1024 tokens; truncation is forbidden")
    return history, answer
