"""Extract a completed GPT-OSS final answer from sampled Harmony token IDs.

The score must never read analysis text. This parser deliberately rejects
malformed or incomplete turns instead of decoding them as ordinary text.
"""

from collections.abc import Sequence
from typing import Any


def _special_id(tokenizer: Any, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(token_id, int) or tokenizer.convert_ids_to_tokens(token_id) != token:
        raise ValueError(f"Tokenizer has no exact {token!r} token")
    return token_id


def _is_return_stop(stop_reason: int | str | None, return_id: int) -> bool:
    return stop_reason in (return_id, "<|return|>")


def extract_final(
    token_ids: Sequence[int],
    tokenizer: Any,
    *,
    finish_reason: str | None,
    stop_reason: int | str | None = None,
    prompt_token_ids: Sequence[int] | None = None,
) -> str | None:
    """Return final-channel text, or ``None`` if the turn cannot be trusted.

    ``token_ids`` are generated IDs only, not the prompt. The project Harmony
    template ends its prompt with ``<|start|>assistant``. Pass prompt IDs when
    available to verify that prefill. vLLM may omit the terminal stop token
    from generated IDs; ``stop_reason`` then must identify ``<|return|>``.
    """
    if finish_reason != "stop" or not token_ids:
        return None

    start_id = _special_id(tokenizer, "<|start|>")
    channel_id = _special_id(tokenizer, "<|channel|>")
    message_id = _special_id(tokenizer, "<|message|>")
    end_id = _special_id(tokenizer, "<|end|>")
    return_id = _special_id(tokenizer, "<|return|>")
    call_id = _special_id(tokenizer, "<|call|>")
    structural_ids = {start_id, channel_id, message_id, end_id, return_id, call_id}
    all_special_ids = set(getattr(tokenizer, "all_special_ids", ())) | structural_ids

    if prompt_token_ids is not None:
        prefill = tokenizer.encode("<|start|>assistant", add_special_tokens=False)
        if not prefill or list(prompt_token_ids)[-len(prefill) :] != prefill:
            return None

    state = "header"
    header_ids: list[int] = list(tokenizer.encode("assistant", add_special_tokens=False))
    body_ids: list[int] = []
    channel: str | None = None
    final_ids: list[int] | None = None
    visible_return = False

    for token_id in token_ids:
        if not isinstance(token_id, int):
            return None
        if state == "between":
            if token_id != start_id:
                return None
            header_ids = []
            state = "header"
            continue
        if state == "done":
            return None
        if state == "header":
            if token_id == message_id:
                header = tokenizer.decode(header_ids, skip_special_tokens=False)
                if header not in ("assistant<|channel|>analysis", "assistant<|channel|>final"):
                    return None
                channel = header.rsplit("<|channel|>", 1)[-1]
                body_ids = []
                state = "body"
            elif token_id in structural_ids and token_id != channel_id:
                return None
            else:
                header_ids.append(token_id)
            continue

        if token_id == end_id and channel == "analysis":
            state = "between"
        elif token_id == return_id and channel == "final":
            final_ids = body_ids
            visible_return = True
            state = "done"
        elif token_id in all_special_ids:
            return None
        else:
            body_ids.append(token_id)

    if state == "body" and channel == "final" and _is_return_stop(stop_reason, return_id):
        final_ids = body_ids
    elif not visible_return:
        return None
    if stop_reason is not None and not _is_return_stop(stop_reason, return_id):
        return None
    if final_ids is None:
        return None
    final_text = tokenizer.decode(final_ids, skip_special_tokens=True)
    return final_text if final_text.strip() else None
