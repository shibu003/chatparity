"""Write parity_dump.json from a real trainer. Standard library only, so it runs wherever
the trainer runs:

    from chatparity.dump_helper import dump
    dump(trainer, messages, "parity_dump.json", tools=tools)   # messages: the prompt only
    # then, on the machine with Ollama:  chatparity check parity_dump.json --model TAG

`messages` must be the prompt (everything before the reply) of the sample in the first
batch. With a shuffling dataloader that is not necessarily the first sample.
"""
import json

SCHEMA_DUMP = "chatparity.dump/0.1"


def _row(batch, key):
    row = batch[key][0]
    return row.tolist() if hasattr(row, "tolist") else list(row)


def dump(trainer, messages, path, tools=None, think=None, model_id=None):
    """Take the first batch of the trainer's own dataloader (so its collator's masking is
    applied) and write the tokens before the first label that is not -100."""
    tok = getattr(trainer, "processing_class", None) or trainer.tokenizer
    batch = next(iter(trainer.get_train_dataloader()))
    ids, labels = _row(batch, "input_ids"), _row(batch, "labels")
    mask = _row(batch, "attention_mask") if "attention_mask" in batch else [1] * len(ids)
    kept = [(i, l) for i, l, m in zip(ids, labels, mask) if m]
    boundary = next((n for n, (_, l) in enumerate(kept) if l != -100), None)
    if not boundary:  # None: nothing is trained. 0: nothing is masked, so there is no prompt boundary
        raise ValueError("labels give no prompt/response boundary; is response-only masking on?")
    prefix = [i for i, _ in kept[:boundary]]
    out = {"schema": SCHEMA_DUMP, "model_id": model_id or tok.name_or_path,
           "trainer": type(trainer).__name__, "messages": messages, "tools": tools, "think": think,
           "bos_token": tok.bos_token, "eos_token": tok.eos_token,
           "train_prefix_ids": prefix, "train_prefix_text": tok.decode(prefix, skip_special_tokens=False)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out
