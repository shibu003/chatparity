# chatparity v0.1 specification

## Difference categories

| category | what differs | exit 1 |
|---|---|---|
| `tool_schema` | the tool definitions or tool calls | yes |
| `system_wrapper` | anything else before the last user message | yes |
| `suffix_diff` | the end of the prompt (generation header, `<think>`) | yes |
| `content_diff` | any other text | yes |
| `whitespace` | whitespace only | `--strict` |
| `bos_eos` | BOS at the very start or EOS at the very end | `--strict` |
| `dynamic_content` | dates, including a `Today Date:` line on one side only | `--strict` |

- BOS/EOS and dates are taken off before the rest is compared, so they never hide or
  inflate another category.
- A special token that differs anywhere else is not `bos_eos`.
- Categories are heuristics. In particular, reordered JSON keys are reported as
  `tool_schema` even when the two objects are equal.
- `error_*` (a side could not render a case) does not change the exit code.

## Exit code of `compare`

`1` when any case has a category marked "yes"; with `--strict`, any category in the
table. Otherwise `0`.

## Cache

v0.1 has no cache. Every `render-*` run renders again. If one is added later, its key
must include `ollama_version` and the model `digest`.

## Definition of done

- `python test_parity.py` passes.
- One run on a `parity_dump.json` written by `dump_helper` from a real trainer
  (`SFTTrainer` + `train_on_responses_only`). **Not done**: v0.1 has no `dump_helper`
  and does not read that file.
