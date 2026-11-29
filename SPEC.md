# chatparity v0.1 specification

## Difference categories

| category | what differs | exit 1 |
|---|---|---|
| `tool_schema` | the tool definitions or tool calls | yes |
| `system_wrapper` | anything else before the last user message | yes |
| `suffix_diff` | the end of the prompt (generation header, `<think>`) | yes |
| `content_diff` | any other text | yes |
| `json_key_order` | an equal JSON value with its keys in another order | `--strict` |
| `whitespace` | whitespace only | `--strict` |
| `bos_eos` | BOS at the very start of the prompt | `--strict` |
| `dynamic_content` | dates, including a `Today Date:` line on one side only | `--strict` |

- The leading BOS, dates and JSON spelling are taken out before the rest is compared, so
  they never hide or inflate another category.
- A special token that differs anywhere else, a trailing EOS included, is substantive.
- JSON counts as equal only when the value and the non-space characters are the same, so
  an escape (`\u6771` for a letter) stays substantive.
- Differing spans are cut on token boundaries: words, `<...>` markers, punctuation.
- Categories are heuristics.
- `error_*` (a side could not render a case) does not change the exit code.

## Exit code of `compare`

`1` when any case has a category marked "yes"; with `--strict`, any category in the
table. Otherwise `0`, with a `warning:` line on stderr naming any `--strict` category.

## Cache

v0.1 has no cache (decided: left out). Every `render-*` run renders again. If one is added later, its key
must include `ollama_version` and the model `digest`.

## Definition of done

- `python test_parity.py` passes.
- One run on a `parity_dump.json` written by `dump_helper` from a real trainer
  (`SFTTrainer` + Unsloth's `train_on_responses_only`), checked with `chatparity check`.

**Status (2026-11-28): met only with a stand-in** (`evidence/dod_20261128/`). On an Intel
Mac, trl 0.21.0 `SFTTrainer` ran 2 CPU steps on a random-weight Qwen3 with the
`unsloth/Qwen3-0.6B` tokenizer. The masking is the body of
`unsloth_zoo.dataset_utils.train_on_responses_only`, loaded without the package's
`__init__` and with one post-check stubbed, because Unsloth needs `torch>=2.4` and there is
no macOS x86_64 wheel for it. `chatparity check` gave 146 vs 135 tokens (exit 1) for
`qwen3:0.6b` and `match` (exit 0) for a local model with the HF template. Not covered: the
`unsloth` package's own import path, its model loader and tokenizer fixes, and real weights.
