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
- `error_*` (a side could not render a case) does not change the exit code while at least one
  case was compared. When every case is `error_*`, the exit code is `2`.

## Exit code of `compare` and `check`

- `2` when no case could be compared (every case is `error_*`), with an `error:` line on stderr.
- `2` also when the run fails (network, HTTP error, timeout, broken or missing file, bad input), with
  one `error:` line on stderr and no traceback. The `render-*` commands do the same.
- `1` when any case has a category marked "yes"; with `--strict`, any category in the table.
- Otherwise `0`, with a `warning:` line on stderr naming any `--strict` category. A date line
  on one side only (`dynamic_content`) is such a warning: `0`, and `1` only with `--strict`.

## Cache

v0.1 has no cache (decided: left out). Every `render-*` run renders again. If one is added later, its key
must include `ollama_version` and the model `digest`.

## Definition of done

- `python test_parity.py` passes.
- One run on a `parity_dump.json` written by `dump_helper` from a real trainer
  (`SFTTrainer` + Unsloth's `train_on_responses_only`), checked with `chatparity check`.

**Status (2026-11-28): met on CPU, with a random-weight model** (`evidence/dod_20261128/`).

- `unsloth_linux/`: a linux/amd64 container on an Intel Mac, Unsloth 2026.11.12, trl 1.15.0
  `SFTTrainer`, `from unsloth.chat_templates import train_on_responses_only`, 2 CPU steps.
  `chatparity check` gave 146 vs 135 tokens (exit 1) for `qwen3:0.6b` and `match`
  (exit 0) for a local model that has the HF template.
- The files one level up are an earlier stand-in run natively on macOS (Unsloth needs
  `torch>=2.4`, which has no macOS x86_64 wheel). It dumped the same token ids.
- Not covered: Unsloth's model loader (`FastLanguageModel`) and any tokenizer fixes it
  applies, real weights, a GPU. The tokenizer was loaded with `AutoTokenizer`.
