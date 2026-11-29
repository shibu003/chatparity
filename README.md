# chatparity

Does the prompt Ollama builds match the one the model's Hugging Face chat template builds?
`chatparity` renders the same conversations both ways, diffs the two strings, counts
tokens with the model's own tokenizer, and puts each difference into a coarse category.
It reports differences. It does not say why they exist and does not propose fixes.

**Related:** [codewithcid/tokparity](https://github.com/codewithcid/tokparity) is
differential testing for tokenizer implementations: it compares the token ids of ports
(llama.cpp, Ollama, tokenizers.js) with Hugging Face `tokenizers` on the same text, and
its README lists chat templates as out of scope (read 2026-11-28). chatparity works one
layer up, on the string the chat template renders, and does not test tokenizer
implementations. The two are complementary.

## 10 small models (Ollama 0.32.9, 2026-11-28)

**6 of 10 models have a substantive difference against a usable HF baseline**
(qwen3, qwen2.5, llama3.2, granite3.1-dense, ministral-3, deepseek-r1). Of the 6 `tools`
cases that have a usable baseline, 5 do; the sixth is `json_key_order` only.
Substantive means `tool_schema`, `system_wrapper`, `suffix_diff` or `content_diff`
([SPEC.md](SPEC.md)). A leading BOS, dates, whitespace and JSON key order do not count,
and neither does a case whose HF template never reads the input under test. The verdict
and evidence for every row are in
[evidence/classification_20261128.json](evidence/classification_20261128.json).

Cells: category of the difference (HF tokens vs Ollama tokens). `match` = byte-identical.

| Ollama model | HF reference | plain | tools | multiturn_tool | tool call, 3 real runs* |
|---|---|---|---|---|---|
| qwen3:0.6b | Qwen/Qwen3-0.6B | think=false: content_diff (19 vs 23)<br>think=true: content_diff (15 vs 17) | think=false: whitespace+tool_schema+content_diff (168 vs 152)<br>think=true: same (164 vs 146) | think=false: same (216 vs 199)<br>think=true: same (212 vs 193) | tool_calls ×3 |
| qwen2.5:0.5b | Qwen/Qwen2.5-0.5B-Instruct | match | tool_schema+whitespace (180 vs 160) | tool_schema+whitespace (233 vs 212) | tool_calls ×3 |
| llama3.2:1b | unsloth/Llama-3.2-1B-Instruct (note 5) | bos_eos+dynamic_content (42 vs 31) | bos_eos+dynamic_content+json_key_order+system_wrapper+whitespace (191 vs 163) | bos_eos+dynamic_content+whitespace+system_wrapper+tool_schema+content_diff (235 vs 106) | tool_calls ×3 |
| gemma3:1b | google/gemma-3-1b-it | bos_eos (16 vs 15) (note 2) | Ollama: no tools capability | Ollama: no tools capability | – |
| smollm2:135m | HuggingFaceTB/SmolLM2-135M-Instruct | match | Ollama: no tools capability | Ollama: no tools capability | – |
| granite3.1-dense:2b | ibm-granite/granite-3.1-2b-instruct | dynamic_content+system_wrapper (66 vs 51) | dynamic_content+json_key_order+tool_schema (230 vs 102) | dynamic_content+json_key_order+tool_schema+content_diff (256 vs 149) | tool call leaked as text ×3 |
| ministral-3:3b | mistralai/Ministral-3-3B-Instruct-2512 | bos_eos+system_wrapper+whitespace (550 vs 559) (note 6) | bos_eos+json_key_order+system_wrapper+whitespace (621 vs 615) | bos_eos+json_key_order+system_wrapper+whitespace (650 vs 643) | tool_calls ×3 |
| phi4-mini | microsoft/Phi-4-mini-instruct | match | tool_schema (12 vs 74), no baseline (note 3) | tool_schema (30 vs 108), no baseline (note 3) | tool_calls ×3 |
| deepseek-r1:1.5b | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | think=false/true: bos_eos+suffix_diff (12 vs 9) | think=false/true: bos_eos+suffix_diff (14 vs 11), no tools baseline (note 4) | think=false/true: bos_eos (69 vs 68) | plain text, no tool call ×3 |
| hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M | unsloth/Qwen3-0.6B | think=false/true: match | think=false: json_key_order (168 vs 167)<br>think=true: json_key_order (164 vs 163) (note 1) | think=false: json_key_order (216 vs 215)<br>think=true: json_key_order (212 vs 211) (note 1) | tool_calls ×3 |

### Notes on the table

1. **hf.co Qwen3, 1 token: key order only.** In all four cases the two strings have
   the same length and the same multiset of characters. The one change is the key order
   inside the tool's `parameters` object: HF keeps the input order
   (`type, properties, required`) and Ollama emits `type, required, properties`. The same
   characters then split into one token fewer (`"}` + `},` on the HF side, `"}}` on the
   Ollama side). It is not a trailing newline, a BOS token, or whitespace. In a separate
   pre-v0.1 check on a local model with the same weights (HF side `Qwen/Qwen3-0.6B`),
   reordering the HF input to Ollama's order made all six renders match. Why Ollama
   reorders the keys was not determined.
2. **gemma3:1b, 1 token: BOS only.** The only difference is `<bos>` at the start of the
   HF render, which Ollama's template does not emit. Not counted. A separate check (llama-server
   `/tokenize` on the Ollama runner, outside this tool's scope) found that the runtime
   adds `<bos>` itself. It also found other runtime-level differences (`▁user` /
   `▁model` after special tokens, an extra space token after `<end_of_turn>`), which a
   template comparison cannot see.
3. **phi4-mini: the HF template does not read `tools`.** The template in
   `microsoft/Phi-4-mini-instruct` (revision `cfbefac…`) never reads the `tools`
   argument. It prints tools only when a system message carries a `tools` string, so the
   HF render of the `tools` case contains no tool text. Passing Ollama's JSON string that
   way (with its default system line) makes the HF render byte-equal to Ollama's, so the
   wrapper matches; the JSON itself was copied, not compared. Separately, in
   `multiturn_tool` the tool call Ollama renders is not valid JSON (a closing brace is
   missing). The HF template does not render tool calls, so there is no baseline and it
   is not counted.
4. **deepseek-r1:1.5b, 3 tokens: not tools.** Neither rendered string contains any tool
   text. The HF template in `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` never reads
   `tools` (its `template_variables` are `add_generation_prompt, bos_token, content,
   messages`), and the Ollama render had none either. The 3 tokens are the HF side's
   leading `<｜begin▁of▁sentence｜>` (1) and the trailing `<think>` `\n` (2) after
   `<｜Assistant｜>`. The model is not sent that `<think>\n` (`prompt_eval_count` is 12 for
   the 11-token render: BOS only), so it counts as `suffix_diff`. Unexplained: under the same manifest digest (`e0979632db5a…`), the
   template blob now in the Ollama registry has a different sha256 (`c5ad996bda6e…`)
   from the template `/api/show` returned during the run (`b6835114b730…`). Its
   `think=false` branch would emit text the recorded render lacks. This was not
   investigated further.
5. **llama3.2:1b: HF side is Unsloth's copy.** The HF side is
   `unsloth/Llama-3.2-1B-Instruct`, because `meta-llama/Llama-3.2-1B-Instruct` is gated
   (an earlier run without access failed there). Its `chat_template` is identical to the
   one in the official repo's public metadata (3827 chars, sha256 `5816fce10444…`). Its
   token IDs matched the Ollama runner's `/tokenize` on 8 strings: the 6 rendered
   strings plus 2 extra. `plain` differs only by BOS and the date line, so llama3.2
   counts because of its tool cases. Comparison against the official tokenizer files themselves was
   not done (gated).
6. **ministral-3: not a date.** Ollama's system prompt has an extra line, `You cannot
   transcribe audio files or videos.`, before `You cannot read nor transcribe…`.

### Does the difference change what the model does? (granite3.1-dense:2b)

Three weather questions, temperature 0, seed 42, 3 runs each, Ollama 0.32.9.
"Raw" means the string is sent to `/api/generate` with `raw: true`.

| question | `/api/chat` | raw, HF template string | raw, Ollama template string |
|---|---|---|---|
| Tokyo | `[function call]{…}` as text | `<tool_call>[…]` | `[function call]{…}` |
| London | `<tool_call>[…]` as text | `<tool_call>[…]` | `<tool_call>[…]` |
| Cairo | `<tool_call>[…]` as text | `<tool_call>[…]` | `<tool_call>[…]` |

- `/api/chat` returned no `tool_calls` for any of the 3 questions.
- The HF template does not fix this. Its system text asks for `<|tool_call|>` followed by
  a JSON list, and no run of any kind produced that. `<tool_call>` here is spelled out in
  ordinary text tokens, not the special token. The JSON list after it was well formed.
- For London and Cairo both template strings led to the same kind of output, so this
  experiment does not show the template difference causing the leak. Only Tokyo's output
  form changed with the template.
- Control, `qwen3:0.6b` (think off): Tokyo gave a correct call all three ways; London
  and Cairo gave no call all three ways.
- Cairo `/api/chat`: the first of 3 runs ordered the JSON keys differently.

Prompts, outputs and token counts:
[evidence/tool_call_experiment_20261128.json](evidence/tool_call_experiment_20261128.json).

**Reading the table**

- A substantive difference is not proof of a bug or of broken behavior.
- The table was produced by the pre-v0.1 survey script, which also ran real inference
  (\* last column: does `/api/chat` return `tool_calls`, plain text, or the call as
  text). v0.1 drops that and only renders and compares. v0.1 was re-run on `qwen3:0.6b`
  and `gemma3:1b` (the two models still present locally) and reproduced every token
  count above. The other eight were not re-run because that would need re-downloading
  them. For all 10, v0.1 reproduced the stored HF renders and token counts offline (see
  Use). The categories shown are the current classifier run over the stored strings.
- v0.1 renders the HF side even when Ollama refuses the case. So `gemma3:1b`
  `multiturn_tool` now reports `error_hf_render+error_unsupported`: the HF template
  itself raises `Conversation roles must alternate`.
- Categories are heuristics: `tool_schema`, `system_wrapper`, `suffix_diff`,
  `content_diff`, plus `json_key_order`, `whitespace`, `bos_eos` and `dynamic_content`
  (dates), which are warnings and not counted ([SPEC.md](SPEC.md)). The raw differing spans are kept in the result file
  for a human to judge.

**Layer note.** This compares the *template rendering* only: the string each side
produces from the chat template. Tokenization inside the Ollama runtime is a separate
layer. For example, a BOS token the runtime adds on its own, or how llama.cpp splits
text next to special tokens, is not visible here.

## Why

Ollama builds the prompt with its own template engine. For `phi4-mini` and `gemma3:1b`,
the two library templates whose text was checked, that is a Go template written for
Ollama. For the `hf.co/unsloth/Qwen3-0.6B-GGUF` row,
`/api/show` returned a template whose sha256 equals the HF chat template's
(`5da44855ab7e…`), and the rendered strings still differ in key order. When the prompt it builds
drifts from the one the model was trained on, tool calling and thinking can behave
differently, and nothing tells you. Seeing the drift used to mean hand-diffing two
strings per model, per flag, per conversation. This tool does that diff and keeps the
evidence: both strings' hashes, the flags, the Ollama version, and the model digest.

## Install

Python 3.9 or later. From a clone of this repository:

```sh
pip install .        # installs the `chatparity` command
```

## Use

Three stages, each with its own dependency:

| stage | input | needs |
|---|---|---|
| `render-hf` | cases + HF `tokenizer_config.json` / `chat_template.jinja` | `jinja2>=3.1.6` |
| `render-ollama` | cases + a model tag already in `ollama list` | stdlib only |
| `compare` | both render files + `tokenizer.json` | `tokenizers` |

```sh
chatparity render-hf --hf Qwen/Qwen3-0.6B --think false --think true --out hf.json
chatparity render-ollama --model qwen3:0.6b --think false --think true --out ol.json
chatparity compare hf.json ol.json --out result.json   # exit 1 = substantive difference
# --strict: also exit 1 on json_key_order, whitespace, bos_eos, dynamic_content
# exit 2 = no case could be compared (every case is error_*), or the run failed; 0 = no counted difference
```

- `--hf` takes a Hub repo id or a local directory. Gated repos read `HF_TOKEN` from
  the environment. The token is not sent on redirects to another host, such as the
  Hub's file CDN.
- `render-ollama` never pulls or deletes models. It uses the `_debug_render_only` field
  of `/api/chat` (present in Ollama 0.32.9), so nothing is generated. It does unload
  every model currently loaded (`keep_alive: 0`) before rendering. A runner left loaded
  for another tag with the same weights can otherwise be reused with that tag's settings.
- The HF render does not use `transformers`. It rebuilds the environment that
  `transformers` 5.24.1 `apply_chat_template` uses: sandbox, `trim_blocks` /
  `lstrip_blocks`, its `tojson`, `raise_exception`, `strftime_now`, special tokens,
  `chat_template.jinja` before `tokenizer_config.json`, and `None` keys dropped. On the
  10 models above it reproduced all 35 stored `transformers` renders byte for byte
  (dates masked). Through `tokenizers` alone, it also reproduced every stored token count
  and first-difference index.

### From a real trainer

Compare what your trainer actually tokenizes, not a re-render of the template. Next to
the trainer (standard library only):

```python
from chatparity.dump_helper import dump
dump(trainer, messages, "parity_dump.json", tools=tools)  # messages: the prompt of the first sample
```

It takes the first batch of the trainer's own dataloader and keeps the tokens before the
first label that is not -100, so response-only masking (for example
`train_on_responses_only`) has to be on. The first batch is not necessarily your first
sample if the dataloader shuffles; with more than one sample, make `messages` match what
is drawn (or dump from a one-sample dataset). Then, where Ollama is:

```sh
chatparity check parity_dump.json --model qwen3:0.6b --out result.json
```

Exit codes are the same as `compare`: `0` no counted difference, `1` a substantive one (or,
with `--strict`, any; a date line on one side only is a warning, `1` only with `--strict`),
`2` when Ollama could not render the case at all, or the run failed (Ollama unreachable, HTTP error,
timeout, broken or missing input file): one `error:` line on stderr. `render-hf` and
`render-ollama` also exit `2` when they fail.

### Cases

`chatparity/cases.json` (the default for `--cases`) holds the conversations, written once in Hugging Face message form.
`render-ollama` converts them to Ollama's form: a tool message's `name` becomes
`tool_name`, and `tool_calls` drop `type`.

```json
{"schema": "ollama-parity.cases/0.1",
 "tools": {"weather": [{"type": "function", "function": {"name": "get_weather", "parameters": {...}}}]},
 "cases": [{"id": "tools", "tools": "weather", "messages": [{"role": "user", "content": "..."}]}]}
```

Tool-call `arguments` must be objects, not JSON strings, so double encoding cannot fake a
difference. Render flags come from the command line, not from the model: `--think` is
repeatable (`none` | `false` | `true`), and `add_generation_prompt` is always true.

### Result file

`compare` writes `ollama-parity.result/0.1`:

- `hf`: source, revision, `template_sha256`, `template_variables`, special tokens.
- `ollama`: tag, version, full model `digest`, `template_sha256`, capabilities.
- `tokenizer_sha256`.
- Per case and flag: `categories`, differing `spans`, token counts, first differing token
  index with context, and errors from either side.

Local paths are never written; a local directory is recorded as `local:<dirname>`.

## Test

```sh
python test_parity.py    # needs jinja2 + tokenizers; no network, no Ollama
```

Each stage is also run in a subprocess with the other stage's library blocked.

## License

Apache License 2.0. See [LICENSE](LICENSE).
