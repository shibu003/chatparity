"""Rebuild classification_20261128.json from the survey result file.

  python evidence/make_classification.py SURVEY.json HF_HUB_CACHE

SURVEY.json is the survey's parity_results_1128_all.json (not in this repository;
its sha256 is recorded). The verdicts below were assigned by reading the differing
strings; the asserts fail if they stop agreeing with those strings or with the tool.
"""
import hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chatparity as op

survey_path, cache = sys.argv[1], sys.argv[2]
survey = json.load(open(survey_path, encoding="utf-8"))
cases = {c["id"]: c for c in op.load_cases(json.load(open(os.path.join(op.HERE, "cases.json"), encoding="utf-8")))}
M = {m["ollama"]: m for m in survey["models"]}
HFCO = "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
KEY_ORDER_ONLY = {(HFCO, "tools"), (HFCO, "multiturn_tool")}
# the HF template never reads the input this case is meant to test
INVALID = {("phi4-mini", "tools"): "template reads tools only from a system message's `tools` string, not the `tools` argument",
           ("phi4-mini", "multiturn_tool"): "as `tools`, and the template never reads tool_calls",
           ("deepseek-r1:1.5b", "tools"): "template never reads `tools`; neither side has any tool text"}

rows = []
for m in survey["models"]:
    for c in m["cases"]:
        key = (m["ollama"], c["case"])
        row = {"model": m["ollama"], "case": c["case"], "think": c.get("think")}
        if "hf_text" not in c:
            row.update(verdict="unsupported_by_ollama", baseline_valid=None, tool_categories=c["categories"])
        else:
            k = cases[c["case"]]
            cats, spans = op.classify(c["hf_text"], c["ollama_text"], k["messages"][0]["content"],
                                      op.tool_markers(k["tools"]), m["hf_meta"]["bos"], m["hf_meta"]["eos"])
            real = bool(set(cats) & op.SUBSTANTIVE)
            valid = key not in INVALID
            verdict = ("match" if cats == ["match"] else "baseline_invalid" if not valid
                       else "not_substantive" if not real or key in KEY_ORDER_ONLY else "substantive")
            row.update(verdict=verdict, baseline_valid=valid, tool_categories=cats,
                       hf_tokens=c["hf_tokens"], ollama_tokens=c["ollama_tokens"], spans=spans[:6])
            if not valid:
                row["why_invalid"] = INVALID[key]
            if key in KEY_ORDER_ONLY:
                h, o = c["hf_text"], c["ollama_text"]
                assert len(h) == len(o) and sorted(h) == sorted(o), "not a pure reorder"
                blobs = [re.findall(r"<tools>\n(\{.*\})\n</tools>", t) for t in (h, o)]
                assert blobs[0] and [json.loads(x) for x in blobs[0]] == [json.loads(x) for x in blobs[1]]
                row["why"] = "same characters, equal JSON; only the key order inside `parameters` differs"
        rows.append(row)

# ---- phi4-mini with a valid baseline: pass the tools the way its template reads them
m = M["phi4-mini"]
ol = next(c for c in m["cases"] if c["case"] == "tools")["ollama_text"]
tools_str = re.search(r"<\|tool\|>(.*?)<\|/tool\|>", ol, re.S).group(1)
snap = os.path.join(cache, "models--microsoft--Phi-4-mini-instruct", "snapshots", m["hf_meta"]["revision"])
msgs = [{"role": "system", "content": "You are a helpful assistant with some tools.", "tools": tools_str}] + cases["tools"]["messages"]
doc = {"schema": op.SCHEMA_CASES, "cases": [{"id": "tools_via_system", "messages": msgs}]}
redo = op.render_hf(op.load_cases(doc), snap)["jobs"][0]["text"]
assert redo == ol, "phi4 re-render differs"
mt = next(c for c in m["cases"] if c["case"] == "multiturn_tool")["ollama_text"]
call = re.search(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", mt, re.S).group(1)
try:
    json.loads(call)
    raise AssertionError("phi4 tool_call JSON parses; remove the note")
except ValueError:
    pass

models = {}
for name in M:
    v = [r["verdict"] for r in rows if r["model"] == name]
    models[name] = {"substantive": "substantive" in v}
n = sum(x["substantive"] for x in models.values())
tool_rows = {r["model"]: r for r in rows if r["case"] == "tools" and r["baseline_valid"]}
tool_n = sum(r["verdict"] == "substantive" for r in tool_rows.values())

six = {
    HFCO: {"tokens_hf_ollama": "168/167 (think=false), 164/163 (think=true)", "hypothesis": "BOS layer difference", "holds": False,
           "finding": "No BOS involved (the model has none). Same length and characters; `required` moves before `properties`. Equal JSON.",
           "headline": "excluded; the tool still labels it tool_schema and exits 1"},
    "gemma3:1b": {"tokens_hf_ollama": "16/15", "hypothesis": "BOS layer difference", "holds": True,
                  "finding": "Only the leading <bos> of the HF render. The runtime adds it: llama-server /tokenize of the Ollama string starts with <bos> (checked 2026-11-26). That check also saw other runtime token differences this comparison cannot see.",
                  "headline": "excluded"},
    "phi4-mini": {"tokens_hf_ollama": "12/74 (tools)", "hypothesis": "how the HF side passes tools / not supported", "holds": True,
                  "finding": "The HF template ignores the `tools` argument. Passing the same JSON string as a system message `tools` field makes the HF render byte-equal to Ollama's `tools` render, so the wrapper matches (the JSON text itself was copied, not compared).",
                  "also": "In multiturn_tool, Ollama's rendered tool_call is not valid JSON (a closing brace is missing): %s . There is no HF baseline for it, so it is not counted." % call,
                  "headline": "excluded (plain matches)"},
    "deepseek-r1:1.5b": {"tokens_hf_ollama": "14/11 (tools)", "hypothesis": "how the HF side passes tools / not supported", "holds": False,
                         "finding": "Tools play no part: neither string has tool text. The 3 tokens are the leading BOS (1, added by the runtime: prompt_eval_count 12 vs 11) and a trailing `<think>\\n` (2) that the HF render has and the prompt Ollama sends lacks. The same happens in `plain`.",
                         "headline": "included through `plain` (suffix_diff)",
                         "open": "The template blob now in the Ollama registry differs from the one used in the run; not investigated."},
    "ministral-3:3b": {"tokens_hf_ollama": "621/615 (tools)", "hypothesis": "date (dynamic_content) or whitespace", "holds": False,
                       "finding": "No date difference. Ollama's system prompt has an extra line `You cannot transcribe audio files or videos.` before `You cannot read nor transcribe...`; also tool JSON spacing and key order, the leading <s> (runtime: delta 1), and a trailing newline.",
                       "headline": "included (system_wrapper)"},
    "llama3.2:1b": {"tokens_hf_ollama": "191/163 (tools)", "hypothesis": "baseline unusable unless matched with Meta's own template", "holds": "matched",
                    "finding": "The chat_template in the public metadata of meta-llama/Llama-3.2-1B-Instruct (revision 9213176726f574b556790deb65791e0c5aa438b6, read 2026-11-28) equals the one rendered (3827 chars, sha256 5816fce10444...). `plain` differs only by BOS and the date line; `tools` and `multiturn_tool` differ in the system text and tool definitions (multiturn_tool drops the definitions).",
                    "headline": "included through the tool cases", "open": "Official tokenizer files are gated and were not compared."},
}

out = {"schema": "chatparity.classification/0.1", "date": "2026-11-28",
       "source": {"file": os.path.basename(survey_path), "sha256": op.sha256(open(survey_path, "rb").read()),
                  "ollama_version": survey["ollama_version"]},
       "rule": "A model counts when at least one case has a usable HF baseline and a tool_schema, system_wrapper, suffix_diff or content_diff difference (SPEC.md). One exception by hand: reordered JSON keys with equal objects.",
       "headline": {"models_with_substantive_difference": n, "models": len(M),
                    "tools_case_substantive": tool_n, "tools_case_with_usable_baseline": len(tool_rows)},
       "six": six, "models": models, "rows": rows}
assert all(models[k]["substantive"] == (not six[k]["headline"].startswith("excluded")) for k in six), "six vs rows"
with open(os.path.join(HERE, "classification_20261128.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
    f.write("\n")
print(json.dumps(out["headline"]), [k for k, v in models.items() if v["substantive"]])
for r in rows:
    if r["think"] is not True:
        print(r["model"], r["case"], r["verdict"], "+".join(r["tool_categories"]))
