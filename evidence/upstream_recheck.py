"""Re-check four rendering findings of Ollama 0.32.9 on another version, plus a raw experiment (granite, qwen3 as control).

  python evidence/upstream_recheck.py selftest SURVEY.json     # offline: detectors vs the 0.32.9 strings
  python evidence/upstream_recheck.py hf granite|qwen3 SNAPSHOT_DIR  # needs transformers; condition B prompts
  python evidence/upstream_recheck.py render SURVEY.json        # Ollama, _debug_render_only, 1 model at a time
  python evidence/upstream_recheck.py raw granite|qwen3 [en]     # Ollama, real generation; en = the 0.32.9 English inputs
  python evidence/upstream_recheck.py tables                    # offline: markdown for the raw runs, this and 0.32.9

SURVEY.json is the 0.32.9 survey result (parity_results_1128_all.json, not in this repository).
Never pulls or deletes a model. Local paths are stripped from every saved response.

Raw conditions: A = /api/chat with tools; B = HF template string via /api/generate raw;
C = Ollama's own rendered string via /api/generate raw. A vs C isolates the parser, B vs C the template.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chatparity as op

DATE = "20261128"
CASES = op.load_cases(json.load(open(os.path.join(op.HERE, "cases.json"), encoding="utf-8")))
BY_ID = {c["id"]: c for c in CASES}
TOOLS = BY_ID["tools"]["tools"]
# think follows the 0.32.9 experiment: qwen3 with thinking off on both sides
RAW = {"granite": {"tag": "granite3.1-dense:2b", "hf": "ibm-granite/granite-3.1-2b-instruct", "think": None},
       "qwen3": {"tag": "qwen3:0.6b", "hf": "Qwen/Qwen3-0.6B", "think": False}}
QUESTIONS = {"tokyo": "東京の天気を教えて", "osaka": "大阪の現在の気温を調べて", "sapporo": "札幌に傘は必要？天気を確認して"}
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 256}
RUNS = 3
# model -> (case id, think values), as measured on 0.32.9
TARGETS = {"granite3.1-dense:2b": ("tools", [None]), "phi4-mini": ("multiturn_tool", [None]),
           "deepseek-r1:1.5b": ("tools", [False, True]), "llama3.2:1b": ("multiturn_tool", [None])}
GRANITE_INSTRUCTION = "respond with <|tool_call|>"
GRANITE_EARLY_CLOSE = "You are Granite, developed by IBM.<|end_of_text|>"
PHI_CALL = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.S)


def parses(s):
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def detect(model, text):
    """-> (state, excerpt). state: reproduced / not_reproduced / precondition_missing."""
    if model.startswith("granite"):
        if "get_weather" not in text:
            return "precondition_missing", text[:300]
        hit = GRANITE_INSTRUCTION not in text  # <|end_of_text|> is reported separately (end_of_text_facts)
        return ("reproduced" if hit else "not_reproduced"), text.split("<|start_of_role|>tools")[0]
    if model.startswith("phi4"):
        m = PHI_CALL.search(text)
        if not m:
            return "precondition_missing", text[-300:]
        call = m.group(1)
        if parses(call):
            return "not_reproduced", m.group(0)
        one_brace = call.endswith("]") and parses(call[:-1] + "}]")
        return ("reproduced" if one_brace else "not_reproduced"), m.group(0)
    if model.startswith("deepseek"):
        if "What is the weather in Tokyo" not in text:
            return "precondition_missing", text[:300]
        return ("not_reproduced" if "get_weather" in text else "reproduced"), text
    if model.startswith("llama3.2"):
        if '"temp_c"' not in text.replace("\\", ""):
            return "precondition_missing", text[-300:]
        # the assistant history also names get_weather, so look for the definition's description
        return ("not_reproduced" if "Get the current weather for a city." in text else "reproduced"), text
    raise ValueError(model)


def end_of_text_facts(text):
    parts = text.split("<|end_of_text|>")
    return {"instruction_present": GRANITE_INSTRUCTION in text, "end_of_text_count": len(parts) - 1,
            "system_block": parts[0] + "<|end_of_text|>"}


FIXES = {  # smallest edit of a 0.32.9 string that must flip the detector
    "granite3.1-dense:2b": lambda t: t.replace(
        GRANITE_EARLY_CLOSE, "You are Granite, developed by IBM. You MUST respond with <|tool_call|>.<|end_of_text|>"),
    "phi4-mini": lambda t: t.replace("]<|/tool_call|>", "}]<|/tool_call|>"),
    "deepseek-r1:1.5b": lambda t: "get_weather\n" + t,
    "llama3.2:1b": lambda t: "Get the current weather for a city.\n" + t,
}


def old_rows(survey_path):
    """{(model, think): 0.32.9 row} for the four targets, plus per-model metadata."""
    survey = json.load(open(survey_path, encoding="utf-8"))
    rows, meta = {}, {}
    for m in survey["models"]:
        if m["ollama"] not in TARGETS:
            continue
        meta[m["ollama"]] = dict(m["ollama_meta"], version=survey["ollama_version"])
        for c in m["cases"]:
            if c["case"] == TARGETS[m["ollama"]][0]:
                rows[(m["ollama"], c["think"])] = c
    return rows, meta


def selftest(survey_path):
    rows, _ = old_rows(survey_path)
    assert len(rows) == 5, sorted(map(str, rows))
    for (model, think), c in rows.items():
        state = detect(model, c["ollama_text"])[0]
        flipped = detect(model, FIXES[model](c["ollama_text"]))[0]
        print(model, think, "0.32.9:", state, "| after fix:", flipped)
        assert (state, flipped) == ("reproduced", "not_reproduced"), model
    ok = '{"name": "get_weather", "arguments": {"city": "x"}}'
    assert judge("<|tool_call|>[%s]" % ok) == {"prefix": "<|tool_call|>", "valid_call": True}
    assert judge("<tool_call>[%s]" % ok) == {"prefix": "<tool_call>", "valid_call": True}
    assert judge("[function call]%s" % ok) == {"prefix": "[function call]", "valid_call": True}
    assert judge("<|tool_call|>[%s" % ok) == {"prefix": "<|tool_call|>", "valid_call": False}
    assert judge("<tool_call>\n%s\n</tool_call>" % ok) == {"prefix": "<tool_call>", "valid_call": True}
    assert judge("It is sunny.") == {"prefix": "none", "valid_call": False}
    print("selftest ok")


def prompts_path(key):
    return os.path.join(HERE, "%s_hf_prompts_%s.json" % (key, DATE))


def judge(text):
    """Leading marker and, separately, whether what follows is a valid get_weather call."""
    text = (text or "").strip()
    wrapped = re.match(r"^<tool_call>\s*(\{.*\})\s*</tool_call>$", text, re.S)  # qwen3's own form
    if wrapped:
        text = "<tool_call>" + wrapped.group(1)
    prefix = next((p for p in ("<|tool_call|>", "<tool_call>", "[function call]") if text.startswith(p)), "none")
    body = text if prefix == "none" else text[len(prefix):].strip()
    try:
        calls = json.loads(body)
    except ValueError:
        return {"prefix": prefix, "valid_call": False}
    calls = calls if isinstance(calls, list) else [calls]
    valid = bool(calls) and all(isinstance(c, dict) and c.get("name") == "get_weather"
                                and isinstance((c.get("arguments") or {}).get("city"), str) for c in calls)
    return {"prefix": prefix, "valid_call": valid}


def hf(key, snapshot):
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(snapshot)
    think = RAW[key]["think"]
    kw = {} if think is None else {"enable_thinking": think}
    prompts = {k: tok.apply_chat_template([{"role": "user", "content": q}], tools=TOOLS,
                                          add_generation_prompt=True, tokenize=False, **kw) for k, q in QUESTIONS.items()}
    save(prompts_path(key), {"source": RAW[key]["hf"], "think": think, "revision": os.path.basename(snapshot.rstrip("/")),
                      "transformers": transformers.__version__, "questions": QUESTIONS, "tools": TOOLS, "prompts": prompts})
    print(prompts["tokyo"])


def save(path, obj):
    s = json.dumps(obj, ensure_ascii=False, indent=1)
    assert os.path.expanduser("~") not in s, "local path in output"
    with open(path, "w", encoding="utf-8") as f:
        f.write(s + "\n")


class Logged(op.Ollama):
    """Keeps every request and response. /api/show is cut to the fields without local paths."""
    def __init__(self):
        super().__init__()
        self.log = []

    def call(self, path, body=None):
        r = super().call(path, body)
        kept = r
        if path == "/api/show":
            kept = {k: r.get(k) for k in ("template", "system", "capabilities", "renderer", "parser", "details", "error")}
        elif path == "/api/tags":
            kept = {"models": [{k: m.get(k) for k in ("name", "digest")} for m in r.get("models") or []]}
        elif path == "/api/generate":
            kept = {k: v for k, v in r.items() if k != "context"}
        self.log.append({"path": path, "request": body, "response": kept})
        return r


def installed(client):
    return {m["name"]: m["digest"] for m in client.call("/api/tags").get("models") or []}


def render(survey_path):
    selftest(survey_path)
    rows, old_meta = old_rows(survey_path)
    client = Logged()
    version = client.call("/api/version")["version"]
    out = {"ollama_version": version, "models": []}
    md = ["# Ollama %s vs 0.32.9: four rendering findings (_debug_render_only, same inputs)" % version, "",
          "| model | case | think | digest 0.32.9 -> now | 0.32.9 | now | string identical |", "|---|---|---|---|---|---|---|"]
    detail = []
    for tag, (case_id, thinks) in TARGETS.items():
        have = installed(client)
        digest = have.get(tag) or have.get(tag + ":latest")
        rec = {"model": tag, "case": case_id, "digest": digest, "results": []}
        out["models"].append(rec)
        if not digest:
            rec["error"] = "not installed"
            md.append("| %s | %s | - | %s -> not installed | reproduced | not measured | - |" % (tag, case_id, old_meta[tag]["digest"]))
            continue
        start = len(client.log)
        got = op.render_ollama([BY_ID[case_id]], tag, client, thinks=thinks)
        rec.update(meta=got["ollama"], exchanges=client.log[start:])
        for job, think in zip(got["jobs"], thinks):
            old = rows[(tag, think)]["ollama_text"]
            if "text" in job:
                state, excerpt = detect(tag, job["text"])
            else:
                state, excerpt = "error", job["error"]
            _, old_excerpt = detect(tag, old)
            rec["results"].append({"think": think, "state": state, "excerpt": excerpt, "excerpt_0_32_9": old_excerpt,
                                   "rendered_template": job.get("text"), "rendered_template_0_32_9": old,
                                   "identical": job.get("text") == old})
            if tag.startswith("granite") and "text" in job:
                facts = {"HF 3.1 template": end_of_text_facts(rows[(tag, think)]["hf_text"]),
                         "Ollama 0.32.9": end_of_text_facts(old), "Ollama " + version: end_of_text_facts(job["text"])}
                rec["results"][-1]["granite_facts"] = facts
                detail += ["", "## granite: instruction and <|end_of_text|>, same input", "",
                           "| string | `<|tool_call|>` instruction | `<|end_of_text|>` count | system block |", "|---|---|---|---|"]
                detail[-2:-2] = ["`<|end_of_text|>` count is the same as HF's, so there is no extra one. The difference is its "
                                 "position: Ollama closes the system block right after \"IBM.\", where HF continues with the instruction.", ""]
                detail += ["| %s | %s | %d | `%s` |" % (k, v["instruction_present"], v["end_of_text_count"],
                           v["system_block"].replace("\n", "\\n").replace("|", "\\|")) for k, v in facts.items()]
            md.append("| %s | %s | %s | %s -> %s | reproduced | %s | %s |" % (
                tag, case_id, think, old_meta[tag]["digest"], digest[:12], state, "yes" if job.get("text") == old else "no"))
            detail += ["", "## %s think=%s" % (tag, think), "", "0.32.9:", "```", old_excerpt, "```", version + ":", "```", excerpt, "```"]
        print(tag, [(x["think"], x["state"], x["identical"]) for x in rec["results"]], flush=True)
    name = os.path.join(HERE, "upstream_recheck_%s_%s" % (version, DATE))
    save(name + ".json", out)
    with open(name + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md + detail) + "\n")


def previous():
    """The 0.32.9 English A/B/C run, {tag: model record}, and its question texts."""
    prev = json.load(open(os.path.join(HERE, "tool_call_experiment_%s.json" % DATE), encoding="utf-8"))
    assert (prev["options"], prev["runs"], prev["tools"]) == (OPTIONS, RUNS, TOOLS)
    return {m["model"]: m for m in prev["models"]}, prev["questions"]


def raw(key, lang="ja"):
    tag, think = RAW[key]["tag"], RAW[key]["think"]
    extra = {} if think is None else {"think": think}
    if lang == "en":  # the very strings sent on 0.32.9, not a re-render
        models, questions = previous()
        old_q = {q["id"]: q["prompts"] for q in models[tag]["questions"]}
        hfp = {"prompts": {k: v["raw_hf"] for k, v in old_q.items()}}
    else:
        questions = QUESTIONS
        hfp = json.load(open(prompts_path(key), encoding="utf-8"))
    client = Logged()
    version = client.call("/api/version")["version"]
    cases = op.load_cases({"schema": op.SCHEMA_CASES, "cases": [
        {"id": k, "tools": TOOLS, "messages": [{"role": "user", "content": q}]} for k, q in questions.items()]})
    got = op.render_ollama(cases, tag, client, thinks=(think,))  # also unloads other models
    own = {j["case"]: j["text"] for j in got["jobs"]}
    if lang == "en":
        for qid, prompts in old_q.items():
            print(qid, "Ollama render identical to 0.32.9:", own[qid] == prompts["raw_ollama"])
    out = {"ollama": got["ollama"], "options": OPTIONS, "runs": RUNS, "questions": questions, "tools": TOOLS, "results": []}
    name = os.path.join(HERE, "upstream_recheck_%s_%s_raw_%s" % (version, key + ("_en" if lang == "en" else ""), DATE))
    if os.path.exists(name + ".json"):  # resume: a run cut off by the 300 s lane keeps its finished cells
        old = json.load(open(name + ".json", encoding="utf-8"))
        assert (old["ollama"], old["options"], old["questions"]) == (out["ollama"], OPTIONS, QUESTIONS), "stale file"
        out = old
    done = {(x["question"], x["condition"]) for x in out["results"] if len(x["runs"]) == RUNS}
    for qid, question in questions.items():
        for cond in ("A", "B", "C"):
            if (qid, cond) in done:
                continue
            runs = []
            for _ in range(RUNS):
                if cond == "A":
                    path, body = "/api/chat", {"model": tag, "messages": [{"role": "user", "content": question}],
                                               "tools": TOOLS, "stream": False, "options": OPTIONS, **extra}
                else:
                    path, body = "/api/generate", {"model": tag, "prompt": hfp["prompts"][qid] if cond == "B" else own[qid],
                                                   "raw": True, "stream": False, "options": OPTIONS}
                r = client.call(path, body)
                if r.get("error"):
                    raise RuntimeError("%s %s: %s" % (qid, cond, r["error"]))
                text = (r.get("message") or {}).get("content") if cond == "A" else r.get("response")
                calls = (r.get("message") or {}).get("tool_calls")
                runs.append(dict(client.log[-1], text=text, tool_calls=calls, **judge(text)))
            out["results"].append({"question": qid, "condition": cond, "runs": runs})
            save(name + ".json", out)
            print(qid, cond, repr(runs[0]["text"])[:120], runs[0]["tool_calls"], flush=True)


def cell(text):
    return (text or "")[:200].replace("\n", "\\n").replace("|", "\\|")


def table_rows(question, cond, runs):
    """One line per distinct output, with the run numbers that produced it."""
    seen = {}
    for i, x in enumerate(runs, 1):
        calls = [c.get("function", c) for c in x.get("tool_calls") or []]
        text = x["text"] if "text" in x else x.get("response", x.get("content"))
        seen.setdefault((text or "", json.dumps(calls, ensure_ascii=False) if calls else "none"), []).append(i)
    out = []
    for (text, calls), nums in seen.items():
        j = judge(text)
        out.append("| %s | %s | %s | %s | %s | %s | %s | `%s` |" % (
            question, cond, ",".join(map(str, nums)), j["prefix"], j["valid_call"],
            "get_weather" in text, calls, cell(text)))
    return out


HEAD = ["| question | cond | runs | leading marker | output is a valid call | mentions get_weather | parsed tool_calls | output (first 200) |",
        "|---|---|---|---|---|---|---|---|"]
LEGEND = "A = /api/chat with tools; B = HF template string, raw; C = Ollama's rendered string, raw."


def tables():
    english = {}
    for key, name in [(k, k + suffix) for k in RAW for suffix in ("", "_en")]:
        for fn in sorted(os.listdir(HERE)):
            if not (fn.startswith("upstream_recheck_") and fn.endswith("_%s_raw_%s.json" % (name, DATE))):
                continue
            d = json.load(open(os.path.join(HERE, fn), encoding="utf-8"))
            md = ["# %s on Ollama %s, think=%s, %s, %d runs each" % (
                      d["ollama"]["tag"], d["ollama"]["version"], RAW[key]["think"], json.dumps(d["options"]), d["runs"]),
                  "", LEGEND, "Questions: " + " / ".join("%s = %s" % kv for kv in d["questions"].items()), ""] + HEAD
            for x in d["results"]:
                md += table_rows(x["question"], x["condition"], x["runs"])
            if name.endswith("_en"):
                english[d["ollama"]["tag"]] = d
            write(os.path.join(HERE, fn[:-5] + ".md"), md)
    models, questions = previous()
    md = ["# Ollama 0.32.9: the earlier A/B/C run (tool_call_experiment_%s.json, read only)" % DATE, "", LEGEND,
          "Questions are English (%s)." % " / ".join(questions.values())]
    side = ["# The same English inputs on 0.32.9 and 0.40.19 (%s, %d runs each)" % (json.dumps(OPTIONS), RUNS), "",
            LEGEND, "Questions: " + " / ".join("%s = %s" % kv for kv in questions.items())]
    for tag, m in models.items():
        assert m["ollama"]["version"] == "0.32.9"
        rows = {(q["id"], cond): table_rows(q["id"], cond, q["results"][way]) for q in m["questions"]
                for cond, way in (("A", "chat"), ("B", "raw_hf"), ("C", "raw_ollama"))}
        md += ["", "## %s (digest %s)" % (tag, m["ollama"]["digest"][:12]), ""] + HEAD + sum(rows.values(), [])
        if tag not in english:
            continue
        new = english[tag]
        newrows = {(x["question"], x["condition"]): x["runs"] for x in new["results"]}
        assert new["ollama"]["digest"] == m["ollama"]["digest"] and set(newrows) == set(rows)
        for version, table in (("0.32.9", rows), (new["ollama"]["version"],
                                                  {k: table_rows(k[0], k[1], v) for k, v in newrows.items()})):
            side += ["", "## %s on %s" % (tag, version), ""] + HEAD + sum((table[k] for k in rows), [])
        side += ["", "| %s: runs out of 9 | A parsed tool_calls | A call-shaped text left in content | B valid call | C valid call |" % tag,
                 "|---|---|---|---|---|"]
        old_runs = {(q["id"], cond): q["results"][way] for q in m["questions"]
                    for cond, way in (("A", "chat"), ("B", "raw_hf"), ("C", "raw_ollama"))}
        for version, runs in (("0.32.9", old_runs), (new["ollama"]["version"], newrows)):
            flat = lambda cond: [x for k, v in runs.items() if k[1] == cond for x in v]
            text = lambda x: x["text"] if "text" in x else x.get("response", x.get("content"))
            side.append("| %s | %d | %d | %d | %d |" % (
                version, sum(bool(x.get("tool_calls")) for x in flat("A")),
                sum(judge(text(x))["valid_call"] and not x.get("tool_calls") for x in flat("A")),
                sum(judge(text(x))["valid_call"] for x in flat("B")), sum(judge(text(x))["valid_call"] for x in flat("C"))))
    write(os.path.join(HERE, "upstream_recheck_0.32.9_english_raw_%s.md" % DATE), md)
    if english:
        write(os.path.join(HERE, "upstream_recheck_english_by_version_%s.md" % DATE), side)


def write(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"selftest": selftest, "hf": hf, "render": render, "raw": raw, "tables": tables}[sys.argv[1]](*sys.argv[2:])
