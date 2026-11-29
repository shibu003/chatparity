"""Does the template difference change what the model does? Needs Ollama, jinja2, tokenizers.

  python evidence/tool_call_experiment.py HF_HUB_CACHE

Three ways to ask the same question, temperature 0, fixed seed, 3 runs each:
  chat        /api/chat with tools (Ollama's template and Ollama's tool-call parser)
  raw_hf      the HF chat template's string -> /api/generate with raw: true
  raw_ollama  Ollama's own rendered string  -> /api/generate with raw: true
`raw_*` differ from each other only in the template; `chat` vs `raw_ollama` only in the parser.

Pass criteria, written from the HF templates before the first run (`post_hoc_literal_tool_call`
was added after it and does not change any outcome):
  granite: optional `<|tool_call|>`, then a JSON list of {"name": "get_weather", "arguments": {"city": str}}
  qwen3:   <tool_call> {"name": "get_weather", "arguments": {"city": str}} </tool_call>
  chat:    message.tool_calls holds get_weather with a string city
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chatparity as op

QUESTIONS = {"tokyo": "What is the weather in Tokyo right now?",
             "london": "Do I need an umbrella in London today?",
             "cairo": "How warm is it in Cairo at the moment?"}
MODELS = {"granite3.1-dense:2b": {"hf": "ibm-granite--granite-3.1-2b-instruct", "think": None, "shape": "granite"},
          "qwen3:0.6b": {"hf": "Qwen--Qwen3-0.6B", "think": False, "shape": "qwen3"}}
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 256}
RUNS = 3


def good_call(c):
    return (isinstance(c, dict) and c.get("name") == "get_weather"
            and isinstance((c.get("arguments") or {}).get("city"), str))


def judge_raw(shape, text):
    pat = r"^(?:<\|tool_call\|>)?\s*(\[.*\])$" if shape == "granite" else r"^<tool_call>\s*(\{.*\})\s*</tool_call>$"
    m = re.match(pat, text.strip(), re.S)
    if m:
        try:
            calls = json.loads(m.group(1))
        except ValueError:
            calls = None
        calls = calls if shape == "granite" else [calls]
        if calls and all(good_call(c) for c in calls):
            return "tool_call_shape"
    return "other_with_get_weather" if "get_weather" in text else "no_call"


def judge_chat(message):
    calls = message.get("tool_calls") or []
    if calls and all(good_call(c.get("function")) for c in calls):
        return "tool_calls"
    if calls:
        return "bad_tool_calls"
    return "leaked_text" if "get_weather" in (message.get("content") or "") else "no_call"


def literal_tool_call(text):
    """Post hoc: the text `<tool_call>` (plain tokens) followed by a good JSON list."""
    t = text.strip()
    return t.startswith("<tool_call>") and judge_raw("granite", t[len("<tool_call>"):].split("</tool_call>")[0]) == "tool_call_shape"


def demo():
    assert literal_tool_call('<tool_call>[{"name": "get_weather", "arguments": {"city": "x"}}]')
    assert not literal_tool_call('[function call]{"name": "get_weather"}')
    ok = '{"name": "get_weather", "arguments": {"city": "x"}}'
    assert judge_raw("granite", "<|tool_call|>[%s]" % ok) == "tool_call_shape"
    assert judge_raw("granite", "[function call]%s" % ok) == "other_with_get_weather"
    assert judge_raw("qwen3", "<tool_call>\n%s\n</tool_call>" % ok) == "tool_call_shape"
    assert judge_raw("qwen3", ok) == "other_with_get_weather"
    assert judge_raw("qwen3", "It is sunny.") == "no_call"
    assert judge_chat({"content": "[function call]%s" % ok}) == "leaked_text"


def main(cache):
    demo()
    client = op.Ollama()
    tools = json.load(open(os.path.join(op.HERE, "cases.json"), encoding="utf-8"))["tools"]["weather"]
    cases = op.load_cases({"schema": op.SCHEMA_CASES, "cases": [
        {"id": k, "tools": tools, "messages": [{"role": "user", "content": q}]} for k, q in QUESTIONS.items()]})
    out = {"schema": "chatparity.tool_call_experiment/0.1", "date": __import__("datetime").date.today().isoformat(),
           "options": OPTIONS, "runs": RUNS, "tools": tools, "questions": QUESTIONS, "models": []}
    for tag, cfg in MODELS.items():
        base = os.path.join(cache, "models--" + cfg["hf"])
        rev = sorted(os.listdir(os.path.join(base, "snapshots")))[-1]
        snap = os.path.join(base, "snapshots", rev)
        hf = op.render_hf(cases, snap, thinks=[cfg["think"]])
        ol = op.render_ollama(cases, tag, client, thinks=[cfg["think"]])  # also unloads other models
        tok = op.load_tokenizer(os.path.join(snap, "tokenizer.json"))[0]
        rec = {"model": tag, "ollama": ol["ollama"], "hf": dict(hf["hf"], source=cfg["hf"].replace("--", "/"), revision=rev),
               "think": cfg["think"], "questions": []}
        out["models"].append(rec)
        for h, o in zip(hf["jobs"], ol["jobs"]):
            q = {"id": h["case"], "prompts": {"raw_hf": h["text"], "raw_ollama": o["text"]}, "results": {}}
            rec["questions"].append(q)
            for way in ("chat", "raw_hf", "raw_ollama"):
                runs = []
                for _ in range(RUNS):
                    if way == "chat":
                        body = {"model": tag, "messages": [{"role": "user", "content": QUESTIONS[q["id"]]}],
                                "tools": tools, "stream": False, "options": OPTIONS}
                        if cfg["think"] is not None:
                            body["think"] = cfg["think"]
                        r = client.call("/api/chat", body)
                        msg = r.get("message") or {}
                        run = {"outcome": judge_chat(msg), "content": msg.get("content"),
                               "tool_calls": [c.get("function") for c in msg.get("tool_calls") or []]}
                    else:
                        r = client.call("/api/generate", {"model": tag, "prompt": q["prompts"][way], "raw": True,
                                                          "stream": False, "options": OPTIONS, "logprobs": True})
                        run = {"outcome": judge_raw(cfg["shape"], r.get("response") or ""), "response": r.get("response")}
                        # shows whether a marker is one special token or spelled out in text tokens
                        run["first_tokens"] = [x.get("token") for x in (r.get("logprobs") or [])[:6]]
                        run["post_hoc_literal_tool_call"] = literal_tool_call(r.get("response") or "")
                        run["prompt_tokens_expected"] = len(tok.encode(q["prompts"][way], add_special_tokens=False).ids)
                    if r.get("error"):
                        raise RuntimeError("%s %s %s: %s" % (tag, q["id"], way, r["error"]))
                    run.update(prompt_eval_count=r.get("prompt_eval_count"), eval_count=r.get("eval_count"),
                               done_reason=r.get("done_reason"))
                    runs.append(run)
                q["results"][way] = runs
                print(tag, q["id"], way, [x["outcome"] for x in runs],
                      repr((runs[0].get("response", runs[0].get("content")) or "")[:160]), runs[0].get("tool_calls") or "",
                      runs[0].get("prompt_eval_count"), runs[0].get("prompt_tokens_expected", ""), flush=True)
        with open(os.path.join(HERE, "tool_call_experiment_%s.json" % out["date"].replace("-", "")), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
