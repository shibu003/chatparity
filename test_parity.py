"""Tests for chatparity. No network, no Ollama, no third-party template files.

  python test_parity.py                       # unit tests (needs jinja2 + tokenizers)
  python test_parity.py golden-render  RESULTS.json HF_HUB_CACHE   # opt-in, needs jinja2 only
  python test_parity.py golden-compare RESULTS.json HF_HUB_CACHE   # opt-in, needs tokenizers only

The golden modes replay a survey result file that holds `hf_text` / `ollama_text`
(written with transformers.apply_chat_template) against tokenizer files already in a
local Hugging Face hub cache.
"""
import hashlib, json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chatparity as op

fails = []


def check(name, ok, detail=""):
    print("%-4s %s%s" % ("ok" if ok else "FAIL", name, "" if ok else "  " + str(detail)[:300]))
    if not ok:
        fails.append(name)


def write(d, name, obj):
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False))


# --------------------------------------------------------------- fixtures

TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}\n"
    "<|{{ m.role }}|>{{ m.content }}{% if m.tool_calls is defined %}[TC]{% endif %}\n"
    "{% endfor %}\n"
    "{% if tools %}TOOLS:{{ tools | tojson }}{% endif %}\n"
    "{% if enable_thinking is defined and not enable_thinking %}NOTHINK{% endif %}\n"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}\n"
)
TOOLS = [{"name": "f", "d": "東京"}]
CASES = {"schema": op.SCHEMA_CASES, "tools": {"t": TOOLS}, "cases": [
    {"id": "plain", "messages": [{"role": "user", "content": "héllo", "tool_calls": None}]},
    {"id": "tools", "tools": "t", "messages": [{"role": "user", "content": "weather?"}]},
    {"id": "mt", "tools": "t", "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {"city": "x"}}}]},
        {"role": "tool", "name": "f", "content": "{}"}]},
]}

# A tiny WordLevel tokenizer.json written by hand (format of the `tokenizers` library).
TOKENIZER = {
    "version": "1.0", "truncation": None, "padding": None,
    "added_tokens": [{"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": True}],
    "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
    "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "<s>": 1, "hello": 2, "world": 3}, "unk_token": "[UNK]"},
}


class FakeOllama:
    def __init__(self, unsupported=()):
        self.calls, self.unsupported = [], unsupported

    def call(self, path, body=None):
        self.calls.append((path, body))
        if path == "/api/version":
            return {"version": "9.9.9"}
        if path == "/api/tags":
            return {"models": [{"name": "m:1", "model": "m:1", "digest": "d" * 64}]}
        if path == "/api/ps":
            return {"models": [{"name": "other:1"}]}
        if path == "/api/show":
            return {"template": "{{ .Prompt }}", "capabilities": ["completion", "tools"]}
        if path == "/api/generate":
            return {}
        if path == "/api/chat":
            if body.get("tools") and "tools" in self.unsupported:
                return {"error": "registry.ollama.ai/library/m:1 does not support tools"}
            return {"_debug_info": {"rendered_template": "OL:" + json.dumps(body["messages"])}}
        return {"error": "unexpected path " + path}


# ------------------------------------------------------------------ tests

def t_cases():
    cases = op.load_cases(CASES)
    check("cases: tools name resolves to the list", cases[1]["tools"] == TOOLS and cases[0]["tools"] is None)
    with open(os.path.join(op.HERE, "cases.json"), encoding="utf-8") as f:
        default = op.load_cases(json.load(f))
    check("cases: shipped cases.json loads (3 cases)", [c["id"] for c in default] == ["plain", "tools", "multiturn_tool"])
    for bad, why in [({"schema": "x", "cases": []}, "wrong schema"),
                     ({"schema": op.SCHEMA_CASES, "cases": [{"messages": []}]}, "missing id"),
                     ({"schema": op.SCHEMA_CASES, "cases": [{"id": "a", "tools": "nope", "messages": [{"role": "user", "content": "x"}]}]}, "unknown tools name"),
                     ({"schema": op.SCHEMA_CASES, "cases": [{"id": "a", "messages": [{"role": "assistant", "content": "", "tool_calls": [
                         {"type": "function", "function": {"name": "f", "arguments": "{\"city\": \"x\"}"}}]}]}]}, "string arguments")]:
        try:
            op.load_cases(bad)
            check("cases: rejects " + why, False, "no error")
        except ValueError:
            check("cases: rejects " + why, True)


def t_dialect():
    msgs = op.load_cases(CASES)[2]["messages"]
    ol = op.to_ollama_messages(msgs)
    check("dialect: tool message uses tool_name", ol[2].get("tool_name") == "f" and "name" not in ol[2])
    check("dialect: tool_calls drop type, keep dict arguments",
          ol[1]["tool_calls"] == [{"function": {"name": "f", "arguments": {"city": "x"}}}])
    check("dialect: input not mutated", msgs[2].get("name") == "f")


def t_render_hf(d):
    write(d, "tokenizer_config.json", {"chat_template": "CONFIG", "bos_token": {"content": "<s>", "special": True},
                                       "eos_token": "</s>"})
    write(d, "chat_template.jinja", TEMPLATE)
    r = op.render_hf(op.load_cases(CASES), d, thinks=[False, None])
    check("hf: schema", r.get("schema") == op.SCHEMA_RENDER)
    jobs = {(j["case"], j["flags"]["think"]): j for j in r["jobs"]}
    got = jobs[("tools", False)].get("text")
    # expected string produced by transformers 5.24.1 render_jinja_template on the same inputs
    want = '<s><|user|>weather?TOOLS:[{"name": "f", "d": "東京"}]NOTHINK<|assistant|>'
    check("hf: transformers-compatible render (trim/lstrip, tojson ensure_ascii=False, dict bos)", got == want, repr(got))
    check("hf: chat_template.jinja wins over tokenizer_config", "CONFIG" not in (got or ""))
    check("hf: think=None does not set enable_thinking", "NOTHINK" not in jobs[("tools", None)]["text"])
    check("hf: None-valued keys dropped before render", "[TC]" not in jobs[("plain", None)]["text"])
    check("hf: flags recorded", jobs[("tools", False)]["flags"] == {"add_generation_prompt": True, "think": False})
    meta = r["hf"]
    check("hf: template sha256 recorded", meta.get("template_sha256") == hashlib.sha256(TEMPLATE.encode()).hexdigest())
    check("hf: bos/eos recorded", (meta.get("bos_token"), meta.get("eos_token")) == ("<s>", "</s>"))
    check("hf: template variables recorded", {"tools", "enable_thinking", "messages"} <= set(meta.get("template_variables") or []))
    check("hf: cases sha256 recorded", len(r.get("cases_sha256") or "") == 64)
    check("hf: no ollama model in the HF render", "ollama" not in r and "tag" not in meta)
    check("hf: local path not written", d not in json.dumps(r, ensure_ascii=False), meta.get("source"))
    # template from tokenizer_config only, raising: the job records an error, the run continues
    d2 = os.path.join(d, "raise")
    os.mkdir(d2)
    write(d2, "tokenizer_config.json", {"chat_template": "{{ raise_exception('nope') }}"})
    r2 = op.render_hf(op.load_cases(CASES), d2)
    check("hf: raise_exception becomes a job error", all("nope" in (j.get("error") or "") for j in r2["jobs"]), r2["jobs"][:1])
    return r


def t_render_ollama():
    fake = FakeOllama(unsupported=("tools",))
    r = op.render_ollama(op.load_cases(CASES), "m:1", fake, thinks=[True, None])
    o = r["ollama"]
    check("ollama: version, tag, full digest, template sha recorded",
          (o.get("version"), o.get("tag"), o.get("digest"), o.get("template_sha256")) ==
          ("9.9.9", "m:1", "d" * 64, hashlib.sha256(b"{{ .Prompt }}").hexdigest()), o)
    chats = [b for p, b in fake.calls if p == "/api/chat"]
    check("ollama: render-only requests", chats and all(b.get("_debug_render_only") is True for b in chats))
    check("ollama: think sent only when set", any(b.get("think") is True for b in chats) and any("think" not in b for b in chats))
    check("ollama: messages in Ollama dialect", any('"tool_name": "f"' in json.dumps(b["messages"]) for b in chats))
    check("ollama: other runners unloaded first", ("/api/generate", {"model": "other:1", "keep_alive": 0}) in fake.calls)
    paths = {p for p, _ in fake.calls}
    check("ollama: only read/render endpoints used (no pull/delete)", paths <= {"/api/version", "/api/tags", "/api/ps", "/api/show", "/api/generate", "/api/chat"}, paths)
    errs = [j for j in r["jobs"] if j.get("error")]
    check("ollama: unsupported tools recorded as job error", errs and all("does not support" in j["error"] for j in errs))
    return r


def t_compare(d, hf):
    tok = os.path.join(d, "tokenizer.json")
    write(d, "tokenizer.json", TOKENIZER)
    hf = json.loads(json.dumps(hf))
    for j in hf["jobs"]:
        j["text"] = "<s> hello world"
    ol = {"schema": op.SCHEMA_RENDER, "cases_sha256": hf["cases_sha256"],
          "ollama": {"tag": "m:1", "version": "9.9.9", "digest": "d" * 64, "template_sha256": "t" * 64},
          "jobs": [dict(j, text="hello world") for j in hf["jobs"]]}
    ol["jobs"][-1] = {"case": ol["jobs"][-1]["case"], "flags": ol["jobs"][-1]["flags"], "error": "x does not support tools"}
    res = op.compare(hf, ol, tok)
    check("compare: schema", res.get("schema") == op.SCHEMA_RESULT)
    check("compare: tokenizer sha256 = file bytes", res.get("tokenizer_sha256") == hashlib.sha256(open(tok, "rb").read()).hexdigest())
    check("compare: both sides' hashes carried", res["hf"].get("template_sha256") == hf["hf"]["template_sha256"]
          and res["ollama"].get("digest") == "d" * 64)
    c0 = res["cases"][0]
    check("compare: token counts via tokenizers", (c0.get("hf_tokens"), c0.get("ollama_tokens"), c0.get("first_diff_index")) == (3, 2, 0), c0)
    check("compare: bos difference classified (the space after <s> stays)", c0.get("categories") == ["bos_eos", "whitespace"], c0.get("categories"))
    check("compare: ollama 'does not support' -> error_unsupported", res["cases"][-1].get("categories") == ["error_unsupported"])
    hf_err = json.loads(json.dumps(hf))
    hf_err["jobs"][-1] = dict(hf_err["jobs"][-1], error="TemplateError: roles must alternate")
    hf_err["jobs"][-1].pop("text")
    both = op.compare(hf_err, ol, tok)["cases"][-1]
    check("compare: errors on both sides are both kept", both.get("categories") == ["error_hf_render", "error_unsupported"]
          and set(both.get("errors") or {}) == {"hf", "ollama"}, both)
    check("compare: local tokenizer path not written", d not in json.dumps(res, ensure_ascii=False))
    try:
        op.compare(hf, dict(ol, cases_sha256="0" * 64), tok)
        check("compare: refuses renders from different cases files", False, "no error")
    except ValueError:
        check("compare: refuses renders from different cases files", True)
    return tok


def t_classify():
    u, bos = "What is the weather in Tokyo right now?", "<s>"
    base = "<|im_start|>system\n# Tools\n{\"name\": \"get_weather\"}<|im_end|>\n<|im_start|>user\n" + u + "<|im_end|>\n<|im_start|>assistant\n"
    for hf, ol, want, tools in [
        (base, base, ["match"], True),
        (base, base.replace("system\n", "system\n\n\n"), ["whitespace"], True),
        ("Today Date: 26 Nov 2026\n" + base, "Today Date: 01 Jan 2025\n" + base, ["dynamic_content"], True),
        (base, base.replace('{"name": "get_weather"}', "{get_weather map[city:string]}"), ["tool_schema"], True),
        (base, base.replace(u, u + " /think"), ["content_diff"], True),
        (base + "<think>\n", base, ["suffix_diff"], True),
        (bos + base, bos + bos + base, ["bos_eos"], True),
        (bos + base, base, ["bos_eos"], True),
        (base + "</s>", base, ["suffix_diff"], True),  # only the leading BOS is bos_eos
        # a special token that differs in the middle is not the automatic BOS/EOS
        ("<|system|>A.<|end|>\n<|user|>\nhi", "<|system|>A.</s><|end|>\n<|user|>\nhi", ["system_wrapper"], False),
        # a date line on one side only (llama3.2, granite)
        ("Cutoff: 2023\nToday Date: 28 Nov 2026\n\n" + base, "Cutoff: 2023\n\n" + base, ["dynamic_content"], True),
        ("Today's Date: November 28, 2026.\nYou are G.\n" + base, "You are G.\n" + base, ["dynamic_content"], True),
        (bos + "Today Date: 28 Nov 2026\n" + base, base, ["bos_eos", "dynamic_content"], True),
        ("<|user|>\nhi<|end|>\n", "<|system|>\nBe nice.<|end|>\n<|user|>\nhi<|end|>\n", ["system_wrapper"], False),
    ]:
        got, _ = op.classify(hf, ol, u if tools else "hi", ("get_weather",) if tools else (), bos, "</s>")
        check("classify: %s" % want[0], got == want, got)


def t_exit_codes(d, hf, tok):
    """compare exits 1 on substantive differences only; --strict adds whitespace, bos_eos, dynamic_content."""
    def run(h_text, o_text, *flags):
        h = json.loads(json.dumps(hf))
        for j in h["jobs"]:
            j.update(text=h_text, user_text="hello", tool_markers=[])
        o = {"schema": op.SCHEMA_RENDER, "cases_sha256": h["cases_sha256"], "ollama": {"tag": "m:1"},
             "jobs": [dict(j, text=o_text) for j in h["jobs"]]}
        write(d, "x_hf.json", h)
        write(d, "x_ol.json", o)
        return op.main(["compare", os.path.join(d, "x_hf.json"), os.path.join(d, "x_ol.json"), "--tokenizer", tok,
                        "--out", os.path.join(d, "x_res.json")] + list(flags))
    for name, h_text, o_text, default, strict in [
        ("match", "hello world", "hello world", 0, 0),
        ("whitespace", "hello world", "hello  world", 0, 1),
        ("bos_eos", "<s>hello world", "hello world", 0, 1),
        ("dynamic_content", "Today Date: 28 Nov 2026\nhello world", "hello world", 0, 1),
        ("json_key_order", 'hello {"a": 1, "b": 2}', 'hello {"b": 2, "a": 1}', 0, 1),
        ("system_wrapper", "world hello", "hello", 1, 1),
        ("suffix_diff", "hello<think>", "hello", 1, 1),
    ]:
        got = (run(h_text, o_text), run(h_text, o_text, "--strict"))
        check("exit: %s -> %d, --strict %d" % (name, default, strict), got == (default, strict), got)


def t_warning(d, tok, hf):
    """A non-substantive difference exits 0 but is still announced."""
    h = json.loads(json.dumps(hf))
    for j in h["jobs"]:
        j.update(text="hello  world", user_text="hello", tool_markers=[])
    write(d, "w_hf.json", h)
    write(d, "w_ol.json", {"schema": op.SCHEMA_RENDER, "cases_sha256": h["cases_sha256"], "ollama": {"tag": "m:1"},
                           "jobs": [dict(j, text="hello world") for j in h["jobs"]]})
    p = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import chatparity; sys.exit(chatparity.main(sys.argv[1:]))" % HERE,
                        "compare", os.path.join(d, "w_hf.json"), os.path.join(d, "w_ol.json"), "--tokenizer", tok,
                        "--out", os.path.join(d, "w_res.json")], capture_output=True, text=True)
    check("warning: exit 0 and names the category on stderr", p.returncode == 0 and "warning" in p.stderr and "whitespace" in p.stderr, p.stderr[-300:])


def t_redirect_drops_token():
    import urllib.request
    h = op.NoAuthAcrossHosts()
    req = lambda: urllib.request.Request("https://huggingface.co/r/resolve/main/tokenizer.json", headers={"Authorization": "Bearer secret"})
    other = h.redirect_request(req(), None, 302, "Found", {}, "https://cdn.example.net/blob?sig=1")
    same = h.redirect_request(req(), None, 307, "Temporary", {}, "https://huggingface.co/api/resolve-cache/x")
    check("redirect: token dropped when the host changes", not other.has_header("Authorization"), other.header_items())
    check("redirect: token kept on the same host", same.get_header("Authorization") == "Bearer secret")


def t_dependency_split(d, hf_dir, tok):
    """Each stage must run with the other stage's library absent (not just import)."""
    hf_json, ol_json = os.path.join(d, "hf.json"), os.path.join(d, "ol.json")
    code = ("import sys, json; sys.path.insert(0, %r); sys.modules[%r] = None\n"
            "import %s as op\n%s")
    render = "r = op.render_hf(op.load_cases(json.load(open(%r))), %r, thinks=[False]); json.dump(r, open(%r, 'w'))" % (
        os.path.join(d, "cases.json"), hf_dir, hf_json)
    write(d, "cases.json", CASES)
    p = subprocess.run([sys.executable, "-c", code % (HERE, "tokenizers", op.__name__, render)], capture_output=True, text=True)
    check("split: render_hf runs with tokenizers blocked", p.returncode == 0 and os.path.exists(hf_json), p.stderr[-300:])
    if p.returncode:
        return
    hf = json.load(open(hf_json))
    for j in hf["jobs"]:
        j["text"] = "<s> hello"
    json.dump(hf, open(hf_json, "w"))
    json.dump({"schema": op.SCHEMA_RENDER, "cases_sha256": hf["cases_sha256"], "ollama": {"tag": "m:1"},
               "jobs": [dict(j, text="hello") for j in hf["jobs"]]}, open(ol_json, "w"))
    cmp_ = "r = op.compare(json.load(open(%r)), json.load(open(%r)), %r); print(r['cases'][0]['hf_tokens'])" % (hf_json, ol_json, tok)
    p = subprocess.run([sys.executable, "-c", code % (HERE, "jinja2", op.__name__, cmp_)], capture_output=True, text=True)
    check("split: compare runs with jinja2 blocked", p.returncode == 0 and p.stdout.strip() == "2", (p.stdout + p.stderr)[-300:])


def t_cli(d, hf_dir):
    out = os.path.join(d, "cli_hf.json")
    write(d, "cases.json", CASES)
    rc = op.main(["render-hf", "--hf", hf_dir, "--cases", os.path.join(d, "cases.json"), "--out", out])
    check("cli: render-hf writes a render file", rc == 0 and json.load(open(out)).get("schema") == op.SCHEMA_RENDER)


def t_entry_point():
    """The console script declared in pyproject.toml points at a callable whose --help exits 0."""
    with open(os.path.join(HERE, "pyproject.toml"), encoding="utf-8") as f:
        toml = f.read()  # ponytail: regex, not tomllib (3.11+); the floor is 3.9
    version = re.search(r'^version = "([^"]+)"', toml, re.M).group(1)
    check("entry: pyproject version = VERSION", version == op.VERSION, (version, op.VERSION))
    target = re.search(r'^\[project\.scripts\]\n[\w-]+ = "([\w.]+):(\w+)"', toml, re.M)
    check("entry: [project.scripts] declares module:function", target, toml)
    if not target:
        return
    code = "import sys; sys.path.insert(0, %r); from %s import %s as f; sys.argv = ['x', '--help']; sys.exit(f())" % (
        (HERE,) + target.groups())
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    check("entry: target imports, is callable, --help exits 0", p.returncode == 0 and "render-hf" in p.stdout,
          p.stderr[-300:])


# ------------------------------------------- one test per v0.1 spec point


def test_json_key_order():
    a = 'T:{"type": "object", "properties": {"c": 1}, "required": ["c"]}\nuser hi'
    b = 'T:{"type": "object", "required": ["c"], "properties": {"c": 1}}\nuser hi'
    got = op.classify(a, b, "hi", ("properties",))[0]
    assert got == ["json_key_order"], got
    assert "json_key_order" in op.STRICT and "json_key_order" not in op.SUBSTANTIVE
    got = op.classify(a, b.replace('{"c": 1}', '{"c": 2}'), "hi", ("properties",))[0]
    assert "tool_schema" in got and "json_key_order" not in got, got
    # an escape is not a reordering: the model sees different text
    got = op.classify('{"c": "\\u6771"} hi', '{"c": "東"} hi', "hi")[0]
    assert set(got) & op.SUBSTANTIVE, got


def test_special_token_outside_leading_bos_is_substantive():
    s = "<|end_of_text|>"  # granite3.1: bos == eos, and Ollama puts one inside the system turn
    got = op.classify("You are G. Help.%s\nuser hi" % s, "You are G.%s Help.%s\nuser hi" % (s, s), "hi", (), s, s)[0]
    assert got == ["system_wrapper"], got
    got = op.classify("user hi" + s, "user hi", "hi", (), s, s)[0]
    assert set(got) & op.SUBSTANTIVE and "bos_eos" not in got, got
    got = op.classify(s + "user hi", "user hi", "hi", (), s, s)[0]
    assert got == ["bos_eos"], got


def test_diff_spans_are_whole_tokens():
    spans = op.classify("Use the weather tool now\nuser hi", "Use the whether tool now\nuser hi", "hi")[1]
    assert [(x["hf"], x["ollama"]) for x in spans] == [("weather", "whether")], spans
    spans = op.classify("A big red box\nuser hi", "A small blue box\nuser hi", "hi")[1]
    assert [(x["hf"], x["ollama"]) for x in spans] == [("big red", "small blue")], spans


def test_no_cache():
    """v0.1 has no cache: the same request after the model changed renders the new text."""
    class Changing(FakeOllama):
        n = 0

        def call(self, path, body=None):
            if path == "/api/chat":
                self.n += 1
                return {"_debug_info": {"rendered_template": "render %d" % self.n}}
            return super().call(path, body)

    client, cases = Changing(), op.load_cases(CASES)[:1]
    first = op.render_ollama(cases, "m:1", client)["jobs"][0]["text"]
    second = op.render_ollama(cases, "m:1", client)["jobs"][0]["text"]
    assert (first, second) == ("render 1", "render 2")


def test_dump_and_check():
    """dump_helper reads what the trainer's own dataloader yields; `check` compares it with Ollama."""
    from chatparity import dump_helper

    class Tok:  # ids are the WordLevel ids of TOKENIZER
        bos_token, eos_token, name_or_path = "<s>", None, "local-tok"

        def decode(self, ids, skip_special_tokens=False):
            return " ".join({1: "<s>", 2: "hello", 3: "world"}[i] for i in ids)

    class Trainer:
        processing_class = Tok()

        def __init__(self, labels):
            self.labels = labels

        def get_train_dataloader(self):  # left padding is dropped by attention_mask
            return [{"input_ids": [[0, 1, 2, 3]], "attention_mask": [[0, 1, 1, 1]], "labels": [self.labels]}]

    class Same(FakeOllama):
        def call(self, path, body=None):
            if path == "/api/chat":
                return {"_debug_info": {"rendered_template": self.text}}
            return super().call(path, body)

    msgs = [{"role": "user", "content": "hello"}]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "parity_dump.json")
        dump_helper.dump(Trainer([-100, -100, -100, 3]), msgs, path)
        got = json.load(open(path))
        assert got["train_prefix_ids"] == [1, 2] and got["train_prefix_text"] == "<s> hello", got
        try:
            dump_helper.dump(Trainer([-100] * 4), msgs, path)
            raise AssertionError("a sample with no trained token must be refused")
        except ValueError:
            pass
        write(d, "tokenizer.json", TOKENIZER)
        fake = Same()
        for text, want in (("<s> hello", ["match"]), (" hello", ["bos_eos"]), ("<s> world", ["content_diff"])):
            fake.text = text
            res = op.check(got, "m:1", fake, os.path.join(d, "tokenizer.json"))
            cats = res["cases"][0]["categories"]
            assert (cats == want) if want != ["content_diff"] else set(cats) & op.SUBSTANTIVE, (text, cats)
        try:
            op.check(dict(got, train_prefix_ids=[2]), "m:1", fake, os.path.join(d, "tokenizer.json"))
            raise AssertionError("ids that this tokenizer does not produce from the text must be refused")
        except ValueError:
            pass


def test_check_exit_codes():
    """`check` exits 0 with no difference, 1 on a substantive one (or a --strict one), 2 when no case
    could be compared at all. A date line on one side only is a warning: 0, and 1 only with --strict."""
    import tokenizers
    with tempfile.TemporaryDirectory() as d:
        tok = os.path.join(d, "tokenizer.json")
        write(d, "tokenizer.json", TOKENIZER)
        enc = tokenizers.Tokenizer.from_file(tok)

        class Fake(FakeOllama):
            def call(self, path, body=None):
                if path == "/api/chat":
                    return {"error": "boom"} if self.text is None else {"_debug_info": {"rendered_template": self.text}}
                return super().call(path, body)

        fake, real = Fake(), op.Ollama
        op.Ollama = lambda *a, **kw: fake
        try:
            for name, hf, ol, want in [
                ("match", "hello world", "hello world", (0, 0)),
                ("content_diff", "<s> world", "<s> hello", (1, 1)),
                ("date on one side", "Today Date: 28 Nov 2026\nhello world", "hello world", (0, 1)),
                ("every case an error", "hello world", None, (2, 2)),
            ]:
                write(d, "dump.json", {"schema": "chatparity.dump/0.1", "model_id": "local-tok", "trainer": "T",
                                       "messages": [{"role": "user", "content": "hello"}], "tools": None, "think": None,
                                       "bos_token": "<s>", "eos_token": None, "train_prefix_text": hf,
                                       "train_prefix_ids": enc.encode(hf, add_special_tokens=False).ids})
                fake.text = ol
                args = ["check", os.path.join(d, "dump.json"), "--model", "m:1", "--tokenizer", tok,
                        "--out", os.path.join(d, "res.json")]
                got = (op.main(args), op.main(args + ["--strict"]))
                assert got == want, (name, got, want)
        finally:
            op.Ollama = real


def test_runtime_errors_exit_2():
    """A run that fails (no Ollama, timeout, broken JSON, missing file) must not look like a
    difference: exit 2 and one `error:` line, no traceback. Ctrl-C is not swallowed."""
    import socket
    import tokenizers
    code = "import sys; sys.path.insert(0, %r); import chatparity; sys.exit(chatparity.main(sys.argv[1:]))" % HERE
    with tempfile.TemporaryDirectory() as d:
        p = lambda name: os.path.join(d, name)
        write(d, "tokenizer.json", TOKENIZER)
        ids = tokenizers.Tokenizer.from_file(p("tokenizer.json")).encode("hello world", add_special_tokens=False).ids
        write(d, "dump.json", {"schema": "chatparity.dump/0.1", "model_id": "local-tok", "trainer": "T",
                               "messages": [{"role": "user", "content": "hello"}], "tools": None, "think": None,
                               "bos_token": "<s>", "eos_token": None, "train_prefix_text": "hello world",
                               "train_prefix_ids": ids})
        write(d, "broken.json", "{not json")
        write(d, "bad_tok.json", "{}")
        render = {"schema": op.SCHEMA_RENDER, "cases_sha256": "a", "hf": {}, "jobs": []}
        write(d, "a.json", render)
        write(d, "b.json", dict(render, cases_sha256="b"))
        closed = socket.socket()
        closed.bind(("127.0.0.1", 0))
        refused = "http://127.0.0.1:%d" % closed.getsockname()[1]
        closed.close()
        silent = socket.socket()  # accepts the connection, never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        slow = "http://127.0.0.1:%d" % silent.getsockname()[1]
        chk = ["check", p("dump.json"), "--model", "m:1", "--tokenizer", p("tokenizer.json"), "--out", p("res.json")]
        cmp_ = ["--tokenizer", p("tokenizer.json"), "--out", p("res.json")]
        try:
            for name, args in [
                ("check: connection refused", chk + ["--ollama-url", refused]),
                ("check: timeout", chk + ["--ollama-url", slow, "--timeout", "1"]),
                ("check: broken dump", ["check", p("broken.json")] + chk[2:]),
                ("compare: broken tokenizer", ["compare", p("a.json"), p("a.json"), "--tokenizer", p("bad_tok.json"),
                                               "--out", p("res.json")]),
                ("compare: broken render", ["compare", p("broken.json"), p("a.json")] + cmp_),
                ("compare: missing file", ["compare", p("none.json"), p("a.json")] + cmp_),
                ("compare: different cases", ["compare", p("a.json"), p("b.json")] + cmp_),
                ("render-ollama: connection refused", ["render-ollama", "--model", "m:1", "--out", p("res.json"),
                                                       "--ollama-url", refused]),
            ]:
                r = subprocess.run([sys.executable, "-c", code] + args, capture_output=True, text=True, timeout=60,
                                   env=dict(os.environ, no_proxy="127.0.0.1"))
                lines = r.stderr.strip().splitlines()
                assert r.returncode == 2 and len(lines) == 1 and lines[0].startswith("error: "), (
                    name, r.returncode, r.stderr[-300:])
        finally:
            silent.close()

    def interrupt(*a, **kw):
        raise KeyboardInterrupt

    real, op.render_ollama = op.render_ollama, interrupt
    try:
        op.main(["render-ollama", "--model", "m:1", "--out", os.devnull])
        raise AssertionError("KeyboardInterrupt was swallowed")
    except KeyboardInterrupt:
        pass
    finally:
        op.render_ollama = real


def test_unit():
    """The older checks, which print one line each."""
    del fails[:]
    assert unit() == 0, fails


def unit():
    with tempfile.TemporaryDirectory() as d:
        t_cases()
        t_dialect()
        t_classify()
        hf_dir = os.path.join(d, "hf")
        os.mkdir(hf_dir)
        hf = t_render_hf(hf_dir)
        t_render_ollama()
        t_redirect_drops_token()
        tok = t_compare(d, hf)
        t_exit_codes(d, hf, tok)
        t_warning(d, tok, hf)
        t_dependency_split(d, hf_dir, tok)
        t_cli(d, hf_dir)
        t_entry_point()
    for f in (test_json_key_order, test_special_token_outside_leading_bos_is_substantive,
              test_diff_spans_are_whole_tokens, test_no_cache, test_dump_and_check, test_check_exit_codes,
              test_runtime_errors_exit_2):
        try:
            f()
            check(f.__name__, True)
        except AssertionError as e:
            check(f.__name__, False, e)
    print("FAILED %d" % len(fails) if fails else "ALL OK")
    return 1 if fails else 0


# ----------------------------------------------------------- golden (opt-in)

DATE = re.compile(r"\d{1,2} [A-Z][a-z]{2} \d{4}")


def _golden_models(results, cache):
    for m in json.load(open(results))["models"]:
        rev = (m.get("hf_meta") or {}).get("revision")
        snap = os.path.join(cache, "models--" + m["hf"].replace("/", "--"), "snapshots", rev or "")
        yield m, snap


def golden_render(results, cache):
    with open(os.path.join(op.HERE, "cases.json"), encoding="utf-8") as f:
        cases = op.load_cases(json.load(f))
    bad = 0
    for m, snap in _golden_models(results, cache):
        stored = [c for c in m["cases"] if "hf_text" in c]
        thinks = sorted({c["think"] for c in stored}, key=str)
        r = op.render_hf(cases, snap, thinks=thinks)
        jobs = {(j["case"], j["flags"]["think"]): j for j in r["jobs"]}
        n = 0
        for c in stored:
            got = jobs[(c["case"], c["think"])].get("text") or ""
            if DATE.sub("<D>", got) != DATE.sub("<D>", c["hf_text"]):
                n += 1
        bad += n
        print("%-4s %-40s %d/%d renders byte-equal (dates masked)" % ("ok" if not n else "FAIL", m["hf"], len(stored) - n, len(stored)))
    return 1 if bad else 0


def golden_compare(results, cache):
    with open(os.path.join(op.HERE, "cases.json"), encoding="utf-8") as f:
        cases = {c["id"]: c for c in op.load_cases(json.load(f))}
    bad = 0
    for m, snap in _golden_models(results, cache):
        tok = op.load_tokenizer(os.path.join(snap, "tokenizer.json"))[0]
        meta = m.get("hf_meta") or {}
        n = total = 0
        for c in m["cases"]:
            if "hf_text" not in c:
                continue
            total += 1
            got = op.token_diff(tok, c["hf_text"], c["ollama_text"])
            case = cases[c["case"]]
            cats, _ = op.classify(c["hf_text"], c["ollama_text"], case["messages"][0]["content"],
                                  op.tool_markers(case["tools"]), meta.get("bos"), meta.get("eos"))
            # the survey's category names predate SPEC.md, so only "is there any difference" is comparable
            g = (got["hf_tokens"], got["ollama_tokens"], got["first_diff_index"], cats == ["match"])
            w = (c["hf_tokens"], c["ollama_tokens"], c["first_diff_index"], c["categories"] == ["match"])
            if g != w:
                n += 1
                print("     %s think=%s got %s want %s" % (c["case"], c["think"], g, w))
        bad += n
        print("%-4s %-40s %d/%d token counts + first diff + match/differ equal" % ("ok" if not n else "FAIL", m["hf"], total - n, total))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] in ("golden-render", "golden-compare"):
        sys.exit((golden_render if sys.argv[1] == "golden-render" else golden_compare)(sys.argv[2], sys.argv[3]))
    sys.exit(unit())
