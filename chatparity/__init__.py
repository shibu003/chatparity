"""chatparity: diff the prompt Ollama renders against the Hugging Face chat template.

Three stages, each with its own dependency:

  render-hf      cases + HF tokenizer_config / chat_template.jinja -> HF renders   (needs jinja2)
  render-ollama  cases + an Ollama model tag -> Ollama renders                      (stdlib only)
  compare        both renders + tokenizer.json -> categories and token diff         (needs tokenizers)

This measures TEMPLATE RENDERING only. Tokenization done inside the Ollama runtime
(for example a BOS token added outside the template) is a separate layer and is not
visible here. Categories are heuristics; no cause is asserted and no fix is proposed.

  chatparity render-hf --hf Qwen/Qwen3-0.6B --think false --think true --out hf.json
  chatparity render-ollama --model qwen3:0.6b --think false --think true --out ol.json
  chatparity compare hf.json ol.json --out result.json
"""
import argparse, difflib, hashlib, json, os, re, sys, urllib.error, urllib.parse, urllib.request

VERSION = "0.1.0"
SCHEMA_CASES = "ollama-parity.cases/0.1"
SCHEMA_RENDER = "ollama-parity.render/0.1"
SCHEMA_RESULT = "ollama-parity.result/0.1"
HERE = os.path.dirname(os.path.abspath(__file__))
SPECIAL_TOKENS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
GENERIC_TOOL_MARKERS = ("parameters", "properties", "required")
SUBSTANTIVE = {"tool_schema", "system_wrapper", "suffix_diff", "content_diff"}  # exit 1 (see SPEC.md)
STRICT = SUBSTANTIVE | {"whitespace", "bos_eos", "dynamic_content"}  # exit 1 with --strict


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()

# ------------------------------------------------------------------- cases


def load_cases(obj):
    """Validate a cases document; return its cases with `tools` resolved to a list or None."""
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA_CASES:
        raise ValueError("cases: expected schema %r" % SCHEMA_CASES)
    named = obj.get("tools") or {}
    out = []
    for i, c in enumerate(obj.get("cases") or []):
        if not isinstance(c.get("id"), str) or not isinstance(c.get("messages"), list) or not c["messages"]:
            raise ValueError("cases[%d]: needs a string `id` and a non-empty `messages` list" % i)
        tools = c.get("tools")
        if isinstance(tools, str):
            if tools not in named:
                raise ValueError("cases[%d]: unknown tools name %r" % (i, tools))
            tools = named[tools]
        for m in c["messages"]:
            if not isinstance(m, dict) or "role" not in m:
                raise ValueError("cases[%d]: every message needs a `role`" % i)
            for tc in m.get("tool_calls") or []:
                if not isinstance((tc.get("function") or {}).get("arguments"), dict):
                    # a JSON string here is encoded once more by some templates and not by others
                    raise ValueError("cases[%d]: tool_calls[].function.arguments must be an object" % i)
        out.append({"id": c["id"], "messages": c["messages"], "tools": tools or None})
    if not out:
        raise ValueError("cases: no cases")
    return out


def cases_digest(cases):
    return sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False))


def to_ollama_messages(messages):
    """Canonical (HF-style) messages -> Ollama /api/chat dialect. Does not mutate the input."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "tool" and "name" in m:
            m["tool_name"] = m.pop("name")
        if m.get("tool_calls"):
            m["tool_calls"] = [{"function": tc["function"]} for tc in m["tool_calls"]]
        out.append(m)
    return out


def _jobs(cases, thinks):
    for case in cases:
        for think in thinks:
            yield case, {"add_generation_prompt": True, "think": think}

# --------------------------------------------------------- file fetch (stdlib)


def fetch(source, filename, revision=None, token=None):
    """Bytes of `filename` from a local dir or a Hub repo; None when it does not exist."""
    if os.path.isdir(source):
        p = os.path.join(source, filename)
        return open(p, "rb").read() if os.path.exists(p) else None
    url = "https://huggingface.co/%s/resolve/%s/%s" % (source, revision or "main", filename)
    try:
        return _get(url, token)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


class NoAuthAcrossHosts(urllib.request.HTTPRedirectHandler):
    """urllib copies every header (Authorization too) onto a redirect to another host;
    the Hub redirects file downloads to a CDN. Drop the token when the host changes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def _get(url, token=None):
    token = token or os.environ.get("HF_TOKEN")
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token} if token else {})
    with urllib.request.build_opener(NoAuthAcrossHosts).open(req, timeout=60) as r:
        return r.read()


def resolve_revision(source, revision=None, token=None):
    """Commit sha for a Hub repo; for a local dir, None (the caller knows what it pointed at)."""
    if os.path.isdir(source):
        return None
    return json.loads(_get("https://huggingface.co/api/models/%s/revision/%s" % (source, revision or "main"), token))["sha"]


def source_label(source):
    # never write a local path into a result file
    return "local:" + os.path.basename(os.path.normpath(source)) if os.path.exists(source) else source

# --------------------------------------------------------- HF side (jinja2)


def _jinja_env():
    """The environment transformers.utils.chat_template_utils builds (checked against 5.24.1)."""
    from datetime import datetime
    import jinja2, jinja2.ext, jinja2.nodes
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(jinja2.ext.Extension):  # {% generation %} only marks spans; it renders its body as-is
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    class TemplateDict:  # `dict()` without attribute access to the real type
        def __call__(self, *a, **kw):
            return dict(*a, **kw)

        def fromkeys(self, *a, **kw):
            return dict.fromkeys(*a, **kw)

    class TemplateNamespace(jinja2.utils.Namespace):  # no underscore attributes on namespaces
        def __init__(*args, **kwargs):
            self, args = args[0], args[1:]
            attrs = dict(*args, **kwargs)
            for name in attrs:
                TemplateNamespace._check(name)
            jinja2.utils.Namespace.__init__(self, attrs)

        def __setitem__(self, name, value):
            TemplateNamespace._check(name)
            jinja2.utils.Namespace.__setitem__(self, name, value)

        @staticmethod
        def _check(name):
            if isinstance(name, str) and name.startswith("_"):
                raise jinja2.exceptions.SecurityError("underscore attribute on namespace: %r" % name)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals.update(raise_exception=raise_exception, strftime_now=lambda f: datetime.now().strftime(f),
                       dict=TemplateDict(), namespace=TemplateNamespace)
    return env


def _hf_template(source, revision, token):
    cfg = json.loads(fetch(source, "tokenizer_config.json", revision, token) or b"{}")
    jinja_file = fetch(source, "chat_template.jinja", revision, token)
    template = jinja_file.decode() if jinja_file is not None else cfg.get("chat_template")
    if isinstance(template, list):  # ponytail: named templates -> "default" only; add tool_use selection when a case needs it
        template = {t["name"]: t["template"] for t in template}.get("default")
    if not isinstance(template, str):
        raise ValueError("no chat template in %s" % source_label(source))
    smap = json.loads(fetch(source, "special_tokens_map.json", revision, token) or b"{}")
    specials = {}
    for k in SPECIAL_TOKENS:
        v = cfg.get(k) if cfg.get(k) is not None else smap.get(k)
        v = v.get("content") if isinstance(v, dict) else v
        if v is not None:
            specials[k] = v
    return template, specials


def _normalize(messages):
    """What transformers does before rendering: drop None-valued keys, alias reasoning fields."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None}
        reasoning = next((m[k] for k in ("reasoning_content", "thinking", "reasoning") if m.get(k) is not None), None)
        if reasoning is not None:
            m = {"thinking": reasoning, **m, "reasoning_content": reasoning}
        out.append(m)
    return out


def tool_markers(tools):
    if not tools:
        return []
    fns = [t.get("function", t) for t in tools]
    return list(GENERIC_TOOL_MARKERS) + [f[k] for f in fns for k in ("name", "description") if f.get(k)]


def render_hf(cases, source, revision=None, thinks=(None,), token=None):
    """Render every case with the HF chat template using jinja2 only. `source` = repo id or local dir."""
    import jinja2.meta
    rev = resolve_revision(source, revision, token)
    template, specials = _hf_template(source, rev or revision, token)
    env = _jinja_env()
    compiled = env.from_string(template)
    jobs = []
    for case, flags in _jobs(cases, thinks):
        kw = dict(specials, messages=_normalize(case["messages"]), tools=case["tools"], documents=None,
                  add_generation_prompt=flags["add_generation_prompt"])
        if flags["think"] is not None:
            kw["enable_thinking"] = flags["think"]
        user = [m.get("content") for m in case["messages"] if m.get("role") == "user"]
        job = {"case": case["id"], "flags": flags, "user_text": user[-1] if user else "",
               "tool_markers": tool_markers(case["tools"])}
        try:
            job["text"] = compiled.render(**kw)
        except Exception as e:
            job["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        jobs.append(job)
    return {"schema": SCHEMA_RENDER, "tool_version": VERSION, "cases_sha256": cases_digest(cases),
            "hf": {"source": source_label(source), "revision": rev, "template_sha256": sha256(template),
                   "template_variables": sorted(jinja2.meta.find_undeclared_variables(env.parse(template))),
                   "renderer": "jinja2 " + __import__("jinja2").__version__, **specials},
            "jobs": jobs}

# ------------------------------------------------------- Ollama side (stdlib)


class Ollama:
    def __init__(self, url="http://localhost:11434", timeout=600):
        self.url, self.timeout = url.rstrip("/"), timeout

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                return {"error": json.loads(raw).get("error", raw)}
            except ValueError:
                return {"error": "HTTP %s: %s" % (e.code, raw[:300])}


def render_ollama(cases, tag, client, thinks=(None,)):
    """Render every case through Ollama's /api/chat `_debug_render_only`. Never pulls or deletes."""
    version = client.call("/api/version").get("version")
    # a runner left loaded for another tag with the same weights can be reused with its flags; unload first
    for m in client.call("/api/ps").get("models") or []:
        client.call("/api/generate", {"model": m.get("name"), "keep_alive": 0})
    show = client.call("/api/show", {"model": tag})
    if show.get("error"):
        raise RuntimeError("ollama show %s: %s (this tool does not pull models)" % (tag, show["error"]))
    digest = next((m.get("digest") for m in client.call("/api/tags").get("models") or []
                   if tag in (m.get("name"), m.get("model")) or m.get("name") == tag + ":latest"), None)
    tmpl = show.get("template") or ""
    jobs = []
    for case, flags in _jobs(cases, thinks):
        body = {"model": tag, "messages": to_ollama_messages(case["messages"]), "stream": False, "_debug_render_only": True}
        if case["tools"]:
            body["tools"] = case["tools"]
        if flags["think"] is not None:
            body["think"] = flags["think"]
        r = client.call("/api/chat", body)
        job = {"case": case["id"], "flags": flags}
        text = (r.get("_debug_info") or {}).get("rendered_template")
        if r.get("error"):
            job["error"] = str(r["error"])[:300]
        elif text is None:
            job["error"] = "no _debug_info.rendered_template (Ollama too old for _debug_render_only?)"
        else:
            job["text"] = text
        jobs.append(job)
    return {"schema": SCHEMA_RENDER, "tool_version": VERSION, "cases_sha256": cases_digest(cases),
            "ollama": {"tag": tag, "version": version, "digest": digest, "template_sha256": sha256(tmpl) if tmpl else None,
                       "capabilities": show.get("capabilities") or [], "renderer": show.get("renderer") or None,
                       "parser": show.get("parser") or None},
            "jobs": jobs}

# ----------------------------------------------------------- compare (tokenizers)

DATE = re.compile(r"\b\d{1,2} [A-Z][a-z]{2,8},? \d{4}\b|\b\d{4}-\d{2}-\d{2}\b|\b[A-Z][a-z]{2,8} \d{1,2}, \d{4}\b")


def _ws(s):
    return re.sub(r"\s+", " ", s).strip()


DATE_LINE = re.compile(r"Today(?:'s)? Date: <DATE>\.?\n?")


def _strip_edges(s, bos, eos):
    """Drop BOS at the start and EOS at the end -> (rest, how many of each)."""
    n_bos = n_eos = 0
    while bos and s.startswith(bos):
        s, n_bos = s[len(bos):], n_bos + 1
    while eos and s.endswith(eos):
        s, n_eos = s[:-len(eos)], n_eos + 1
    return s, (n_bos, n_eos)


def classify(hf, ol, user_text, tool_markers=(), bos=None, eos=None):
    """Coarse categories for how two rendered prompts differ. Heuristic by design:
    the raw spans are returned too, so a human makes the final call.

    Leading BOS / trailing EOS and dates are taken off first, so what is left is
    judged on its own. A special token that differs anywhere else is not `bos_eos`."""
    if hf == ol:
        return ["match"], []
    labels, spans = [], []

    def add(label, a, b):
        if label not in labels:
            labels.append(label)
        if len(spans) < 12:
            spans.append({"category": label, "hf": a[:200], "ollama": b[:200]})

    (hf, hf_edges), (ol, ol_edges) = _strip_edges(hf, bos, eos), _strip_edges(ol, bos, eos)
    if hf_edges != ol_edges:
        add("bos_eos", "%d BOS, %d EOS" % hf_edges, "%d BOS, %d EOS" % ol_edges)
    hf_dates, ol_dates = DATE.findall(hf), DATE.findall(ol)
    hf, ol = (DATE_LINE.sub("", DATE.sub("<DATE>", t)) for t in (hf, ol))
    if hf_dates != ol_dates:
        add("dynamic_content", ", ".join(hf_dates), ", ".join(ol_dates))
    if hf == ol:
        return labels, spans
    if _ws(hf) == _ws(ol):
        add("whitespace", "", "")
        return labels, spans
    hf_user, ol_user = hf.find(user_text), ol.find(user_text)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, hf, ol, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        a, b = hf[i1:i2], ol[j1:j2]
        if not a.strip() and not b.strip():
            label = "whitespace"
        else:
            ctx = hf[max(0, i1 - 60):i2 + 60] + ol[max(0, j1 - 60):j2 + 60]
            before_user = (hf_user < 0 or i1 < hf_user) and (ol_user < 0 or j1 < ol_user)
            if tool_markers and any(m in ctx for m in tool_markers):
                label = "tool_schema"
            elif before_user:
                label = "system_wrapper"
            elif len(hf) - i2 < 16 and len(ol) - j2 < 16:  # ponytail: "at the end" = under 16 shared chars follow
                label = "suffix_diff"
            else:
                label = "content_diff"
        add(label, a, b)
    return labels, spans


def load_tokenizer(source, revision=None, token=None):
    """-> (tokenizers.Tokenizer, sha256 of tokenizer.json bytes)."""
    from tokenizers import Tokenizer
    data = open(source, "rb").read() if os.path.isfile(source) else fetch(source, "tokenizer.json", revision, token)
    if data is None:
        raise ValueError("no tokenizer.json in %s" % source_label(source))
    return Tokenizer.from_str(data.decode()), sha256(data)


def token_diff(tokenizer, hf_text, ollama_text):
    """Token counts and first differing index, special tokens not added."""
    a = tokenizer.encode(hf_text, add_special_tokens=False).ids
    b = tokenizer.encode(ollama_text, add_special_tokens=False).ids
    idx = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if idx is None and len(a) != len(b):
        idx = min(len(a), len(b))
    out = {"hf_tokens": len(a), "ollama_tokens": len(b), "first_diff_index": idx}
    if idx is not None:
        lo = max(0, idx - 3)
        out["hf_around"] = tokenizer.decode(a[lo:idx + 4], skip_special_tokens=False)
        out["ollama_around"] = tokenizer.decode(b[lo:idx + 4], skip_special_tokens=False)
    return out


def compare(hf_render, ollama_render, tokenizer_source, revision=None, token=None):
    """Join the two renders job by job, tokenize with `tokenizers`, classify. Needs no jinja2."""
    for r in (hf_render, ollama_render):
        if r.get("schema") != SCHEMA_RENDER:
            raise ValueError("expected render files with schema %r" % SCHEMA_RENDER)
    if hf_render["cases_sha256"] != ollama_render["cases_sha256"]:
        raise ValueError("the two renders were made from different cases")
    tok, tok_sha = load_tokenizer(tokenizer_source, revision, token)
    hf = hf_render["hf"]
    ol_jobs = {(j["case"], json.dumps(j["flags"], sort_keys=True)): j for j in ollama_render["jobs"]}
    out = []
    for h in hf_render["jobs"]:
        o = ol_jobs.get((h["case"], json.dumps(h["flags"], sort_keys=True))) or {"error": "no matching Ollama job"}
        rec = {"case": h["case"], "flags": h["flags"]}
        errors = {side: j["error"] for side, j in (("hf", h), ("ollama", o)) if j.get("error")}
        if errors:
            rec["categories"] = ["error_hf_render"] if "hf" in errors else []
            if "ollama" in errors:
                rec["categories"].append("error_unsupported" if "does not support" in errors["ollama"] else "error_ollama_render")
            rec["errors"] = errors
        else:
            rec["categories"], rec["spans"] = classify(h["text"], o["text"], h["user_text"], h["tool_markers"],
                                                       hf.get("bos_token"), hf.get("eos_token"))
            rec.update(token_diff(tok, h["text"], o["text"]))
        out.append(rec)
    return {"schema": SCHEMA_RESULT, "tool_version": VERSION, "cases_sha256": hf_render["cases_sha256"],
            "hf": hf, "ollama": ollama_render["ollama"],
            "tokenizer_source": source_label(tokenizer_source), "tokenizer_sha256": tok_sha, "cases": out}


def substantive(result, strict=False):
    return sorted({c for r in result["cases"] for c in r["categories"] if c in (STRICT if strict else SUBSTANTIVE)})

# ----------------------------------------------------------------------- CLI


def _think(v):
    return {"none": None, "false": False, "true": True}[v.lower()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("render-hf", "render-ollama"):
        p = sub.add_parser(name)
        p.add_argument("--cases", default=os.path.join(HERE, "cases.json"))
        p.add_argument("--think", action="append", type=_think, help="none | false | true (repeatable; default none)")
        p.add_argument("--out", required=True)
    sub.choices["render-hf"].add_argument("--hf", required=True, help="Hub repo id or local tokenizer dir")
    sub.choices["render-hf"].add_argument("--revision")
    p = sub.choices["render-ollama"]
    p.add_argument("--model", required=True, help="Ollama tag already present locally")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--timeout", type=int, default=600)
    p = sub.add_parser("compare")
    p.add_argument("hf_render")
    p.add_argument("ollama_render")
    p.add_argument("--tokenizer", help="tokenizer.json, a dir holding it, or a Hub repo id (default: the HF render's repo)")
    p.add_argument("--revision")
    p.add_argument("--out", required=True)
    p.add_argument("--strict", action="store_true", help="also exit 1 on whitespace, bos_eos, dynamic_content")
    a = ap.parse_args(argv)

    if a.cmd == "compare":
        hf, ol = json.load(open(a.hf_render, encoding="utf-8")), json.load(open(a.ollama_render, encoding="utf-8"))
        src = a.tokenizer or hf["hf"]["source"]
        if src.startswith("local:"):
            ap.error("the HF render came from a local dir; pass --tokenizer")
        res = compare(hf, ol, src, a.revision or (None if a.tokenizer else hf["hf"].get("revision")))
        _dump(res, a.out)
        for r in res["cases"]:
            n = " (%s vs %s tokens)" % (r["hf_tokens"], r["ollama_tokens"]) if "hf_tokens" in r and r["categories"] != ["match"] else ""
            print("%s think=%s: %s%s" % (r["case"], json.dumps(r["flags"]["think"]), "+".join(r["categories"]), n))
        return 1 if substantive(res, a.strict) else 0
    cases = load_cases(json.load(open(a.cases, encoding="utf-8")))
    thinks = a.think or [None]
    if a.cmd == "render-hf":
        res = render_hf(cases, a.hf, a.revision, thinks)
    else:
        res = render_ollama(cases, a.model, Ollama(a.ollama_url, a.timeout), thinks)
    _dump(res, a.out)
    return 0


def _dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
