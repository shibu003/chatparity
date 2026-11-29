#!/usr/bin/env python3
"""ollama-parity: diff the prompt Ollama renders against the Hugging Face chat template.

Interface only (v0.1 skeleton). See README.md.
"""
import sys

SCHEMA_CASES = "ollama-parity.cases/0.1"
SCHEMA_RENDER = "ollama-parity.render/0.1"
SCHEMA_RESULT = "ollama-parity.result/0.1"


def load_cases(obj):
    """Validate a cases document; return its cases with `tools` resolved to a list or None."""
    raise NotImplementedError


def to_ollama_messages(messages):
    """Canonical (HF-style) messages -> Ollama /api/chat dialect. Does not mutate the input."""
    raise NotImplementedError


def render_hf(cases, source, revision=None, thinks=(None,), token=None):
    """Render every case with the HF chat template using jinja2 only. `source` = repo id or local dir."""
    raise NotImplementedError


def render_ollama(cases, tag, client, thinks=(None,)):
    """Render every case through Ollama's /api/chat `_debug_render_only`. Never pulls or deletes."""
    raise NotImplementedError


def load_tokenizer(source, revision=None, token=None):
    """-> (tokenizers.Tokenizer, sha256 of tokenizer.json bytes)."""
    raise NotImplementedError


def token_diff(tokenizer, hf_text, ollama_text):
    """Token counts and first differing index, special tokens not added."""
    raise NotImplementedError


def compare(hf_render, ollama_render, tokenizer_source, revision=None, token=None):
    """Join the two renders job by job, tokenize with `tokenizers`, classify. Needs no jinja2."""
    raise NotImplementedError


def classify(hf, ol, user_text, has_tools, bos=None, eos=None):
    raise NotImplementedError


def main(argv=None):
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
