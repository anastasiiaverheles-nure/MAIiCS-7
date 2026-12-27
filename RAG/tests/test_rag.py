"""Модульні тести. Ollama для них не потрібна. Запуск: python -m pytest -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import step5_generate
from step2_chunk import chunk_document, load_documents, parse_document, slugify
from step4_retrieve import is_relevant, parse_query
from step5_generate import NO_ANSWER, answer, cited_numbers

META = "---\ntitle: Test\nslug: test\nurl: https://example.com/t.html\n---\n"
HIT = {"id": "test:a:0", "text": "text", "similarity": 0.9,
       "metadata": {"doc": "test", "title": "Test", "section": "A", "url": "https://example.com/t.html#a"}}


def test_metadata_is_required():
    with pytest.raises(ValueError):
        parse_document("# Документ без метаданих")


def test_slugify():
    assert slugify("SQL Injection: Basics") == "sql-injection-basics"


def test_chunks_have_anchor_and_skip_references():
    chunks = chunk_document(META + "# Test\n## Use Case\ntext\n## References\nlinks\n")
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["url"].endswith("#use-case")


def test_hash_inside_code_is_not_heading():
    chunks = chunk_document(META + "## Code\n```python\n# comment\nx = 1\n```\n")
    assert len(chunks) == 1 and chunks[0]["metadata"]["has_code"]


def test_documents_and_chunk_size():
    chunks = load_documents()
    assert len({c["metadata"]["doc"] for c in chunks}) >= 8
    assert max(len(c["text"]) for c in chunks) <= config.CHUNK_SIZE
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_mention_limits_search():
    docs = {"password-storage": "Password Storage Cheat Sheet"}
    assert parse_query("@password-storage What is pepper?", docs) == ("What is pepper?", ["password-storage"])


def test_threshold():
    assert not is_relevant([])
    assert not is_relevant([{"similarity": config.MIN_SIMILARITY - 0.01}])


def test_citations_ignore_code():
    assert cited_numbers("Так [1], [2, 3]. Код: `a[7]`") == [1, 2, 3]


def test_answer_sources_and_unknown_citation(monkeypatch):
    monkeypatch.setattr(step5_generate, "llm", lambda messages: "Відповідь [1] [5]")
    result = answer("?", None, [HIT])
    assert [s["n"] for s in result["sources"]] == [1]
    assert result["warnings"]


def test_no_answer_when_nothing_relevant():
    assert answer("?", None, [{**HIT, "similarity": 0.0}])["answer"] == NO_ANSWER
