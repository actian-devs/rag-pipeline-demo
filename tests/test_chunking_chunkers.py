"""Tests for the chunkers."""

from types import SimpleNamespace
from langchain_core.documents import Document

from src.rag.chunking import build_chunker, chunker_catalog, chunker_name


def _spec(name, **params):
    return SimpleNamespace(name=name, params=params)


EXPECTED_PAIRS = {
    ("text", "fast"): "text_recursive",
    ("text", "semantic"): "text_semantic",
    ("code", "fast"): "code_ast",
    ("audio", "fast"): "audio_fixed",
    ("audio", "semantic"): "audio_semantic",
    ("video", "fast"): "video_fixed",
    ("video", "semantic"): "video_semantic",
}


def test_expected_pairs_registered():
    catalog = {(m, s): n for (n, m, s) in chunker_catalog()}
    for pair, name in EXPECTED_PAIRS.items():
        assert catalog.get(pair) == name
        assert chunker_name(*pair) == name


def test_text_recursive_splits_and_carries_metadata():
    chunk = build_chunker(_spec("text_recursive", chunk_size=20, chunk_overlap=0),
                          embedder=object())
    doc = Document(page_content="word " * 40, metadata={"modality": "text", "source": "s"})
    chunks = chunk([doc])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 20 for c in chunks)
    assert all(c.metadata["source"] == "s" for c in chunks)
    assert all("start_index" in c.metadata for c in chunks)


CODE = """class Beta:
    def gamma(self):
        return 1

    def delta(self):
        return 2
"""


def test_code_ast_keeps_methods_whole_with_scope_metadata():
    chunk = build_chunker(_spec("code_ast", max_chars=30), embedder=object())
    doc = Document(page_content=CODE, metadata={"modality": "code", "language": "python",
                                                "context_id": "m.py"})
    chunks = chunk([doc])
    gamma = next(c for c in chunks if "def gamma" in c.page_content)
    assert "def gamma(self):\n        return 1" in gamma.page_content
    assert gamma.metadata["scope"] == "Beta > gamma"
    assert (gamma.metadata["start_line"], gamma.metadata["end_line"]) == (2, 5)  # runs up to where the next chunk starts
    assert gamma.page_content.startswith("# m.py\n# Scope: Beta > gamma\n")


def test_code_ast_falls_back_to_line_splitting_without_a_grammar():
    chunk = build_chunker(_spec("code_ast", max_chars=30), embedder=object())
    doc = Document(page_content="line\n" * 40, metadata={"modality": "code",
                                                         "language": "nosuchlang"})
    chunks = chunk([doc])
    assert len(chunks) > 1
    assert all("scope" not in c.metadata for c in chunks)


def test_text_semantic_caps_chunks_without_sentence_breaks():
    # No punctuation, so the semantic splitter finds a single "sentence".
    text = " ".join(f"row{i} value" for i in range(200))
    chunk = build_chunker(_spec("text_semantic", max_chars=300),
                          embedder=lambda texts, query=False: [[1.0, 0.0] for _ in texts])
    chunks = chunk([Document(page_content=text, metadata={"source": "s"})])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)
    # Offsets point into the original document, not into the chunk that was re-split.
    assert all(text[c.metadata["start_index"]:].startswith(c.page_content) for c in chunks)
