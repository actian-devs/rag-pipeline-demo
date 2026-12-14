"""Tests for the multimodal chunking router (build_multimodal_chunker)."""

from langchain_core.documents import Document
import pytest

from src.rag.chunking import router as R


def _doc(text, modality="text"):
    return Document(page_content=text, metadata={"modality": modality})


def test_unknown_strategy_raises_at_build():
    with pytest.raises(ValueError, match="unknown strategy"):
        R.build_multimodal_chunker(methods={}, strategy="unknown")


def test_routes_text_doc_and_tags_strategy():
    chunk = R.build_multimodal_chunker(
        methods={"text.fast": {"chunk_size": 1000, "chunk_overlap": 0}})
    out = chunk([_doc("hello world")])
    assert out, "expected at least one chunk"
    assert all(c.metadata["chunk_strategy"] == "text.fast" for c in out)
    assert all(c.metadata["modality"] == "text" for c in out)


def test_modality_without_a_chunker_passes_through_as_one_unit():
    chunk = R.build_multimodal_chunker(methods={})
    doc = Document(page_content="", metadata={"modality": "image", "ref": "/x.png"})
    (unit,) = chunk([doc])
    assert unit.metadata["ref"] == "/x.png"
    assert "bbox" not in unit.metadata  # nothing was chunked
    assert unit.metadata["chunk_strategy"] == "image.fast"


def test_missing_modality_defaults_to_text():
    chunk = R.build_multimodal_chunker(
        methods={"text.fast": {"chunk_size": 1000, "chunk_overlap": 0}})
    (piece,) = chunk([Document(page_content="no modality key", metadata={})])
    assert piece.metadata["chunk_strategy"] == "text.fast"


def test_per_modality_strategy_map():
    chunk = R.build_multimodal_chunker(
        methods={"code.fast": {"max_chars": 500}},
        strategy={"default": "semantic", "code": "fast"})
    code = Document(page_content="def a():\n    return 1\n",
                    metadata={"modality": "code", "language": "python"})
    (piece,) = chunk([code])
    assert piece.metadata["chunk_strategy"] == "code.fast"
