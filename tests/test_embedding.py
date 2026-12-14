"""Tests for the embedding stage."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.rag import embedding as emb
from src.rag.embedding import embed_documents, embed_query


def _text_only(items, query=False):
    if any(not isinstance(i, str) for i in items):
        raise ValueError("text only")
    return [[float(len(i)), 0.0] for i in items]


def _multimodal(items, query=False):
    return [[float(len(i)), 0.0] if isinstance(i, str) else [0.0, float(i.width)]
            for i in items]


def _chunk(modality, text="", **metadata):
    return Document(page_content=text, metadata={"modality": modality, **metadata})


def _png(tmp_path, size):
    from PIL import Image

    ref = tmp_path / f"{size[0]}x{size[1]}.png"
    Image.new("RGB", size).save(ref)
    return str(ref)


def test_mixed_modalities_keep_input_order(tmp_path):
    chunks = [_chunk("text", "abc"), _chunk("image", ref=_png(tmp_path, (7, 3))),
              _chunk("text", "de")]
    assert embed_documents(_multimodal, chunks) == [[3.0, 0.0], [0.0, 7.0], [2.0, 0.0]]


def test_query_takes_the_query_side(tmp_path):
    seen = {}

    def encode(items, query=False):
        seen["query"] = query
        return [[1.0]]

    assert embed_query(encode, "where?") == [1.0]
    assert seen["query"] is True


_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_CLIP = "sentence-transformers/clip-ViT-B-32"


def _cached(model):
    return (Path.home() / ".cache/huggingface/hub" /
            ("models--" + model.replace("/", "--"))).exists()


@pytest.mark.skipif(not _cached(_MODEL), reason="model not cached; skip to avoid a download")
def test_real_model_truncates_and_normalises():
    import numpy as np

    encode = emb.EMBEDDERS["sentence_transformer"](model=_MODEL, dim=None)
    assert len(encode(["hello"])[0]) == 384

    encode = emb.EMBEDDERS["sentence_transformer"](model=_MODEL, dim=128)
    v = encode(["hello"])[0]
    assert len(v) == 128
    assert float(np.linalg.norm(v)) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.skipif(not _cached(_MODEL), reason="model not cached; skip to avoid a download")
def test_text_only_model_rejects_media(tmp_path):
    encode = emb.EMBEDDERS["sentence_transformer"](model=_MODEL, dim=384)
    with pytest.raises(ValueError, match="text only"):
        embed_documents(encode, [_chunk("image", ref=_png(tmp_path, (8, 8)))])


@pytest.mark.skipif(not _cached(_CLIP), reason="model not cached; skip to avoid a download")
def test_clip_embeds_text_and_images_into_one_space(tmp_path):
    encode = emb.EMBEDDERS["sentence_transformer"](model=_CLIP, dim=512)
    vectors = encode(["a red bar chart", emb.load_content(
        _chunk("image", ref=_png(tmp_path, (32, 32))))])
    assert [len(v) for v in vectors] == [512, 512]


def test_query_media_is_embedded_with_the_text_as_one_item():
    seen = []

    def fusing(items, query=False):
        seen.extend(items)
        return [[1.0, 0.0] for _ in items]

    fusing.fuses_media = True
    image = Path("/tmp/q.png")
    assert embed_query(fusing, "what is this", [image]) == [1.0, 0.0]
    assert seen == [["what is this", image]]   # one vector, not one per part

    with pytest.raises(ValueError, match="together with media"):
        embed_query(_multimodal, "what is this", [image])


def test_rate_limits_are_retried_and_bad_requests_are_not(monkeypatch):
    from src.rag import embedding

    monkeypatch.setattr(embedding.time, "sleep", lambda s: None)

    class Status(Exception):
        def __init__(self, code):
            self.status_code = code

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            # Wrapped, the way LangChain re-raises the SDK's error.
            raise RuntimeError("embedding failed") from Status(429)
        return "ok"

    assert embedding._with_retries(flaky) == "ok" and len(calls) == 3

    def bad_request():
        calls.append(1)
        raise Status(400)

    calls.clear()
    with pytest.raises(Status):
        embedding._with_retries(bad_request)
    assert len(calls) == 1
