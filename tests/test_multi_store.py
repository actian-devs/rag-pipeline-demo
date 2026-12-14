"""Tests for the multi-collection path: multimodal extraction, video twins, RRF."""

from types import SimpleNamespace

from langchain_core.documents import Document

from src.rag import text_extraction as te
from src.rag.chunking import router as R
from src.rag.chunking import video as V
from src.rag.chunking.video import derive
from src.rag.querying import _fuse
from src.rag.vector_store import Store, multi_store, rrf


def _doc(cid, modality, **meta):
    return Document(page_content="", metadata={"context_id": cid, "chunk_id": cid,
                                               "modality": modality, **meta})


def test_multimodal_extractor_routes_by_modality_and_passes_the_rest_through(monkeypatch):
    monkeypatch.setitem(te.TEXT_EXTRACTORS, "fake",
                        lambda tag: lambda docs: [Document(page_content=tag, metadata=d.metadata)
                                                  for d in docs])
    extract = te.build_text_extractor(SimpleNamespace(
        name="multimodal", params={"methods": {"audio": {"name": "fake", "params": {"tag": "a"}}}}))
    out = extract([_doc("x", "audio"), _doc("y", "image")])
    assert [d.page_content for d in out] == ["a", ""]


def test_keep_media_emits_the_chunk_before_its_transcript():
    project = te._project
    out = project([_doc("x", "audio", ref="/x.mp3", start_s=1.0, end_s=2.0)],
                  to_text=lambda doc, modality: [("words", {})], keep_media=True)
    assert [(d.metadata["modality"], d.page_content) for d in out] == [("audio", ""), ("text", "words")]
    assert out[1].metadata["start_s"] == 1.0  # the span survives onto the text piece


def test_video_twins_keep_the_span_and_pick_a_midpoint_frame(monkeypatch):
    monkeypatch.setattr(V, "has_audio", lambda ref: True)  # /v.mp4 is not a real file
    audio, frame = derive(_doc("v", "video", ref="/v.mp4", start_s=10.0, end_s=20.0),
                          ["audio", "image"])
    assert audio.metadata["modality"] == "audio" and audio.metadata["source_modality"] == "video"
    assert frame.metadata["frame_s"] == 15.0 and frame.metadata["end_s"] == 20.0


def test_router_derives_video_chunks(monkeypatch):
    monkeypatch.setattr(V, "has_audio", lambda ref: True)
    monkeypatch.setitem(R.CHUNKERS, R.chunker_name("video", "fast"),
                        lambda: lambda docs: [Document(page_content="", metadata={**d.metadata, "start_s": 0.0, "end_s": 4.0})
                                              for d in docs])
    chunk = R.build_multimodal_chunker(methods={}, derive={"video": ["audio", "image"]})
    out = chunk([Document(page_content="", metadata={"modality": "video", "ref": "/v.mp4"})])
    assert [c.metadata["modality"] for c in out] == ["audio", "image"]


def test_rrf_rewards_presence_in_several_lists():
    a, b, c = _doc("a", "text"), _doc("b", "image"), _doc("c", "audio")
    fused = rrf([[(a, 0.9), (b, 0.1)], [(b, 0.5), (c, 0.4)]], k=3)
    assert [d.metadata["chunk_id"] for d, _ in fused] == ["b", "a", "c"]


def test_multi_store_routes_writes_and_merges_searches():
    writes = {}

    def fake(name, hits):
        return Store(recreate=None, ensure=None, delete_docs=None, old_embedder_trace=None,
                     upsert=lambda ids, vecs, chunks: writes.setdefault(name, []).extend(
                         c.metadata["chunk_id"] for c in chunks),
                     search=lambda vector, k, using=None: hits)

    text, image = fake("text", [(_doc("t", "text"), 0.9)]), fake("image", [(_doc("i", "image"), 0.2)])
    store = multi_store({"text": text, "code": text, "image": image})
    store.upsert(["1", "2", "3"], [[0.0]] * 3, [_doc("t", "text"), _doc("c", "code"), _doc("i", "image")])
    assert writes == {"text": ["t", "c"], "image": ["i"]}
    assert len(store.search([0.0], 5)) == 2


def test_max_fusion_keeps_the_best_raw_score_without_rescaling():
    video, text = _doc("v", "video"), _doc("t", "text")
    hits = {"content": [(text, 0.6), (video, 0.3)], "audio": [(video, 0.7)]}
    pipeline = SimpleNamespace(store=SimpleNamespace(search=lambda v, k, using: hits[using]),
                               vector_weights=None, fusion="max")
    fused = _fuse(pipeline, [0.0], 2, ["content", "audio"])
    assert [(d.metadata["chunk_id"], s) for d, s in fused] == [("v", 0.7), ("t", 0.6)]


def test_dedupe_keeps_the_best_candidate_per_span_and_leaves_unspanned_chunks():
    from src.rag.reranking import select

    frame = _doc("f", "image", ref="/v.mp4", start_s=10.0, end_s=20.0)
    sound = _doc("a", "audio", ref="/v.mp4", start_s=10.0, end_s=20.0)
    notes = [_doc(f"n{i}", "text", ref="/notes.md") for i in range(2)]
    scored = [(frame, 0.9), (sound, 0.8), (notes[0], 0.7), (notes[1], 0.6)]
    kept = select(scored, "fixed", 3, dedupe=True)
    assert [d.metadata["chunk_id"] for d in kept] == ["f", "n0", "n1"]


def test_a_video_without_audio_gets_no_audio_twin(mp4):
    chunk = _doc("v", "video", ref=str(mp4([(2.0, (0, 0, 0))])), start_s=0.0, end_s=2.0)
    assert [t.metadata["modality"] for t in derive(chunk, ["audio", "image"])] == ["image"]


def test_unknown_derive_target_is_rejected_at_build_time():
    import pytest
    with pytest.raises(ValueError, match="cannot derive"):
        R.build_multimodal_chunker(methods={}, derive={"video": ["frame"]})
