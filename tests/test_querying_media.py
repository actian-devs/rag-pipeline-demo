from types import SimpleNamespace

from langchain_core.documents import Document

from src.rag.querying import (_source_dict, attachments, cite, generate_answer,
                              run_reranking)


def _video_chunk(name, i):
    """A native-path video segment: a span and a ref, no text at all."""
    return Document(page_content="", metadata={
        "chunk_id": f"{name}_{i}", "context_id": name, "modality": "video",
        "ref": f"/tmp/{name}", "start_s": i * 10.0, "end_s": i * 10.0 + 10.0})


def _pipeline(**over):
    base = dict(reranker=None, selection="fixed", fixed_k=3, k=10, min_k=None, g=None,
                max_per_source=None, dedupe_spans=False)
    return SimpleNamespace(**{**base, **over})


def _captioned_chunk():
    return Document(page_content="a white wind turbine on a green hillside",
                    metadata={"chunk_id": "t.png_0", "context_id": "t.png",
                              "modality": "text", "source_modality": "image",
                              "ref": "/tmp/t.png"})


def test_media_survives_the_rerank_rebuild():
    source = _source_dict(_captioned_chunk(), 0.83)
    assert source["media"]["ref"] == "/tmp/t.png"

    (out,) = run_reranking(_pipeline(), "wind power", [source])
    # run_reranking rebuilds Documents from the dicts; it used to drop metadata here.
    assert out["media"] == source["media"]


def _transcribed_chunk():
    return Document(page_content="revenue grew twelve percent",
                    metadata={"chunk_id": "talk.mp4_3", "context_id": "talk.mp4",
                              "modality": "text", "source_modality": "video",
                              "ref": "/tmp/talk.mp4", "start_s": 192.0, "end_s": 207.5})


def test_attachments_pick_media_derived_sources_only():
    image = _source_dict(_captioned_chunk(), 0.8)
    plain = _source_dict(Document(page_content="text about turbines",
                                  metadata={"chunk_id": "d.txt_0", "modality": "text"}), 0.7)
    assert attachments([image, plain]) == [("t.png", "/tmp/t.png")]
    assert attachments([image, image]) == [("t.png", "/tmp/t.png")]   # same pixels only once
    assert attachments([image], limit=0) == []


def test_citation_places_the_source_in_the_recording():
    assert cite(_source_dict(_transcribed_chunk(), 0.8)) == "talk.mp4 @ 3:12-3:27"
    assert cite(_source_dict(_captioned_chunk(), 0.8)) == "t.png"


def test_one_video_does_not_fill_the_whole_cut():
    # A long recording yields many adjacent segments; without a cap they crowd out
    # every other source before the cut is even applied.
    retrieved = [_source_dict(_video_chunk("talk.mp4", i), 0.9 - i / 100) for i in range(5)]
    retrieved += [_source_dict(_video_chunk("other.mp4", 0), 0.4)]
    out = run_reranking(_pipeline(fixed_k=3, max_per_source=2), "guitar", retrieved)
    assert [s["source"] for s in out] == ["talk.mp4", "talk.mp4", "other.mp4"]


def test_text_free_candidates_skip_the_reranker():
    # The native video path has no page_content, and a cross-encoder scores every
    # empty string 0.0 — which would replace the retrieval order with an arbitrary one.
    def never(question, docs):
        raise AssertionError("reranker ran on text-free candidates")

    retrieved = [_source_dict(_video_chunk("talk.mp4", i), 0.9 - i / 10) for i in range(3)]
    out = run_reranking(_pipeline(reranker=never, fixed_k=3), "guitar", retrieved)
    assert [s["retrieval_score"] for s in out] == [0.9, 0.8, 0.7]


def test_a_video_source_is_attached_as_its_clip_not_a_frame():
    ((_, clip),) = attachments([_source_dict(_video_chunk("talk.mp4", 2), 0.7)])
    assert (clip.ref, clip.start_s, clip.end_s) == ("/tmp/talk.mp4", 20.0, 30.0)
    assert clip.mime == "video/mp4"


def test_text_free_sources_do_not_read_as_an_empty_context(monkeypatch):
    # An empty passage plus "say I don't know" talks the model out of using the media
    # that is sitting in the same message.
    monkeypatch.setattr("src.rag.querying.attachments", lambda s, limit=None: [])
    sent = {}
    pipeline = SimpleNamespace(generator=lambda m: sent.setdefault("m", m) and "ok",
                               generator_id="gemini")
    generate_answer(pipeline, "what is shown",
                    [_source_dict(_video_chunk("talk.mp4", 1), 0.7)])
    prompt = sent["m"][0].content[0]["text"]
    assert "[talk.mp4 @ 0:10-0:20]\n(no text — attached below as media)" in prompt


def test_the_questions_media_reaches_the_answer_labelled_and_uncapped(monkeypatch):
    # Unlabelled, the user's picture reads as retrieved evidence; and it is part of the
    # question, so the source cap must not drop it.
    monkeypatch.setattr("src.rag.querying.attachments", lambda s, limit=None: [])
    monkeypatch.setattr("src.rag.querying.media_block", lambda item, mime=None: {"media": item})
    sent = {}
    pipeline = SimpleNamespace(generator=lambda m: sent.setdefault("m", m) and "ok",
                               generator_id="gemini")
    generate_answer(pipeline, "what model is this", [_source_dict(_captioned_chunk(), 0.8)],
                    max_images=0, media=["/tmp/q.png"])
    blocks = sent["m"][0].content
    assert blocks[-1] == {"media": "/tmp/q.png"}
    assert "user's own media" in blocks[-2]["text"]


def test_a_text_reranker_gets_the_question_without_its_media():
    calls = []

    def text_only(question, docs):
        calls.append(question)
        return [(d, 1.0) for d in docs]

    text_only.handles_media = False
    run_reranking(_pipeline(reranker=text_only), "what model is this",
                  [_source_dict(_captioned_chunk(), 0.8)], media=["/tmp/q.png"])
    assert calls == ["what model is this"]


def test_each_attached_clip_is_labelled_with_its_source(monkeypatch):
    # Two text-free sounds in one prompt are indistinguishable unless each says
    # which file it is.
    monkeypatch.setattr("src.rag.querying.media_block", lambda item, mime=None: {"media": item})
    sent = {}
    pipeline = SimpleNamespace(generator=lambda m: sent.setdefault("m", m) and "ok",
                               generator_id="gemini")
    generate_answer(pipeline, "what does this mean", [_source_dict(_video_chunk("buzz.wav", 0), 0.7)])
    blocks = sent["m"][0].content
    clip = next(i for i, b in enumerate(blocks) if "media" in b)
    assert blocks[clip - 1]["text"] == "[buzz.wav @ 0:00-0:10] attached:"


def test_a_media_file_gone_since_indexing_is_skipped_not_fatal(tmp_path):
    # The store keeps only the path; the file behind it can be moved, deleted, or a
    # temporary upload that no longer exists.
    sent = {}
    pipeline = SimpleNamespace(generator=lambda m: sent.setdefault("m", m) and "ok",
                               generator_id="gemini")
    source = _source_dict(_captioned_chunk(), 0.8)
    source["media"]["ref"] = str(tmp_path / "gone.png")

    assert generate_answer(pipeline, "what is shown", [source]) == "ok"
    blocks = sent["m"][0].content
    assert len(blocks) == 1 and "media is part of that context" not in blocks[0]["text"]


def test_a_failing_reranker_keeps_the_retrieval_order():
    def down(question, docs):
        raise RuntimeError("429 quota exceeded")

    retrieved = [_source_dict(_captioned_chunk(), 0.8),
                 _source_dict(_transcribed_chunk(), 0.6)]
    out = run_reranking(_pipeline(reranker=down), "turbines", retrieved)
    assert [s["retrieval_score"] for s in out] == [0.8, 0.6]
    assert all(s["rerank_score"] is None for s in out)


def test_without_a_selection_the_search_top_k_is_kept_as_is():
    retrieved = [_source_dict(_video_chunk("talk.mp4", i), 0.9 - i / 10) for i in range(5)]
    out = run_reranking(_pipeline(selection=None, fixed_k=None), "guitar", retrieved)
    assert [s["chunk_id"] for s in out] == [r["chunk_id"] for r in retrieved]
