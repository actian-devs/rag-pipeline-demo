"""The media side of reranking: which rerankers may see a text-free candidate, and
what the multimodal one actually sends."""

from types import SimpleNamespace

from langchain_core.documents import Document

from src.rag.reranking import build_reranker


def _spec(name, **params):
    return SimpleNamespace(name=name, params=params)


def _video_doc(ref, start_s=0.0):
    return Document(page_content="", metadata={"chunk_id": "v0", "modality": "video",
                                               "ref": str(ref), "start_s": start_s})


def test_only_the_llm_reranker_claims_media(monkeypatch):
    monkeypatch.setattr("src.rag.reranking.build_chat",
                        lambda provider, **kw: lambda messages: "{}")
    assert build_reranker(_spec("llm", provider="ollama")).handles_media is True
    assert build_reranker(_spec("cross_encoder",
                                model="cross-encoder/ms-marco-MiniLM-L-6-v2")
                          ).handles_media is False


def test_llm_reranker_sends_the_frame_behind_a_text_free_candidate(mp4, monkeypatch):
    sent = []
    monkeypatch.setattr("src.rag.reranking.build_chat",
                        lambda provider, **kw: lambda messages: sent.append(messages) or '{"0": 7}')

    ref = mp4([(2.0, (0, 0, 0)), (2.0, (255, 255, 255))])
    rerank = build_reranker(_spec("llm", provider="ollama"))
    (scored,) = rerank("a white screen", [_video_doc(ref, start_s=3.0)])

    assert scored[1] == 0.7          # scores come back normalised from 0-10
    blocks = sent[0][0].content
    images = [b for b in blocks if b.get("type") == "image_url"]
    assert len(images) == 1                      # the frame at start_s, not nothing
    assert images[0]["image_url"].startswith("data:image/png;base64,")
    # The passage label precedes its image so the model can tie the two together.
    assert blocks[blocks.index(images[0]) - 1]["text"].startswith("[0]")


def test_clips_mode_judges_a_soundtrack_as_sound_and_a_frame_twin_at_its_midpoint(monkeypatch):
    sent, frames = [], []
    monkeypatch.setattr("src.rag.reranking.build_chat",
                        lambda provider, **kw: lambda m: sent.append(m) or '{"0": 9, "1": 2}')
    monkeypatch.setattr("src.rag.reranking.media_block", lambda item: {"type": "media", "clip": item})
    monkeypatch.setattr("src.rag.reranking.video_frame", lambda ref, t: frames.append(t) or "frame")
    monkeypatch.setattr("src.rag.reranking.image_block", lambda img, mime=None: {"type": "image_url"})
    span = {"ref": "/v.mp4", "source_modality": "video", "start_s": 10.0, "end_s": 20.0}
    sound = Document(page_content="", metadata={**span, "chunk_id": "a", "modality": "audio"})
    frame = Document(page_content="", metadata={**span, "chunk_id": "f", "modality": "image",
                                                "frame_s": 15.0})

    rerank = build_reranker(_spec("llm", provider="gemini", clips=True))
    scored = rerank("car driving sound", [sound, frame])

    media = [b for b in sent[0][0].content if b.get("type") in ("media", "image_url")]
    assert type(media[0]["clip"]).__name__ == "AudioClip"   # the sound, not a video frame
    assert frames == [15.0]                                  # the frame that was embedded
    assert [d.metadata["chunk_id"] for d, _ in scored] == ["a", "f"]


def test_a_candidate_whose_file_is_gone_is_judged_on_its_text(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr("src.rag.reranking.build_chat",
                        lambda provider, **kw: lambda m: sent.append(m) or '{"0": 6}')
    gone = Document(page_content="a turbine", metadata={
        "chunk_id": "i", "modality": "text", "source_modality": "image",
        "ref": str(tmp_path / "gone.png")})

    (scored,) = build_reranker(_spec("llm", provider="ollama"))("turbines", [gone])

    assert scored[1] == 0.6
    assert not [b for b in sent[0][0].content if b.get("type") == "image_url"]
