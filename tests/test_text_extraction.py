"""Tests for the text-extraction stage."""

from pathlib import Path
from types import SimpleNamespace
import pytest

from loaders import ref_doc, text_doc
from src.rag import text_extraction as te
from src.rag.text_extraction import build_text_extractor


def _extractor(name="image_to_text", **params):
    return build_text_extractor(SimpleNamespace(name=name, params=params))


def _fake_chat(monkeypatch, reply="cap"):
    """Stands in for the caption model. Records (prompt, media blocks) per call; `reply`
    is a string or a function of the call number."""
    calls = []

    def chat(messages):
        prompt, *blocks = messages[0].content
        calls.append((prompt["text"], blocks))
        return reply(len(calls)) if callable(reply) else reply

    monkeypatch.setattr(te, "build_chat", lambda *a, **kw: chat)
    monkeypatch.setattr(te, "media_block", lambda clip: {"clip": clip})  # no ffmpeg cut
    return calls


def test_mixed_batch_routes_per_document():
    text = text_doc("keep me", {})
    pdf = ref_doc("pdf", Path("/d/x.pdf"), {}, text="pdf words")
    out = _extractor()([text, pdf])
    assert [d.page_content for d in out] == ["keep me", "pdf words"]
    assert all(d.metadata["modality"] == "text" for d in out)


def test_pdf_text_layer_is_used_without_ocr():
    doc = ref_doc("pdf", Path("/d/x.pdf"), {"context_id": "x.pdf", "page": 1}, text="page one")
    (out,) = _extractor()([doc])
    assert out.page_content == "page one"
    assert out.metadata["modality"] == "text"
    assert out.metadata["source_modality"] == "pdf"


def test_image_ocr_produces_text_document(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    p = tmp_path / "pic.png"
    Image.new("RGB", (4, 4)).save(str(p))
    monkeypatch.setattr(te, "_ocr", lambda image, lang: "scanned words")
    doc = ref_doc("image", p, {"context_id": "pic.png"})
    (out,) = _extractor()([doc])
    assert out.page_content == "scanned words"
    assert out.metadata["modality"] == "text"
    assert out.metadata["source_modality"] == "image"


def test_image_with_empty_ocr_is_dropped(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    p = tmp_path / "blank.png"
    Image.new("RGB", (4, 4)).save(str(p))
    monkeypatch.setattr(te, "_ocr", lambda image, lang: "")
    doc = ref_doc("image", p, {})
    assert _extractor()([doc]) == []


def test_pdf_without_text_layer_falls_back_to_ocr(tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    pytest.importorskip("PIL.Image")
    p = tmp_path / "scan.pdf"
    pdf = fitz.open()
    pdf.new_page()
    pdf.save(str(p))
    pdf.close()
    monkeypatch.setattr(te, "_ocr", lambda image, lang: "ocr text")
    doc = ref_doc("pdf", p, {"page": 1})
    (out,) = _extractor()([doc])
    assert out.page_content == "ocr text"
    assert out.metadata["source_modality"] == "pdf"


def test_image_ocr_and_caption_land_in_one_piece(tmp_path, monkeypatch):
    pytest.importorskip("PIL.Image")
    from PIL import Image
    p = tmp_path / "fig.png"
    Image.new("RGB", (4, 4)).save(str(p))
    monkeypatch.setattr(te, "_ocr", lambda image, lang: "INVOICE 2024")
    _fake_chat(monkeypatch, "a white square")
    doc = ref_doc("image", p, {})

    (ocr_only,) = _extractor()([doc])
    (both,) = _extractor(caption_provider="gemini")([doc])

    # The words in the image and a description of it answer different queries, so
    # they ride in one piece rather than two documents.
    assert ocr_only.page_content == "INVOICE 2024"
    assert both.page_content == "INVOICE 2024\n\nCaption: a white square"
    assert (ocr_only.metadata["source_modality"], ocr_only.metadata["modality"]) == ("image", "text")


def test_long_ocr_is_split_to_fit_the_budget(tmp_path, monkeypatch):
    pytest.importorskip("PIL.Image")
    from PIL import Image
    p = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(str(p))
    monkeypatch.setattr(te, "_ocr", lambda image, lang: " ".join(["word"] * 40))
    _fake_chat(monkeypatch, "a dense page")
    doc = ref_doc("image", p, {})

    out = _extractor(max_chars=100, caption_provider="gemini")([doc])

    # 70 chars of OCR per piece, and the caption repeats: each piece is retrieved on
    # its own and they all came from the one image it describes.
    assert len(out) > 1
    assert all(len(d.page_content.split("\n\nCaption: ")[0]) <= 70 for d in out)
    assert all(d.page_content.endswith("Caption: a dense page") for d in out)


def test_short_ocr_is_one_piece_kept_verbatim(tmp_path, monkeypatch):
    pytest.importorskip("PIL.Image")
    from PIL import Image
    p = tmp_path / "pic.png"
    Image.new("RGB", (4, 4)).save(str(p))
    monkeypatch.setattr(te, "_ocr", lambda image, lang: "line one\nline two")
    doc = ref_doc("image", p, {})

    (out,) = _extractor(max_chars=100)([doc])

    # Under budget nothing is rewrapped, so OCR keeps the layout it read.
    assert out.page_content == "line one\nline two"


def test_image_without_text_gives_the_caption_the_whole_budget(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    p = tmp_path / "photo.png"
    Image.new("RGB", (4, 4)).save(str(p))
    monkeypatch.setattr(te, "_ocr", lambda image, lang: "")
    calls = _fake_chat(monkeypatch)

    _extractor(max_chars=10, caption_provider="gemini",
               caption_prompt="cap to {max_chars}")([ref_doc("image", p, {})])

    assert [prompt for prompt, _ in calls] == ["cap to 10"]


def test_failed_ocr_fails_the_image_even_with_a_caption(tmp_path, monkeypatch):
    pytest.importorskip("PIL.Image")
    from PIL import Image
    p = tmp_path / "fig.png"
    Image.new("RGB", (4, 4)).save(str(p))

    def no_tesseract(image, lang):
        raise RuntimeError("tesseract is not installed")

    monkeypatch.setattr(te, "_ocr", no_tesseract)
    _fake_chat(monkeypatch, "a white square")

    # A caption-only piece would overwrite a complete OCR+caption one on re-index.
    assert _extractor(caption_provider="gemini")([ref_doc("image", p, {})]) == []


def test_captioned_pdf_keeps_its_text_layer_and_skips_ocr(tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    pytest.importorskip("PIL.Image")
    p = tmp_path / "doc.pdf"
    pdf = fitz.open()
    pdf.new_page()
    pdf.save(str(p))
    pdf.close()
    monkeypatch.setattr(te, "_ocr", lambda image, lang: pytest.fail("OCR must not run"))
    calls = _fake_chat(monkeypatch, "a chart")
    doc = ref_doc("pdf", p, {"page": 1}, text="pdf words")

    (out,) = _extractor(caption_provider="gemini")([doc])

    # The text layer spares the OCR call but not the render: a chart on the page is
    # visual, and the words alone never describe it.
    assert out.page_content == "pdf words\n\nCaption: a chart"
    ((_, (block,)),) = calls
    assert block["image_url"].startswith("data:image/png")  # the rendered page
    assert out.metadata["source_modality"] == "pdf"


def _fake_whisper(monkeypatch, segments):
    """Stands in for the weights: faster-whisper would download hundreds of MB.
    Returns the kwargs it was called with, for the test to check."""
    import sys

    from src.rag import utils

    # Transcripts are cached per (ref, model, ...) for the life of the process, so
    # without this one test's fake segments answer the next test's call.
    utils._whisper_cache.clear()
    calls = []

    def transcribe(ref, **kwargs):
        calls.append(kwargs)
        return ([SimpleNamespace(text=t, start=a, end=b,
                                 no_speech_prob=0.0, avg_logprob=0.0) for t, a, b in segments], None)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(
        WhisperModel=lambda *a, **k: SimpleNamespace(transcribe=transcribe)))
    monkeypatch.setattr(utils, "has_audio", lambda ref: True)  # the refs are not real files
    return calls


def test_speech_is_transcribed_for_audio_and_video(monkeypatch):
    calls = _fake_whisper(monkeypatch, [(" the quarterly numbers ", 0.0, 4.5)])
    docs = [ref_doc("audio", Path("/d/talk.m4a"), {"context_id": "talk.m4a"}),
            ref_doc("video", Path("/d/demo.mp4"), {"context_id": "demo.mp4"})]

    out = _extractor("av_to_text")(docs)

    assert [d.page_content for d in out] == ["the quarterly numbers"] * 2
    assert [d.metadata["source_modality"] for d in out] == ["audio", "video"]
    assert all(d.metadata["modality"] == "text" for d in out)
    assert all(d.metadata["ref"].endswith((".m4a", ".mp4")) for d in out)  # provenance kept
    # On by default: without it Whisper invents speech over music and silence.
    assert all(c["vad_filter"] is True for c in calls)


def test_transcript_splits_into_spans_a_query_can_cite(monkeypatch):
    _fake_whisper(monkeypatch, [("first half", 0.0, 30.0), ("second half", 30.0, 61.5)])
    doc = ref_doc("audio", Path("/d/talk.m4a"), {"context_id": "talk.m4a"})

    def pieces(**params):
        return [(d.page_content, d.metadata["start_s"], d.metadata["end_s"])
                for d in _extractor("av_to_text", **params)([doc])]

    assert pieces(max_chars=12) == [("first half", 0.0, 30.0), ("second half", 30.0, 61.5)]
    # Under a budget that fits both, one piece spans the joined text.
    assert pieces() == [("first half second half", 0.0, 61.5)]


def test_caption_is_merged_into_the_window_it_describes(monkeypatch):
    _fake_whisper(monkeypatch, [("what was said", 0.0, 30.0)])
    _fake_chat(monkeypatch, "a flat colour")
    doc = ref_doc("video", Path("/d/demo.mp4"), {"context_id": "demo.mp4"})

    (out,) = _extractor("av_to_text", caption_provider="gemini")([doc])

    # Both halves in one piece, under one span: splitting them would divorce the
    # caption from the speech it belongs to.
    assert out.page_content == "what was said\n\nCaption: a flat colour"
    assert (out.metadata["start_s"], out.metadata["end_s"]) == (0.0, 30.0)


def test_audio_is_captioned_for_sound_not_pixels(monkeypatch):
    from src.rag.utils import AudioClip

    _fake_whisper(monkeypatch, [("what was said", 0.0, 30.0)])
    calls = _fake_chat(monkeypatch, "a siren wails")
    doc = ref_doc("audio", Path("/d/talk.m4a"), {"context_id": "talk.m4a"})

    (out,) = _extractor("av_to_text", caption_provider="gemini")([doc])

    # An audio file gets the sound prompt and an audio clip — asking a video prompt
    # about pixels that do not exist invites the model to invent them.
    assert out.page_content == "what was said\n\nCaption: a siren wails"
    ((prompt, (block,)),) = calls
    assert isinstance(block["clip"], AudioClip)
    assert "audio clip" in prompt and "Do NOT transcribe" in prompt


def test_caption_budget_comes_out_of_the_transcript_share(monkeypatch):
    _fake_whisper(monkeypatch, [("aaaa", 0.0, 1.0), ("bbbb", 1.0, 2.0)])
    calls = _fake_chat(monkeypatch)
    doc = ref_doc("video", Path("/d/demo.mp4"), {"context_id": "demo.mp4"})

    # max_chars 10 -> 7 for the transcript, so the two 4-char segments cannot share
    # a window, and the caption is told the 3 chars it has left.
    out = _extractor("av_to_text", max_chars=10,
                     caption_provider="gemini", caption_prompt="cap to {max_chars}")([doc])

    assert len(out) == 2
    assert [prompt for prompt, _ in calls] == ["cap to 3"] * 2


def test_silent_window_gives_the_caption_the_whole_budget(monkeypatch):
    from src.rag import utils

    _fake_whisper(monkeypatch, [])
    monkeypatch.setattr(utils, "duration_s", lambda ref: 10.0)
    calls = _fake_chat(monkeypatch)
    doc = ref_doc("video", Path("/d/demo.mp4"), {"context_id": "demo.mp4"})

    _extractor("av_to_text", max_chars=10,
               caption_provider="gemini", caption_prompt="cap to {max_chars}")([doc])

    assert [prompt for prompt, _ in calls] == ["cap to 10"]


def test_transcript_keeps_the_whole_budget_when_not_captioning(monkeypatch):
    _fake_whisper(monkeypatch, [("aaaa", 0.0, 1.0), ("bbbb", 1.0, 2.0)])
    doc = ref_doc("video", Path("/d/demo.mp4"), {"context_id": "demo.mp4"})

    (out,) = _extractor("av_to_text", max_chars=10)([doc])

    # No caption to fit, so both segments share one window rather than reserving 30%.
    assert out.page_content == "aaaa bbbb"


def test_code_documents_pass_through_untouched():
    doc = text_doc("def a(): pass", {"context_id": "a.py"})
    doc.metadata["modality"] = "code"
    (out,) = _extractor()([doc])
    assert out.page_content == "def a(): pass"
    assert out.metadata["modality"] == "code"


def test_failed_clip_caption_fails_the_whole_recording(monkeypatch):
    _fake_whisper(monkeypatch, [("first", 0.0, 30.0), ("second", 30.0, 60.0)])

    def flaky(call):
        if call == 2:
            raise RuntimeError("429")
        return "a chart"

    _fake_chat(monkeypatch, flaky)
    doc = ref_doc("video", Path("/d/demo.mp4"), {"context_id": "demo.mp4"})

    # Captioning was asked for: a transcript-only window must not stand in for it,
    # and the window that did caption can't be indexed alone either.
    assert _extractor("av_to_text", caption_provider="gemini", max_chars=8)([doc]) == []


def test_failed_scanned_page_drops_the_pdfs_text_pages_too(monkeypatch):
    from PIL import Image
    monkeypatch.setattr(te, "_render_pdf_page", lambda ref, page: Image.new("RGB", (4, 4)))

    def fail(call):
        raise RuntimeError("503")

    _fake_chat(monkeypatch, fail)
    meta = {"context_id": "r.pdf", "ref": "r.pdf"}
    text_page = text_doc("page one", {**meta, "page": 1})
    scanned = ref_doc("pdf", Path("r.pdf"), {**meta, "page": 2})

    assert _extractor(caption_provider="gemini")([text_page, scanned]) == []


def test_video_without_audio_is_indexed_on_captions_alone(mp4, monkeypatch):
    ref = mp4([(3.0, (10, 10, 10))])  # no audio track
    _fake_chat(monkeypatch, "a grey screen")
    doc = ref_doc("video", ref, {"context_id": "mute.mp4"})

    out = _extractor("av_to_text", caption_provider="gemini", silent_window_s=2.0)([doc])

    assert [d.page_content for d in out] == ["a grey screen"] * 2
