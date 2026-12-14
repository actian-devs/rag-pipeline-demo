"""The UI reuses one extraction for the chunk preview and for indexing."""

from types import SimpleNamespace

import pytest

import ui_service
from loaders import ref_doc, text_doc
from src.rag import text_extraction as te


def test_extraction_runs_once_and_its_pieces_skip_the_chunker(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    good, blank = tmp_path / "scan.png", tmp_path / "blank.png"
    Image.new("RGB", (4, 4)).save(good)
    Image.new("RGB", (4, 4)).save(blank)
    calls = []
    monkeypatch.setattr(te, "_ocr", lambda image, lang: calls.append(1) or (
        "" if len(calls) == 2 else "a b c d e f"))
    docs = [text_doc("x " * 50, {"context_id": "a.txt", "title": "a.txt"}),
            ref_doc("image", good, {"context_id": "scan", "title": "scan.png"}),
            ref_doc("image", blank, {"context_id": "blank", "title": "blank.png"})]

    by_file, rows, failed = ui_service.extract_documents({"name": "image_to_text", "params": {}}, docs)
    config = SimpleNamespace(chunker=SimpleNamespace(
        name="text_recursive", params={"chunk_size": 20, "chunk_overlap": 0}))
    chunk_rows, _ = ui_service.preview_chunks(config, docs, embedder=None, by_file=by_file)

    assert failed == ["blank.png"]
    assert len(calls) == 2  # the preview replayed the extraction instead of re-running OCR
    # The text file is split; the OCR piece arrives whole.
    assert [r["content"] for r in chunk_rows if r["source"] == "scan.png"] == ["a b c d e f"]
    assert len([r for r in chunk_rows if r["source"] == "a.txt"]) > 1


def test_per_group_extractor_choice_round_trips_through_config():
    from config import RagComponent

    choice = {"image_to_text": None,  # images embedded directly
              "av_to_text": {"model": "base", "caption_provider": "none",
                             "caption_model": "gemini-2.5-flash", "max_chars": 500}}
    config = ui_service.extractor_config(choice)

    assert set(config["params"]["methods"]) == {"audio", "video"}  # images pass through
    assert "caption_provider" not in config["params"]["methods"]["audio"]["params"]
    back = ui_service._extractor_selection(RagComponent(**config))
    assert back == {"image_to_text": None, "av_to_text": {"model": "base", "max_chars": 500}}
    assert ui_service.extractor_config(dict.fromkeys(choice)) is None  # all direct: no extractor


def test_only_media_set_to_extract_text_requires_the_extraction_step(tmp_path):
    image = ref_doc("image", tmp_path / "pic.png", {"context_id": "pic"})
    audio_only = ui_service.extractor_config(
        {"image_to_text": None, "av_to_text": {"model": "base"}})

    # Images embedded directly: an image-only upload goes straight to chunking.
    assert not ui_service.needs_extraction(audio_only, [image])
    assert ui_service.needs_extraction(audio_only, [ref_doc("audio", tmp_path / "a.mp3",
                                                            {"context_id": "a"})])
    assert not ui_service.needs_extraction(None, [image])


def test_reranking_off_drops_the_selection_cut_from_the_config():
    sels = ui_service.default_selections()
    sels["reranker"] = {**sels["reranker"], "enabled": False}
    d = ui_service.config_dict(sels)
    assert "reranker" not in d and "selection" not in d
    assert ui_service.config_from_selections(sels).selection is None
