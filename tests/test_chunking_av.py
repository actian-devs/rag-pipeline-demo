"""Tests for the audio and video chunkers, on real files decoded by PyAV."""

from types import SimpleNamespace

import pytest

pytest.importorskip("av", reason="audio/video needs the 'av' extra")

from langchain_core.documents import Document

from src.rag.chunking import build_chunker
from src.rag.embedding import load_content


def _spec(name, **params):
    return SimpleNamespace(name=name, params=params)


def _doc(modality, ref):
    return Document(page_content="", metadata={"modality": modality, "ref": str(ref),
                                               "context_id": "c"})


def test_audio_windows_overlap_and_stop_at_the_end(wav):
    ref = wav([(4.0, 0.5)])
    chunk = build_chunker(_spec("audio_fixed", window_s=2.0, overlap_s=1.0))
    spans = [(c.metadata["start_s"], c.metadata["end_s"]) for c in chunk([_doc("audio", ref)])]
    # No (3.0, 4.0) tail: the window ending at 4.0 already covers it.
    assert spans == [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)]


def test_audio_semantic_cuts_at_pauses_and_covers_the_whole_recording(wav, monkeypatch):
    # Silero's own accuracy is not ours to test; where the cuts land is.
    monkeypatch.setattr("faster_whisper.vad.get_speech_timestamps",
                        lambda audio, options, sampling_rate: [{"start": 0, "end": 16000},
                                                               {"start": 32000, "end": 64000}])
    chunk = build_chunker(_spec("audio_semantic", target_s=2.0, min_s=1.0, max_s=3.0))
    spans = [(c.metadata["start_s"], c.metadata["end_s"]) for c in chunk([_doc("audio", wav([(5.0, 0.5)]))])]
    # Mid-pause at 1.5, end of speech at 4.0, and the non-speech tail is kept.
    assert spans == [(0.0, 1.5), (1.5, 4.0), (4.0, 5.0)]
    assert all(type(v) is float for pair in spans for v in pair)  # JSON store payload


def test_audio_semantic_hard_cuts_a_recording_with_no_speech(wav):
    # A tone is not speech, so real VAD returns nothing; the file must not vanish.
    chunk = build_chunker(_spec("audio_semantic", target_s=2.0, min_s=1.0, max_s=3.0))
    spans = [(c.metadata["start_s"], c.metadata["end_s"]) for c in chunk([_doc("audio", wav([(4.0, 0.5)]))])]
    assert spans == [(0.0, 2.0), (2.0, 4.0)]


def test_video_frames_are_sampled_on_the_clock(mp4):
    ref = mp4([(4.0, (10, 10, 10))])
    chunk = build_chunker(_spec("video_fixed", window_s=2.0, overlap_s=0))
    starts = [c.metadata["start_s"] for c in chunk([_doc("video", ref)])]
    assert starts == [0.0, 2.0]


def test_video_semantic_cuts_where_the_picture_changes(mp4):
    ref = mp4([(2.0, (0, 0, 0)), (2.0, (255, 255, 255))])
    chunk = build_chunker(_spec("video_semantic", threshold=0.3, min_s=1.0,
                                target_s=2.0, max_s=3.0))
    scenes = chunk([_doc("video", ref)])
    assert len(scenes) == 2
    assert scenes[1].metadata["start_s"] == pytest.approx(2.0, abs=0.6)


def test_video_semantic_falls_back_to_fixed_windows_in_one_long_shot(mp4):
    # The failure this bounding exists for: a single-shot recording used to come back
    # as one unretrievable chunk. With no cut to snap to it falls back to target_s,
    # not to the max — a lecture should still segment at the size we asked for.
    ref = mp4([(9.0, (0, 0, 0))])
    chunk = build_chunker(_spec("video_semantic", min_s=2.0, target_s=3.0, max_s=4.0))
    spans = [(c.metadata["start_s"], c.metadata["end_s"]) for c in chunk([_doc("video", ref)])]
    assert spans == [(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]


def test_video_chunk_embeds_as_the_clip_of_its_span(mp4, tmp_path):
    # The native path hands a video embedder the whole segment, so the bytes must
    # cover that span alone — not a still, and not the whole file.
    import av

    ref = mp4([(2.0, (0, 0, 0)), (2.0, (255, 255, 255))])
    chunk = build_chunker(_spec("video_fixed", window_s=2.0, overlap_s=0))
    _black, white = chunk([_doc("video", ref)])
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(load_content(white).read())
    with av.open(str(cut)) as container:
        frames = list(container.decode(container.streams.video[0]))
    assert 18 <= len(frames) <= 22                                    # 2s at 10fps
    assert frames[0].to_image().convert("L").getpixel((32, 32)) > 215  # the white half


def test_audio_chunk_embeds_as_the_clip_of_its_span(wav, tmp_path):
    # Encoded bytes, not a waveform: every embedder that takes audio takes a file.
    from src.rag.utils import audio_samples, duration_s

    ref = wav([(1.0, 0.0), (2.0, 0.5), (1.0, 0.0)])   # silence, tone, silence
    doc = _doc("audio", ref)
    doc.metadata.update({"start_s": 1.0, "end_s": 3.0})
    clip = load_content(doc)
    assert clip.mime == "audio/mp3"

    cut = tmp_path / "cut.mp3"
    cut.write_bytes(clip.read())
    assert abs(duration_s(cut) - 2.0) < 0.1         # the span, not the whole file
    assert abs(audio_samples(cut)).max() > 0.4      # the tone, not the silence around it
