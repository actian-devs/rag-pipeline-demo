from __future__ import annotations

import base64
import io
import mimetypes
import subprocess
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document


def image_data_url(source, mime: str | None = None) -> str:
    """source is a path, or an already-loaded image such as a rendered PDF page
    that was never a file of its own."""
    if hasattr(source, "save"):
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
    path = Path(source)
    mime = mime or mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def image_block(source, mime: str | None = None) -> dict:
    return {"type": "image_url", "image_url": image_data_url(source, mime)}


def media_block(item, mime: str | None = None) -> dict:
    """A chat-content block for whatever a source resolved to. A clip goes as itself
    rather than as a still: motion, and any text that appears partway through a
    segment, are exactly what one frame drops."""
    if isinstance(item, (AudioClip, VideoClip)):
        return {"type": "media", "mime_type": item.mime,
                "data": base64.b64encode(item.read()).decode()}
    return image_block(item, mime)


def span(start_s: float, end_s: float) -> dict:
    """Where in a recording something was said or shown. Carried by every audio/video
    chunk and transcript piece, so an answer can cite a position and a player can
    jump to it."""
    # float() because numpy scalars reach here from the silence scan, and the store
    # payload has to be plain JSON.
    return {"start_s": float(round(start_s, 2)), "end_s": float(round(end_s, 2))}


def duration_s(ref) -> float:
    """Seconds of audio or video. PyAV wheels bundle ffmpeg, so this needs no system
    binary."""
    import av

    with av.open(str(ref)) as container:
        if container.duration is None:  # streamed or truncated file
            raise ValueError(f"no duration in {ref}")
        return container.duration / av.time_base


def sliding_windows(window_s: float, overlap_s: float):
    """Windows over a whole recording, each starting `window_s - overlap_s` after the
    last, so content one boundary cuts is whole in its neighbour. Shared by the audio
    and video fixed chunkers."""
    if window_s <= 0:
        raise ValueError("'window_s' must be positive")
    if not 0 <= overlap_s < window_s:
        raise ValueError("'overlap_s' must be in [0, window_s)")

    hop = window_s - overlap_s

    def chunk(documents):
        out = []
        for doc in documents:
            total = duration_s(doc.metadata["ref"])
            start = 0.0
            while True:
                end = min(start + window_s, total)
                out.append(Document(page_content="",
                                    metadata={**doc.metadata, **span(start, end)}))
                # Stepping past a window that already reached the end would only add a
                # tail it contains.
                if end >= total:
                    break
                start += hop
        return out

    return chunk


def snapped_windows(find_cuts, target_s: float, min_s: float, max_s: float):
    """Windows over a whole recording that end at natural breaks. `find_cuts(ref)`
    returns (candidate cut times, total seconds); each window ends at the candidate
    nearest `target_s` within [min_s, max_s], or at `target_s` when none is in reach.
    Shared by the semantic audio (pauses) and video (scene changes) chunkers."""
    if not 0 < min_s <= target_s <= max_s:
        raise ValueError("expected 0 < min_s <= target_s <= max_s")

    def chunk(documents):
        out = []
        for doc in documents:
            cuts, total = find_cuts(doc.metadata["ref"])
            bounds, start = [], 0.0
            while total - start > max_s:
                reachable = [c for c in cuts if start + min_s <= c <= start + max_s]
                start = (min(reachable, key=lambda c: abs(c - (start + target_s)))
                         if reachable else start + target_s)
                bounds.append(start)
            # A tail below min_s retrieves nothing alone, so it rides on the last window.
            if bounds and total - bounds[-1] < min_s:
                bounds.pop()
            bounds = [0.0, *bounds, total]
            out += [Document(page_content="", metadata={**doc.metadata, **span(a, b)})
                    for a, b in zip(bounds, bounds[1:]) if b > a]
        return out

    return chunk


AUDIO_RATE = 16000   # what VAD, Whisper and the speech embedders all expect


def has_audio(ref) -> bool:
    """False for a video with no audio track (screen recordings, muted clips)."""
    import av

    with av.open(str(ref)) as container:
        return bool(container.streams.audio)


def audio_samples(ref, start_s: float = 0.0, end_s: float | None = None,
                  rate: int = AUDIO_RATE):
    """Mono float samples for a slice of a recording — an audio chunk's waveform, the
    counterpart of video_frame's pixels. Decodes the whole file and then slices: fine
    for lecture-length audio, a multi-hour recording would want streaming."""
    import av
    import numpy as np

    blocks = []
    with av.open(str(ref)) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype="float32")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for frame in container.decode(container.streams.audio[0]):
            blocks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        blocks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]  # flush
    samples = np.concatenate(blocks) if blocks else np.zeros(0, dtype="float32")
    return samples[int(start_s * rate):None if end_s is None else int(end_s * rate)]


def _hallucinated(segment) -> bool:
    """Whisper invents text over music and room tone — a cooking video with no speech
    comes back as repeated "1.5mm" lines. Such segments score as near-silence with a
    bad decode, so drop them rather than index words nobody said."""
    return segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0


_whisper_cache: dict = {}  # (ref, model, language, vad) -> [(start_s, end_s, text), ...]


def whisper_transcript(ref, model: str = "base", language: str | None = None,
                       device: str = "auto", compute_type: str = "int8", vad: bool = True):
    """Word-level timestamps for the whole recording, transcribed once and cached —
    callers slice out whichever span they need rather than re-running Whisper per
    chunk."""
    key = (str(ref), model, language, vad)
    if key not in _whisper_cache and not has_audio(ref):
        _whisper_cache[key] = []
    if key not in _whisper_cache:
        from faster_whisper import WhisperModel

        whisper = WhisperModel(model, device=device, compute_type=compute_type)
        segments, _ = whisper.transcribe(ref, language=language, vad_filter=vad)
        _whisper_cache[key] = [(s.start, s.end, s.text.strip()) for s in segments
                               if not _hallucinated(s)]
    return _whisper_cache[key]


def _cut(ref, start_s, end_s, *encode_args) -> bytes:
    """The [start_s, end_s) slice of a recording, encoded to stdout. Re-encoded rather
    than stream-copied: `-c copy` snaps to the preceding keyframe and would hand the
    model part of the neighbouring segment."""
    duration = [] if end_s is None else ["-t", str(end_s - start_s)]
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start_s), "-i", str(ref),
         *duration, *encode_args, "-"],
        capture_output=True)
    if done.returncode:
        # Without this the caller gets a bare CalledProcessError and ffmpeg's actual
        # complaint — the only thing that says what went wrong — is thrown away.
        # A negative code is a signal: ffmpeg was killed, so stderr is often empty.
        raise RuntimeError(f"ffmpeg failed on {ref} [{start_s}, {end_s}] "
                           f"(exit {done.returncode}): "
                           f"{done.stderr.decode(errors='replace').strip()}")
    return done.stdout


@dataclass(frozen=True)
class VideoClip:
    """A segment of a recording, cut to bytes only when an embedder asks for them.
    `embed_documents` materialises every chunk's content in one list, so handing it
    decoded clips up front would not fit in memory. `mime` travels with the clip so
    an embedder can label the payload without being told the modality."""

    ref: str
    start_s: float
    end_s: float | None = None
    mime: str = "video/mp4"

    def read(self) -> bytes:
        # frag_keyframe+empty_moov because mp4 is otherwise unwritable to a pipe.
        return _cut(self.ref, self.start_s, self.end_s,
                    "-f", "mp4", "-movflags", "frag_keyframe+empty_moov")


@dataclass(frozen=True)
class AudioClip:
    """The audio counterpart of VideoClip, same laziness for the same reason."""

    ref: str
    start_s: float
    end_s: float | None = None
    mime: str = "audio/mp3"

    def read(self) -> bytes:
        # Not wav: its header carries a length ffmpeg cannot seek back to write on a
        # pipe, so it ships a bogus 0x7FFFFFFF that strict readers mis-decode. mp3 is
        # frame-based and needs no such fixup. The codec is pinned because `-f ogg`
        # picks flac by default, which fails on a partial block. -vn so a video
        # container yields its audio track alone.
        return _cut(self.ref, self.start_s, self.end_s,
                    "-vn", "-c:a", "libmp3lame", "-f", "mp3")


def video_frame(ref, t: float):
    """The frame shown at second `t`, as a PIL image — a video chunk's pixels."""
    import av

    with av.open(str(ref)) as container:
        stream = container.streams.video[0]
        container.seek(int(t / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            # Seek lands on the preceding keyframe, so decode forward to t.
            if frame.time is None or frame.time >= t - 1e-3:
                return frame.to_image()
        raise ValueError(f"no video frame at {t}s in {ref}")


def sampled_frames(ref, every_s: float):
    """(second, frame) pairs, roughly one per `every_s`, in a single decode pass —
    seeking per frame would decode from the preceding keyframe every time."""
    import av

    with av.open(str(ref)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        due = 0.0
        for frame in container.decode(stream):
            if frame.time is not None and frame.time >= due:
                yield frame.time, frame
                due = frame.time + every_s
