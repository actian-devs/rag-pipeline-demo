"""Video chunkers."""

from __future__ import annotations

import re
import subprocess

from langchain_core.documents import Document

from ..utils import duration_s, has_audio, sliding_windows, snapped_windows
from .registry import chunker


@chunker("video_fixed", modality="video", strategy="fast")
def _video_fixed(window_s: float = 8.0, overlap_s: float = 0.0):
    return sliding_windows(window_s, overlap_s)


DERIVABLE = ("audio", "image", "video")


def _scene_cuts(ref, threshold: float) -> list[float]:
    # Scored on a 320px-wide resolution
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(ref), "-an", "-f", "null",
         "-vf", f"scale=320:-2,select='gt(scene,{threshold})',metadata=print:file=-", "-"],
        capture_output=True, text=True, check=True).stdout
    return [float(t) for t in re.findall(r"pts_time:(\d+(?:\.\d+)?)", out)]


def derive(chunk, targets):
    """A video chunk as its parts: the same span as an audio chunk (the soundtrack, cut by AudioClip),
    as an image chunk (one frame, at the midpoint), or kept as video. Every twin keeps
    the span and `source_modality: video`."""
    out = []
    for target in targets:
        if target == "audio" and not has_audio(chunk.metadata["ref"]):
            continue
        meta = {**chunk.metadata, "modality": target, "source_modality": "video"}
        if target == "image":
            end = chunk.metadata.get("end_s")
            start = chunk.metadata.get("start_s", 0.0)
            meta["frame_s"] = start if end is None else (start + end) / 2
        out.append(Document(page_content="", metadata=meta))
    return out


@chunker("video_semantic", modality="video", strategy="semantic")
def _video_scenes(threshold: float = 0.3, target_s: float = 10.0,
                  min_s: float = 5.0, max_s: float = 15.0):
    return snapped_windows(lambda ref: (_scene_cuts(ref, threshold), duration_s(ref)),
                           target_s, min_s, max_s)
