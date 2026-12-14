"""Audio chunkers."""

from __future__ import annotations

from ..utils import AUDIO_RATE, audio_samples, sliding_windows, snapped_windows
from .registry import chunker


@chunker("audio_fixed", modality="audio", strategy="fast")
def _audio_fixed(window_s: float = 30.0, overlap_s: float = 5.0):
    return sliding_windows(window_s, overlap_s)


@chunker("audio_semantic", modality="audio", strategy="semantic")
def _audio_semantic(threshold: float = 0.5, min_silence_s: float = 0.5,
                    target_s: float = 10.0, min_s: float = 5.0, max_s: float = 15.0):
    """Windows cut at pauses in speech."""
    def pauses(ref):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        samples = audio_samples(ref)
        options = VadOptions(threshold=threshold,
                             min_silence_duration_ms=int(min_silence_s * 1000))
        speech = get_speech_timestamps(samples, options, sampling_rate=AUDIO_RATE)
        # Mid-pause, so neither side loses the edge of a word; plus where speech starts
        # and stops, to part it from music or silence around it.
        cuts = [(a["end"] + b["start"]) / 2 for a, b in zip(speech, speech[1:])]
        if speech:
            cuts = [speech[0]["start"], *cuts, speech[-1]["end"]]
        return [c / AUDIO_RATE for c in cuts], len(samples) / AUDIO_RATE

    return snapped_windows(pauses, target_s, min_s, max_s)
