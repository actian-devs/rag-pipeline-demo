"""Synthesised audio and video, so the media tests run on real files without
carrying binaries in the repo."""

import math
import struct
import wave

import pytest

RATE = 16000


@pytest.fixture
def wav(tmp_path):
    def make(segments, name="clip.wav"):
        """segments: (seconds, amplitude) pairs — amplitude 0 is silence."""
        ref = tmp_path / name
        with wave.open(str(ref), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            for seconds, amplitude in segments:
                samples = [int(amplitude * 32767 * math.sin(2 * math.pi * 440 * i / RATE))
                           for i in range(int(seconds * RATE))]
                w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return ref

    return make


@pytest.fixture
def mp4(tmp_path):
    def make(shots, fps=10, size=64, name="clip.mp4"):
        """shots: (seconds, (r, g, b)) pairs, each a flat-coloured run of frames."""
        av = pytest.importorskip("av", reason="video needs the 'av' extra")
        import numpy as np

        ref = tmp_path / name
        with av.open(str(ref), "w") as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.width = stream.height = size
            stream.pix_fmt = "yuv420p"
            i = 0
            for seconds, colour in shots:
                for _ in range(int(seconds * fps)):
                    frame = av.VideoFrame.from_ndarray(
                        np.full((size, size, 3), colour, dtype="uint8"), format="rgb24")
                    frame.pts = i
                    container.mux(stream.encode(frame))
                    i += 1
            container.mux(stream.encode())
        return ref

    return make
