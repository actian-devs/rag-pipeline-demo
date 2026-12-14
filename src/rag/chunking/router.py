"""Multimodal chunking router."""

from __future__ import annotations

import inspect
from typing import Callable

from .registry import CHUNKERS, chunker, chunker_catalog, chunker_name


@chunker("multimodal")
def build_multimodal_chunker(methods: dict, strategy: str | dict = "fast", embedder=None,
                             derive: dict | None = None):
    """Routes each document to its (modality, strategy) chunker, or passes it
    through when none registered. `derive` turns each chunk of a modality into
    other-modality twins of the same span, e.g. {"video": ["audio", "image"]} keeps
    no video chunk and indexes its soundtrack and a frame instead (list "video" too
    to keep it)."""
    from .video import DERIVABLE, derive as derive_video

    derive = dict(derive or {})
    if set(derive) - {"video"}:
        raise ValueError(f"derive is only defined for video chunks, got {sorted(derive)}")
    for targets in derive.values():
        if unknown := set(targets) - set(DERIVABLE):
            raise ValueError(f"cannot derive {sorted(unknown)} from video; "
                             f"expected {list(DERIVABLE)}")
    known = {s for _, _, s in chunker_catalog()}
    # A per-modality map so one mixed folder can take code by AST and prose semantically.
    strategies = dict(strategy) if isinstance(strategy, dict) else {"default": strategy}
    strategies.setdefault("default", "fast")
    for value in strategies.values():
        if value not in known:
            raise ValueError(f"unknown strategy {value!r}; registered: {sorted(known)}")
    cache: dict[tuple[str, str], Callable | None] = {}  # (modality, strategy) pairs

    def get_chunker(modality: str, strategy: str) -> Callable | None:
        key = (modality, strategy)
        if key not in cache:
            try:
                factory = CHUNKERS[chunker_name(modality, strategy)]
            except NotImplementedError:
                cache[key] = None  # nothing registered
            else:
                params = dict(methods.get(f"{modality}.{strategy}", {}))
                if "embedder" in inspect.signature(factory).parameters:
                    cache[key] = factory(embedder, **params)
                else:
                    cache[key] = factory(**params)
        return cache[key]

    def chunk(documents):
        out = []
        for doc in documents:
            modality = doc.metadata.get("modality", "text")
            strategy = strategies.get(modality, strategies["default"])
            chunker = get_chunker(modality, strategy)
            chunks = chunker([doc]) if chunker else [doc]
            for c in chunks:
                c.metadata["chunk_strategy"] = f"{modality}.{strategy}"
            if modality in derive:
                chunks = [twin for c in chunks for twin in derive_video(c, derive[modality])]
            out.extend(chunks)
        return out

    return chunk


@chunker("passthrough")
def build_passthrough_chunker():
    def chunk(documents):
        return list(documents)

    return chunk
