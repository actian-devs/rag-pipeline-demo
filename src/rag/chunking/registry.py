"""Chunker registry and builder."""

from __future__ import annotations

import inspect
from typing import Callable

CHUNKERS: dict[str, Callable] = {}
_CHUNKER_MAP: dict[tuple[str, str], str] = {}   # (modality, strategy) -> chunker name


def chunker(name: str, modality: str | None = None, strategy: str | None = None):
    def register(fn):
        CHUNKERS[name] = fn
        if modality and strategy:
            pair = (modality, strategy)
            if pair in _CHUNKER_MAP:
                raise ValueError(f"duplicate chunker for pair {pair}: {_CHUNKER_MAP[pair]!r} and {name!r}")
            _CHUNKER_MAP[pair] = name
        return fn
    return register


def build_chunker(spec, embedder=None):
    fn = CHUNKERS[spec.name]
    params = dict(spec.params)
    if "embedder" in inspect.signature(fn).parameters:
        if embedder is None:
            raise ValueError(f"chunker {spec.name} requires an embedder, but none was provided")
        return fn(embedder=embedder, **params)
    return fn(**params)


def chunker_name(modality: str, strategy: str) -> str:
    """Name of the chunker registered for a (modality, strategy) pair."""
    try:
        return _CHUNKER_MAP[(modality, strategy)]
    except KeyError:
        raise NotImplementedError(f"no chunker registered for {modality}/{strategy}") from None


def chunker_catalog() -> list[tuple[str, str, str]]:
    """(name, modality, strategy) for every existing chunker."""
    return sorted((name, m, s) for (m, s), name in _CHUNKER_MAP.items())
