from dataclasses import dataclass
from typing import Callable

from .chunking import build_chunker
from .embedding import build_embedder
from .generation import build_generator
from .reranking import build_reranker
from .text_extraction import build_text_extractor
from .vector_store import Store, build_store


@dataclass
class Pipeline:
    chunker: Callable
    embedder: Callable
    store: Store
    reranker: Callable | None
    k: int
    selection: str | None     # 'fixed' or 'gradient'; None keeps the search top-k as is
    fixed_k: int | None       # fixed only
    min_k: int | None         # gradient only: floor before extending
    g: float | None           # gradient only: score-drop threshold
    max_per_source: int | None  # cap chunks kept from any one document
    dedupe_spans: bool          # keep one candidate per (recording, span) before the cut
    vector_names: list | None       # named-vector collection (multi-vector embedder only)
    vector_weights: dict | None     # fixed per-vector-name fusion weight, same keys
    fusion: str                     # 'weighted' (normalized sum) or 'max' across names
    dim: int
    text_extractor: Callable | None
    embedder_id: str
    text_extractor_id: str | None
    # Optional answering stage: absent unless config.json carries a 'generator' section.
    generator: Callable | None = None
    generator_id: str | None = None


def _component_id(spec):
    if spec is None:
        return None
    parts = [spec.name, spec.params.get("model")]
    return ":".join(str(x) for x in parts if x)


def _require(params, key, section):
    try:
        return params[key]
    except KeyError:
        raise ValueError(f"'{section}' config is missing required param '{key}'") from None


def build_pipeline(config):
    embedder = build_embedder(config.embedder)
    chunker = build_chunker(config.chunker, embedder)
    dim = _require(config.embedder.params, "dim", "embedder")
    vector_names = config.store.params.get("vector_names")
    vector_weights = config.retriever.params.get("vector_weights")
    if vector_names and vector_weights and set(vector_weights) != set(vector_names):
        raise ValueError("'retriever.vector_weights' keys must match 'store.vector_names'")
    fusion = config.retriever.params.get("fusion", "weighted")
    if fusion not in ("weighted", "max"):
        raise ValueError(f"'retriever.fusion' must be 'weighted' or 'max', got {fusion!r}")
    store = build_store(config.store, dim)
    reranker = build_reranker(config.reranker) if config.reranker else None
    text_extractor = build_text_extractor(config.text_extractor) if config.text_extractor else None
    generator = build_generator(config.generator) if config.generator else None
    k = _require(config.retriever.params, "k", "retriever")
    selection = config.selection.name if config.selection else None
    sp = config.selection.params if config.selection else {}
    # Applies to either strategy, unlike the rest of this section.
    max_per_source = sp.get("max_per_source")
    if selection is None:
        fixed_k = min_k = g = None
    elif selection == "fixed":
        fixed_k = _require(sp, "fixed_k", "selection")
        min_k = None
        g = None
    elif selection == "gradient":
        fixed_k = None
        min_k = _require(sp, "min_k", "selection")
        g = _require(sp, "g", "selection")
    else:
        raise ValueError(f"'selection' name must be 'fixed' or 'gradient', got {selection!r}")
    return Pipeline(
        chunker=chunker,
        embedder=embedder,
        store=store,
        reranker=reranker,
        k=k,
        selection=selection,
        fixed_k=fixed_k,
        min_k=min_k,
        g=g,
        max_per_source=max_per_source,
        dedupe_spans=bool(sp.get("dedupe_spans", False)),
        vector_names=vector_names,
        vector_weights=vector_weights,
        fusion=fusion,
        dim=dim,
        text_extractor=text_extractor,
        generator=generator,
        # dim is part of the identity: it doubles as truncate_dim, so it changes the vectors.
        embedder_id=f"{config.embedder.name}:{config.embedder.params.get('model')}:{dim}",
        text_extractor_id=_component_id(config.text_extractor),
        generator_id=_component_id(config.generator),
    )
