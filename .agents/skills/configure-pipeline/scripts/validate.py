"""Offline check of a pipeline config: sections, component names and param names.

Builds nothing, so it needs no store, no Ollama and no keys. Run from the repo root:
    uv run python .agents/skills/configure-pipeline/scripts/validate.py [config.json]
"""

import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from config import RagConfig  # noqa: E402
from src.rag.chunking.registry import CHUNKERS  # noqa: E402
from src.rag.embedding import EMBEDDERS  # noqa: E402
from src.rag.generation import GENERATORS  # noqa: E402
from src.rag.reranking import RERANKERS  # noqa: E402
from src.rag.text_extraction import TEXT_EXTRACTORS  # noqa: E402
from src.rag.vector_store import STORES  # noqa: E402

import src.rag.chunking  # noqa: E402,F401  registers the chunkers

REGISTRIES = {
    "chunker": CHUNKERS,
    "embedder": EMBEDDERS,
    "store": STORES,
    "text_extractor": TEXT_EXTRACTORS,
    "generator": GENERATORS,
    # reranker entries are (factory, judges_media)
    "reranker": {k: v[0] for k, v in RERANKERS.items()},
}
# Read by build_pipeline itself, not by a factory.
PIPELINE_PARAMS = {
    "retriever": {"k", "fusion", "vector_weights"},
    "selection": {"fixed_k", "min_k", "g", "max_per_source", "dedupe_spans"},
}
# Injected by build_pipeline, never written in the config.
INJECTED = {"chunker": {"embedder"}, "store": {"dim"}}


def check_params(where, factory, params, errors):
    sig = inspect.signature(factory)
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return  # forwards extras to a chat client
    injected = INJECTED.get(where.split(".")[0], set())
    unknown = set(params) - (set(sig.parameters) - injected)
    if unknown:
        errors.append(f"{where}: unknown param(s) {sorted(unknown)}")


def main(path):
    raw = json.loads(Path(path).read_text())
    cfg = RagConfig.from_dict(raw)  # raises on missing or malformed sections
    errors = []
    for section, registry in REGISTRIES.items():
        spec = getattr(cfg, section)
        if spec is None:
            continue
        if spec.name not in registry:
            errors.append(f"{section}: unknown name {spec.name!r}; have {sorted(registry)}")
            continue
        check_params(section, registry[spec.name], spec.params, errors)
    for section, allowed in PIPELINE_PARAMS.items():
        spec = getattr(cfg, section)
        if spec and (unknown := set(spec.params) - allowed):
            errors.append(f"{section}: unknown param(s) {sorted(unknown)}")
    if cfg.selection and cfg.selection.name not in ("fixed", "gradient"):
        errors.append("selection: name must be 'fixed' or 'gradient'")

    # The router's per-cell params and the extractor router's specs aren't covered above.
    if cfg.chunker.name == "multimodal":
        from src.rag.chunking.registry import chunker_name
        for cell, params in cfg.chunker.params.get("methods", {}).items():
            modality, _, strategy = cell.partition(".")
            try:
                check_params(f"chunker.methods.{cell}",
                             CHUNKERS[chunker_name(modality, strategy)], params, errors)
            except (NotImplementedError, KeyError):
                # Unregistered means "don't chunk", so these params would be silently dead.
                errors.append(f"chunker.methods: {cell!r} has no chunker, drop it")
    if cfg.text_extractor and cfg.text_extractor.name == "multimodal":
        for modality, spec in cfg.text_extractor.params.get("methods", {}).items():
            name = spec.get("name")
            if name not in TEXT_EXTRACTORS:
                errors.append(f"text_extractor.methods.{modality}: unknown name {name!r}")
            else:
                check_params(f"text_extractor.methods.{modality}",
                             TEXT_EXTRACTORS[name], spec.get("params", {}), errors)

    vector_names = cfg.store.params.get("vector_names")
    if cfg.embedder.params.get("audio_track") and vector_names != ["content", "audio"]:
        errors.append('embedder.audio_track needs store.vector_names ["content", "audio"]')

    for e in errors:
        print(f"ERROR {e}")
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "config.json"))
