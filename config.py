import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.json"
_REQUIRED = ("chunker", "embedder", "store", "retriever")


@dataclass
class RagComponent:
    name: str
    params: dict = field(default_factory=dict)


def _component(section, spec):
    unknown = set(spec) - {"name", "params"}
    if unknown:
        raise ValueError(f"'{section}' has unknown key(s) {sorted(unknown)}; "
                         f"expected only 'name' and 'params'")
    return RagComponent(**spec)


@dataclass
class RagConfig:
    chunker: RagComponent
    embedder: RagComponent
    store: RagComponent
    retriever: RagComponent
    selection: RagComponent | None = None  # optional: without it, sources are the search top-k
    reranker: RagComponent | None = None  # optional
    text_extractor: RagComponent | None = None  # optional
    generator: RagComponent | None = None  # optional

    @classmethod
    def from_dict(cls, d):
        missing = [k for k in _REQUIRED if k not in d]
        if missing:
            raise ValueError(
                f"pipeline config is missing required section(s): {', '.join(missing)} "
                f"(expected: {', '.join(_REQUIRED)})."
            )
        components = {k: _component(k, d[k])
                      for k in (*_REQUIRED, "selection", "reranker", "text_extractor", "generator")
                      if k in d}
        return cls(**components)

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"no pipeline config found at {path}. Copy the blueprint and edit it:\n"
                f"    cp config.template.json {path.name}\n"
                "Every component name and its params are listed in the registries under "
                "src/rag/; the Streamlit UI can build the file for you."
            )
        return cls.from_dict(_apply_env(json.loads(path.read_text())))


# Containers get the store from the environment: the same image has to reach a store
# that lives somewhere different on every deployment, and rebuilding for a hostname
# is not a deployment step.
_ENV_OVERRIDES = {
    "RAG_STORE_HOST": ("store", "host"),
    "RAG_STORE_COLLECTION": ("store", "collection"),
}


def _apply_env(d):
    for var, (section, key) in _ENV_OVERRIDES.items():
        value = os.environ.get(var)
        if value and section in d:
            d[section].setdefault("params", {})[key] = value
    return d
