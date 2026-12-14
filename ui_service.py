"""
Framework-agnostic functions that turn UI selections into a RagConfig and drive the
pipeline (chunk / index / query), with app.py as a thin presentation layer over them.
Nothing here writes to config.json, the built config lives only in session.
"""

import json
from dataclasses import replace
from types import SimpleNamespace

from config import RagComponent, RagConfig
from loaders import load, save_upload
from src.rag.chunking import build_chunker
from src.rag.embedding import build_embedder
from src.rag.indexing import extract_and_chunk, run_index
from src.rag.pipeline import build_pipeline
from src.rag.querying import generate_answer, query_media, run_reranking, run_retrieval
from src.rag.text_extraction import build_text_extractor

# ---------------------------------------------------------------------------
# Config search space, single source of truth for the UI widgets. Mirrors the
# component registries in src/rag/ and the retriever params build_pipeline reads.
# Each param spec: {type, default, bounds/choices, optional "widget"/"help"}.
# The cloud components need their provider API key in the environment and the `cloud`
# extra installed; only the key-free local ones work out of the box.
# ---------------------------------------------------------------------------
COMPONENT_OPTIONS = {
    "chunker": {
        "text_recursive": {
            "label": "Recursive character",
            "params": {
                "chunk_size": {"type": "int", "default": 50, "min": 20, "max": 4000,
                               "step": 10,
                               "help": "Target characters per chunk."},
                "chunk_overlap": {"type": "int", "default": 0, "min": 0, "max": 1000,
                                  "step": 5, "help": "Characters shared between adjacent chunks."},
            },
        },
        "code_ast": {
            "label": "Code (AST)",
            "params": {
                "max_chars": {"type": "int", "default": 500, "min": 50, "max": 8000,
                              "step": 100,
                              "help": "Non-whitespace characters per chunk."},
                "context_header": {"type": "bool", "default": True,
                                   "help": "Prepend path and scope so the embedder sees "
                                           "the enclosing names."},
            },
        },
        "text_semantic": {
            "label": "Semantic (embedding-based)",
            "params": {
                "breakpoint_threshold_type": {"type": "choice", "default": "percentile",
                                              "choices": ["percentile", "standard_deviation",
                                                          "interquartile", "gradient"],
                                              "help": "How sentence-similarity breakpoints are chosen."},
                "breakpoint_threshold_amount": {"type": "float_optional", "default": None,
                                                "min": 0.0, "max": 100.0, "step": 1.0,
                                                "on_default": 95.0,
                                                "help": "Threshold value; leave off for the splitter default."},
                "buffer_size": {"type": "int", "default": 1, "min": 1, "max": 10, "step": 1,
                                "help": "Neighbour sentences combined per embedding."},
                "max_chars": {"type": "int", "default": 500, "min": 50, "max": 8000,
                              "step": 100,
                              "help": "Hard cap per chunk; longer semantic chunks are re-split."},
            },
        },
        "passthrough": {
            "label": "No chunking",
            "params": {},
        },
        "multimodal": {
            "label": "Multimodal (per modality)",
            "params": {
                "text_chunk_size": {"type": "int", "default": 500, "min": 20, "max": 4000,
                                    "step": 10, "help": "Text: characters per chunk."},
                "text_chunk_overlap": {"type": "int", "default": 0, "min": 0, "max": 1000,
                                       "step": 5, "help": "Text: characters shared between chunks."},
                "code_max_chars": {"type": "int", "default": 500, "min": 50, "max": 8000,
                                   "step": 100, "help": "Code: non-whitespace characters per chunk."},
                "audio_window_s": {"type": "float", "default": 30.0, "min": 10.0, "max": 120.0,
                                   "step": 5.0, "help": "Audio: seconds per window."},
                "video_window_s": {"type": "float", "default": 8.0, "min": 2.0, "max": 60.0,
                                   "step": 1.0, "help": "Video: seconds per window."},
            },
        },
    },
    "embedder": {
        "sentence_transformer": {
            "label": "SentenceTransformer (local)",
            "params": {
                "model": {"type": "text", "default": "sentence-transformers/all-MiniLM-L6-v2",
                          "help": "HF SentenceTransformer model id. A CLIP-family id "
                                  "(e.g. sentence-transformers/clip-ViT-B-32, dim 512) also "
                                  "embeds images into the same space."},
                "dim": {"type": "int", "default": 384, "min": 1, "max": 8192, "step": 1,
                        "help": "Output dimension of the model (e.g. 384 for MiniLM-L6, 2048 for nemotron)."},
                "trust_remote_code": {"type": "bool", "default": False,
                                      "help": "Run the model's shipped custom code (needed for e.g. nvidia/llama-nemotron-embed-1b-v2)."},
            },
        },
        "ollama": {
            "label": "Ollama (local)",
            "params": {
                "model": {"type": "text", "default": "qwen3-embedding:0.6b",
                          "help": "Ollama embedding model tag (must be pulled locally)."},
                "dim": {"type": "int", "default": 1024, "min": 1, "max": 8192, "step": 1,
                        "help": "Embedding dimension — must match the model and the collection."},
            },
        },
        "gemini_multimodal": {
            "label": "Gemini multimodal (Vertex)",
            "params": {
                "model": {"type": "text", "default": "gemini-embedding-2",
                          "help": "Embeds text, images, audio and video in one space."},
                "dim": {"type": "int", "default": 3072, "min": 1, "max": 3072, "step": 1,
                        "help": "Output dimensionality."},
                "project": {"type": "text", "default": "",
                            "help": "GCP project; auth via GOOGLE_APPLICATION_CREDENTIALS."},
                "location": {"type": "text", "default": "global", "help": "Vertex location."},
            },
        },
        "gemini": {
            "label": "Gemini (cloud)",
            "params": {
                "model": {"type": "text", "default": "gemini-embedding-001",
                          "help": "Google embedding model. Needs GOOGLE_API_KEY."},
                "dim": {"type": "int", "default": 3072, "min": 1, "max": 3072, "step": 1,
                        "help": "Output dimensionality requested from the API (Matryoshka)."},
            },
        },
    },
    # One entry per media group; the UI lets each group extract text or embed directly.
    "text_extractor": {
        "image_to_text": {
            "label": "Images & PDFs",
            "params": {
                "ocr_lang": {"type": "text", "default": "eng",
                             "help": "Tesseract language code(s), e.g. 'eng' or 'eng+deu'."},
                "caption_provider": {"type": "choice", "default": "none",
                                     "choices": ["none", "gemini", "ollama"],
                                     "help": "Also describe the image with this model."},
                "caption_model": {"type": "text", "default": "gemini-2.5-flash",
                                  "help": "Captioning model, if a provider is set."},
                "max_chars": {"type": "int", "default": 500, "min": 50, "max": 4000,
                              "step": 50, "help": "Characters per piece, caption included."},
            },
        },
        "av_to_text": {
            "label": "Audio & video",
            "params": {
                "model": {"type": "choice", "default": "base",
                          "choices": ["tiny", "base", "small", "medium", "large-v3"],
                          "help": "Whisper model size."},
                "caption_provider": {"type": "choice", "default": "none",
                                     "choices": ["none", "gemini", "ollama"],
                                     "help": "Also describe each window (sound, or what is "
                                             "on screen) with this model."},
                "caption_model": {"type": "text", "default": "gemini-2.5-flash",
                                  "help": "Captioning model, if a provider is set."},
                "max_chars": {"type": "int", "default": 500, "min": 100, "max": 4000,
                              "step": 50, "help": "Characters per window, caption included."},
            },
        },
    },
    "store": {
        "actian_ai_db": {
            "label": "Actian VectorAI DB",
            "params": {
                "host": {"type": "text", "default": "localhost:6674",
                         "help": "host:port of the VectorAI DB."},
                "collection": {"type": "text", "default": "rag_demo_collection",
                               "help": "Collection name to index into / query from."},
                "distance": {"type": "choice", "default": "cosine",
                             "choices": ["cosine", "euclid", "dot"],
                             "help": "Vector similarity metric."},
            },
        },
    },
    "reranker": {
        "cross_encoder": {
            "label": "Cross-encoder",
            "params": {
                "model": {"type": "text", "default": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                          "help": "sentence-transformers CrossEncoder model id."},
                "trust_remote_code": {"type": "bool", "default": False,
                                      "help": "Run the model's shipped custom code (needed for e.g. nvidia/llama-nemotron-rerank-1b-v2)."},
                "max_length": {"type": "int_optional", "default": None, "on_default": 512, "step": 128,
                               "help": "Max tokens per (query, chunk) pair; longer input is truncated. "
                                       "Off = model default (512 for ms-marco, 8192 for nemotron)."},
            },
        },
        "llm": {
            "label": "LLM judge (cloud)",
            "params": {
                "provider": {"type": "choice", "default": "gemini",
                             "choices": ["gemini", "ollama"],
                             "help": "Chat model that scores the candidates, one call per query."},
                "model": {"type": "text", "default": "gemini-2.5-flash",
                          "help": "Model id for the chosen provider."},
                "max_chars": {"type": "int", "default": 500, "min": 50, "max": 8000,
                              "step": 100,
                              "help": "Characters of each chunk shown to the judge."},
            },
        },
    },
    "retriever": {
        "similarity": {
            "label": "Similarity",
            "params": {
                "k": {"type": "int", "default": 10, "min": 1, "max": 100, "step": 1,
                      "widget": "slider", "help": "Chunks retrieved before reranking."},
            },
        },
    },
    "generator": {
        "gemini": {
            "label": "Gemini (cloud)",
            "params": {
                "model": {"type": "text", "default": "gemini-2.5-flash",
                          "help": "Gemini chat model. Needs GOOGLE_API_KEY."},
                "temperature": {"type": "float", "default": 0.2, "min": 0.0, "max": 1.0,
                                "step": 0.1, "help": "Sampling temperature."},
            },
        },
        "ollama": {
            "label": "Ollama (local)",
            "params": {
                "model": {"type": "text", "default": "llama3.2",
                          "help": "Ollama chat model tag (must be pulled locally)."},
                "temperature": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0,
                                "step": 0.1, "help": "Sampling temperature."},
            },
        },
    },
    # The cut over whichever ranked list the pipeline ends with — reranked if a reranker
    # is on, raw retrieval order if not. `max_from: k` caps it at what retrieval returns.
    "selection": {
        "fixed": {
            "label": "Fixed top-k",
            "params": {
                "fixed_k": {"type": "int", "default": 5, "min": 1, "max": 100, "step": 1,
                            "widget": "slider", "max_from": "k",
                            "help": "Exact number of chunks kept. Capped at k."},
            },
        },
        "gradient": {
            "label": "Gradient (dynamic)",
            "params": {
                "min_k": {"type": "int", "default": 5, "min": 1, "max": 100, "step": 1,
                          "widget": "slider", "max_from": "k",
                          "help": "Minimum kept before extending. Capped at k."},
                "g": {"type": "float", "default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05,
                      "help": "Keep extending while the next score stays above g x baseline."},
            },
        },
    },
}

_SECTIONS = ("chunker", "embedder", "store", "retriever", "selection", "reranker",
             "generator")


_MEDIA_GROUPS = {"image_to_text": ("image", "pdf"), "av_to_text": ("audio", "video")}
# UI param -> (router method, chunker param) for the multimodal chunker.
_ROUTER_PARAMS = {"text_chunk_size": ("text.fast", "chunk_size"),
                  "text_chunk_overlap": ("text.fast", "chunk_overlap"),
                  "code_max_chars": ("code.fast", "max_chars"),
                  "audio_window_s": ("audio.fast", "window_s"),
                  "video_window_s": ("video.fast", "window_s")}


def default_selections():
    """Seed the UI selections from config.json, falling back to registry defaults."""
    try:
        cfg = RagConfig.load()
    except Exception:
        return {**{s: _registry_default(s) for s in _SECTIONS},
                "text_extractor": _extractor_selection(None)}
    out = {}
    for section in _SECTIONS:
        comp = getattr(cfg, section)
        if comp is not None and comp.name in COMPONENT_OPTIONS[section]:
            out[section] = {"name": comp.name, "params": dict(comp.params)}
        else:
            out[section] = _registry_default(section)
    if cfg.chunker.name == "multimodal":
        methods = cfg.chunker.params.get("methods", {})
        out["chunker"]["params"] = {
            ui: methods[m][p] for ui, (m, p) in _ROUTER_PARAMS.items() if p in methods.get(m, {})}
    out["reranker"]["enabled"] = cfg.reranker is not None
    out["text_extractor"] = _extractor_selection(cfg.text_extractor)
    return out


def _registry_default(section):
    name = next(iter(COMPONENT_OPTIONS[section]))
    params = {p: spec["default"] for p, spec in COMPONENT_OPTIONS[section][name]["params"].items()}
    return {"name": name, "params": params}


def _extractor_selection(component):
    """{extractor name: params, or None to embed that media directly} from config.json."""
    if component is None:
        return dict.fromkeys(_MEDIA_GROUPS)
    if component.name in _MEDIA_GROUPS:
        return {name: dict(component.params) if name == component.name else None
                for name in _MEDIA_GROUPS}
    methods = component.params.get("methods", {})
    return {name: next((dict(methods[m]["params"]) for m in modalities
                        if methods.get(m, {}).get("name") == name), None)
            for name, modalities in _MEDIA_GROUPS.items()}


def extractor_config(selection):
    """The UI's per-group choice as a config.json text_extractor, None if all direct."""
    methods = {}
    for name, params in (selection or {}).items():
        if params is None:
            continue
        params = {k: v for k, v in params.items() if v not in ("", None)}
        if params.get("caption_provider") == "none":
            params.pop("caption_provider")
            params.pop("caption_model", None)
        methods |= {m: {"name": name, "params": params} for m in _MEDIA_GROUPS[name]}
    return {"name": "multimodal", "params": {"methods": methods}} if methods else None


def _chunker_config(sel):
    if sel["name"] != "multimodal":
        return {"name": sel["name"], "params": dict(sel["params"])}
    methods = {}
    for ui, value in sel["params"].items():
        method, param = _ROUTER_PARAMS[ui]
        methods.setdefault(method, {})[param] = value
    return {"name": "multimodal", "params": {"strategy": "fast", "methods": methods}}


def config_dict(selections):
    """Selections in config.json form: drops UI-only keys and a disabled reranker, and
    compiles the multimodal chunker and the per-group extractor choice."""
    d = {}
    for section, sel in selections.items():
        if section == "text_extractor":
            if (te := extractor_config(sel)) is not None:
                d[section] = te
        elif section == "chunker":
            d[section] = _chunker_config(sel)
        elif sel is not None:
            d[section] = {"name": sel["name"], "params": dict(sel["params"])}
    # The selection cut belongs to reranking: with it off, sources are the search top-k.
    if not (selections.get("reranker") or {}).get("enabled", True):
        d.pop("reranker", None)
        d.pop("selection", None)
    return d


def config_from_selections(selections):
    return RagConfig.from_dict(config_dict(selections))


def config_signature(selections):
    """Stable key for a selections dict, to cache what is built from it."""
    return json.dumps(selections, sort_keys=True, default=str)


def make_pipeline(config):
    return build_pipeline(config)


def make_embedder(spec):
    return build_embedder(RagComponent(spec["name"], dict(spec["params"])))



_TEXT_EXTS = ("txt", "md", "csv", "log", "html")
_CODE_EXTS = ("py", "js", "jsx", "ts", "tsx", "go", "rs", "java", "kt", "swift", "rb",
              "c", "h", "cc", "cpp", "cs", "scala", "php", "sh", "sql", "yaml", "yml",
              "toml", "json", "tf", "proto")
_IMAGE_EXTS = ("png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp")
_AV_EXTS = ("mp3", "wav", "m4a", "flac", "ogg", "mp4", "mov", "webm", "mkv", "m4v")
UPLOAD_TYPES = list(_TEXT_EXTS + _CODE_EXTS + _IMAGE_EXTS + ("pdf",) + _AV_EXTS)


def documents_from_uploads(files):
    """(documents, skipped): uploads stored by content hash and loaded like any file."""
    documents, skipped = [], []
    for f in files:
        path = save_upload(f.getvalue(), f.name)
        documents += load(path, on_skip=lambda p, reason: skipped.append(f"{p.name}: {reason}"))
    return documents, skipped


def question_media(files):
    """Files attached to a question, as embedder/chat inputs."""
    return query_media([save_upload(f.getvalue(), f.name) for f in files])


def has_media(documents):
    return any(d.metadata.get("modality", "text") not in ("text", "code") for d in documents)


def needs_extraction(spec, documents):
    """True if some document's modality is one the extractor turns into text (media set
    to be embedded directly doesn't count)."""
    if spec is None:
        return False
    covered = set(spec["params"]["methods"])
    return any(d.metadata.get("modality") in covered for d in documents)


def extract_documents(spec, documents):
    """Runs the configured text extractor once. Returns (by_file, rows, failed): its output
    grouped by source file (indexing and the chunk preview reuse it), preview rows, and
    the media files that produced no text."""
    extract = build_text_extractor(RagComponent(spec["name"], dict(spec["params"])))
    by_file = {}
    for d in extract(list(documents)):
        by_file.setdefault(d.metadata.get("context_id"), []).append(d)
    media = {d.metadata.get("context_id"): d.metadata.get("title")
             for d in documents if d.metadata.get("modality") not in ("text", "code")}
    failed = [title for cid, title in media.items()
              if not any(d.metadata.get("modality") == "text" for d in by_file.get(cid, []))]
    rows = [{"source": d.metadata.get("title"),
             "from": d.metadata.get("source_modality", d.metadata.get("modality")),
             "where": _where(d.metadata), "chars": len(d.page_content), "text": d.page_content}
            for docs in by_file.values() for d in docs if d.metadata.get("modality") == "text"]
    return by_file, rows, failed


def _where(meta):
    if meta.get("start_s") is not None:
        return f"{meta['start_s']:.0f}-{meta.get('end_s') or 0:.0f}s"
    return f"p.{meta['page']}" if meta.get("page") else ""


def _replay(by_file):
    """An extractor that hands back stored output instead of extracting again."""
    def extract(documents):
        files = dict.fromkeys(d.metadata.get("context_id") for d in documents)
        return [d for cid in files for d in by_file.get(cid, [])]
    return extract


def preview_chunks(config, documents, embedder, by_file=None):
    """(rows, stats) for the chunks indexing would store, without embedding them."""
    pipeline = SimpleNamespace(chunker=build_chunker(config.chunker, embedder),
                               text_extractor=_replay(by_file) if by_file is not None else None,
                               embedder_id="", text_extractor_id=None)
    chunks = extract_and_chunk(list(documents), pipeline, set())
    lengths = [len(c.page_content) for c in chunks]
    stats = {
        "num_docs": len(documents),
        "num_chunks": len(chunks),
        "chunk_chars_min": min(lengths, default=0),
        "chunk_chars_mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "chunk_chars_max": max(lengths, default=0),
    }
    rows = [{"chunk_id": c.metadata.get("chunk_id"), "source": c.metadata.get("title"),
             "chars": len(c.page_content),
             # A media chunk embedded directly has no text; say what it is instead.
             "content": c.page_content or f"[{c.metadata.get('title')} {_where(c.metadata)}]".replace(" ]", "]")}
            for c in chunks]
    return rows, stats


def run_indexing(pipeline, documents, recreate=False, by_file=None):
    """Indexes `documents`; with `by_file` (from extract_documents) the extraction already
    shown in the UI is reused instead of run again."""
    if by_file is not None:
        pipeline = replace(pipeline, text_extractor=_replay(by_file))
    _chunks, index_stats = run_index(pipeline, documents, recreate=recreate)
    return index_stats


def run_search(pipeline, question, media=()):
    return run_retrieval(pipeline, question, media=media)


def run_rerank(pipeline, question, retrieved, media=()):
    return run_reranking(pipeline, question, retrieved, media=media)


def run_answer(pipeline, question, sources, media=()):
    """None when nothing was selected to answer from."""
    if not sources:
        return None
    return generate_answer(pipeline, question, sources, media=media)
