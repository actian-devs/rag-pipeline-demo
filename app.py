"""Streamlit demo UI for the RAG pipeline — a workflow-diagram "studio" view.

Run with:  uv run streamlit run app.py

    Indexing:  Documents → Chunking → Embedding → Vector Store
    Querying:  Question → Query Embedding → Search → Reranking → LLM → Answer

Each stage is a card: clicking runs its action, the gear opens a settings pop-up,
and the → connectors reveal the data flowing across a step. Presentation only —
pipeline logic lives in ui_service; nothing writes to config.json.
"""

from dotenv import load_dotenv
load_dotenv()

import os
# Force LangSmith tracing off before importing langchain: .env may enable it, which
# would export every question + retrieved chunk to an external SaaS. The only
# intended external call is the opt-in Gemini answer.
for _var in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
             "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[_var] = "false"

import json
import re
import time
from pathlib import Path

import streamlit as st

import ui_service
from src.rag.generation import missing_api_key
from src.rag.observability import is_enabled, set_enabled
from src.rag.querying import clock

st.set_page_config(page_title="RAG Playground", layout="wide")


# Cache the built pipeline by config signature — building loads models and connects
# to the store, so reuse it across reruns.
@st.cache_resource(show_spinner="Building pipeline…")
def get_pipeline(signature, _config):
    return ui_service.make_pipeline(_config)


@st.cache_resource(show_spinner="Loading embedder…")
def get_embedder(signature, _spec):
    return ui_service.make_embedder(_spec)


# ---------------------------------------------------------------------------
# Look & feel
# ---------------------------------------------------------------------------

# Stage cards: title, Material Symbols icon, config section, and short description.
TITLES = {
    "idx-docs": "Documents", "idx-ocr": "Text Extraction", "idx-chunk": "Chunking",
    "idx-embed": "Embedding", "idx-store": "Vector Store", "qry-q": "Question",
    "qry-embed": "Query Embedding", "qry-retr": "Search Vector Store",
    "qry-rank": "Reranking", "qry-llm": "LLM Generation", "qry-out": "Final Answer",
}
ICONS = {
    "idx-docs": "folder_open", "idx-ocr": "document_scanner", "idx-chunk": "content_cut",
    "idx-embed": "hub", "idx-store": "database", "qry-q": "quiz", "qry-embed": "hub",
    "qry-retr": "search", "qry-rank": "filter_alt", "qry-llm": "smart_toy",
    "qry-out": "description",
}
BOX_SECTION = {  # cards whose pop-up edits a config section
    "idx-ocr": "text_extractor", "idx-chunk": "chunker", "idx-embed": "embedder", "idx-store": "store",
    "qry-embed": "embedder", "qry-retr": "retriever", "qry-rank": "reranker",
    "qry-llm": "llm",
}
DESCRIPTIONS = {  # a short (2–3 word) description of what each stage does
    "idx-docs": "Upload documents", "idx-ocr": "Media → text or direct",
    "idx-chunk": "Split into chunks",
    "idx-embed": "Embed chunks", "idx-store": "Store vectors",
    "qry-q": "Ask a question", "qry-embed": "Embed question",
    "qry-retr": "Find similar chunks", "qry-rank": "Reorder by relevance",
    "qry-llm": "Generate answer", "qry-out": "Show answer",
}

_BASE_CSS = """
<style>
/* tinted workflow sections */
.st-key-sec-index { background:#f8fafc; border:1px solid #e6eaef; border-radius:16px; padding:1.1rem 1.2rem .8rem; }
.st-key-sec-query { background:#ecfdf5; border:1px solid #d1fae5; border-radius:16px; padding:1.1rem 1.2rem .8rem; }

/* each stage card IS a full-width button styled as a node: icon over title + status */
[class*="st-key-card-"] button {
    min-height:150px !important; width:100%;
    display:flex !important; flex-direction:column; align-items:center; justify-content:center;
    gap:.4rem; text-align:center; white-space:normal !important; line-height:1.25;
    border:1px solid #e6eaef !important; border-radius:14px !important;
    background:#ffffff !important; box-shadow:none !important; color:#0f172a !important;
}
[class*="st-key-card-"] button:hover,
[class*="st-key-card-"] button:focus:not(:active) { border-color:#60a5fa !important; color:#0f172a !important; }
[class*="st-key-card-"] [data-testid="stIconMaterial"] { font-size:2.2rem !important; height:auto; width:auto; color:#0f766e; }
[class*="st-key-card-"] button p { margin:0 !important; }

/* action card (e.g. Chunking): bordered container holds a borderless body button
   (runs the action) + a small config gear (opens the settings pop-up) */
[class*="st-key-body-"] button {
    min-height:118px !important; width:100%;
    display:flex !important; flex-direction:column; align-items:center; justify-content:center;
    gap:.4rem; text-align:center; white-space:normal !important; line-height:1.25;
    border:none !important; background:transparent !important; box-shadow:none !important; color:#0f172a !important;
}
[class*="st-key-body-"] [data-testid="stIconMaterial"] { font-size:2.2rem !important; height:auto; width:auto; color:#0f766e; }
[class*="st-key-body-"] button p { margin:0 !important; }
/* config-only cards use a disabled body button; keep it looking normal, just inert */
[class*="st-key-body-"] button:disabled { opacity:1 !important; color:#0f172a !important;
    background:transparent !important; border:none !important; cursor:default !important; }
[class*="st-key-body-"] button:disabled [data-testid="stIconMaterial"] { color:#0f766e !important; }
[class*="st-key-cfg-"] button { background:transparent !important; border:none !important;
    box-shadow:none !important; color:#94a3b8 !important; min-height:0 !important; padding:.15rem !important; }
[class*="st-key-cfg-"] button:hover { color:#2563eb !important; }
[class*="st-key-cfg-"] [data-testid="stIconMaterial"] { font-size:1.15rem !important; height:auto; width:auto; }

/* data connector (clickable →) styled as an active blue arrow */
[class*="st-key-arrow-"] button { background:transparent !important; border:none !important;
            box-shadow:none !important; color:#2563eb !important; font-size:1.45rem; padding:0; min-height:0; }

/* widen the intermediate-data pop-ups (→ connectors) so their tables are readable */
[data-testid="stPopoverBody"] { min-width:660px !important; max-width:92vw !important; }
</style>
"""


def _inject_base_css():
    st.markdown(_BASE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Config widgets — driven by ui_service.COMPONENT_OPTIONS, rendered in a pop-up.
# ---------------------------------------------------------------------------

def _param_widget(section, comp, pname, spec, current):
    key = f"{section}.{comp}.{pname}"
    label = pname.replace("_", " ")
    help_ = spec.get("help")
    t = spec["type"]

    # config.json values may fall outside the registry bounds; number_input raises
    # on out-of-range values, so clamp first.
    def _clamp(v):
        lo, hi = spec.get("min"), spec.get("max")
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return v

    if t == "int":
        lo, hi = spec.get("min"), spec.get("max")
        if lo is not None and hi is not None and hi <= lo:
            # Degenerate range (e.g. fixed_k capped at k): show the forced value.
            st.caption(f"{label}: {lo}")
            return lo
        kwargs = dict(min_value=lo, max_value=hi, step=spec.get("step", 1), key=key, help=help_)
        if key not in st.session_state:  # seed once, then let session_state drive
            kwargs["value"] = int(_clamp(int(current)))
        return int(st.number_input(label, **kwargs))
    if t == "float":
        lo, hi = float(spec.get("min", 0.0)), float(spec.get("max", 1.0))
        kwargs = dict(min_value=lo, max_value=hi, step=float(spec.get("step", 0.05)), key=key, help=help_)
        if key not in st.session_state:  # seed once, then let session_state drive
            kwargs["value"] = float(_clamp(float(current)))
        return st.number_input(label, **kwargs)
    if t == "choice":
        choices = spec["choices"]
        idx = choices.index(current) if current in choices else 0
        return st.selectbox(label, choices, index=idx, key=key, help=help_)
    if t == "text":
        return st.text_input(label, value=str(current), key=key, help=help_)
    if t == "bool":
        kwargs = dict(key=key, help=help_)
        if key not in st.session_state:  # seed once, then let session_state drive
            kwargs["value"] = bool(current)
        return bool(st.checkbox(label, **kwargs))
    if t == "float_optional":
        on = st.checkbox(f"set {label}", value=current is not None, key=key + ".on", help=help_)
        if not on:
            return None
        start = float(current) if current is not None else float(spec.get("on_default", 0.0))
        return float(st.number_input(label, value=start, step=float(spec.get("step", 1.0)), key=key))
    if t == "int_optional":
        on = st.checkbox(f"set {label}", value=current is not None, key=key + ".on", help=help_)
        if not on:
            return None
        start = int(current) if current is not None else int(spec.get("on_default", 0))
        return int(st.number_input(label, value=start, step=int(spec.get("step", 1)), key=key))
    raise ValueError(f"unknown param type {t!r}")


def _render_params(section, name, param_names, seed):
    """Render the given params of a component (in order) and return {pname: value}."""
    specs = ui_service.COMPONENT_OPTIONS[section][name]["params"]
    params = {}
    for pname in param_names:
        spec = specs[pname]
        # A param can cap its max at another's value (fixed_k/min_k <= k). Resolve from params
        # rendered here, else the seed (k may be edited on another card), and pull a
        # persisted value down to the cap.
        mf = spec.get("max_from")
        cap = params.get(mf, seed.get(mf)) if mf is not None else None
        if cap is not None:
            spec = {**spec, "max": cap}
            wkey = f"{section}.{name}.{pname}"
            if isinstance(st.session_state.get(wkey), (int, float)) and st.session_state[wkey] > cap:
                st.session_state[wkey] = cap
        params[pname] = _param_widget(section, name, pname, spec, seed.get(pname, spec["default"]))
    return params


def _type_select(section, default_name):
    """Type dropdown when a component has >1 option; otherwise the sole option."""
    comps = ui_service.COMPONENT_OPTIONS[section]
    names = list(comps)
    name = default_name if default_name in names else names[0]
    if len(names) > 1:
        name = st.selectbox("Type", names, index=names.index(name),
                            format_func=lambda n: comps[n].get("label", n), key=f"{section}.name")
    return name


def _render_section_config(section):
    """Render a config section's widgets and write the result back to the single
    source of truth (st.session_state.selections). Shared by every stage pop-up."""
    sels = st.session_state.selections
    if section in ("chunker", "embedder", "store"):
        name = _type_select(section, sels[section]["name"])
        seed = sels[section]["params"] if sels[section]["name"] == name else {}
        pnames = list(ui_service.COMPONENT_OPTIONS[section][name]["params"])
        sels[section] = {"name": name, "params": _render_params(section, name, pnames, seed)}
    elif section == "text_extractor":
        for name, spec in ui_service.COMPONENT_OPTIONS["text_extractor"].items():
            current = sels["text_extractor"].get(name)
            mode = st.radio(f"**{spec['label']}**", ["Extract text", "Embed directly"],
                            index=0 if current is not None else 1, horizontal=True,
                            key=f"text_extractor.{name}.mode")
            sels["text_extractor"][name] = (
                _render_params("text_extractor", name, list(spec["params"]), current or {})
                if mode == "Extract text" else None)
        if None in sels["text_extractor"].values():
            # Direct media needs a model that embeds it and a chunker that keeps it whole.
            if sels["embedder"]["name"] not in ("gemini_multimodal", "sentence_transformer"):
                st.warning("Embedding media directly needs a multimodal embedder: "
                           "gemini_multimodal, or a CLIP-family sentence_transformer for images.")
            if sels["chunker"]["name"] not in ("multimodal", "passthrough"):
                st.warning("Embedding media directly needs the **Multimodal** chunker (or "
                           "**No chunking**); text chunkers drop media.")
    elif section == "retriever":
        sels["retriever"] = {"name": "similarity",
                             "params": _render_params("retriever", "similarity", ["k"],
                                                      sels["retriever"]["params"])}
    elif section == "reranker":
        # Off: no reranker and no selection cut, so the search top-k goes to the LLM.
        enabled = st.checkbox("Enable reranking", value=sels["reranker"].get("enabled", True),
                              key="rerank_enabled",
                              help="Off = the Search Vector Store top-k is used as is.")
        if not enabled:  # keep the settings for when it's switched back on
            sels["reranker"] = {**sels["reranker"], "enabled": False}
            return
        st.markdown("**Reranker**")
        name = _type_select("reranker", sels["reranker"]["name"])
        pnames = list(ui_service.COMPONENT_OPTIONS["reranker"][name]["params"])
        seed = sels["reranker"]["params"] if sels["reranker"]["name"] == name else {}
        sels["reranker"] = {"name": name, "params": _render_params("reranker", name, pnames, seed),
                            "enabled": True}
        st.markdown("**Selection** — how many of the reranked chunks are kept")
        sel_name = _type_select("selection", sels["selection"]["name"])
        sel_seed = sels["selection"]["params"] if sels["selection"]["name"] == sel_name else {}
        # fixed_k/min_k cap at k, which is edited on the retriever card.
        sel_seed = {**sel_seed, "k": sels["retriever"]["params"]["k"]}
        pnames = list(ui_service.COMPONENT_OPTIONS["selection"][sel_name]["params"])
        sels["selection"] = {"name": sel_name,
                             "params": _render_params("selection", sel_name, pnames, sel_seed)}
    elif section == "llm":
        name = _type_select("generator", sels["generator"]["name"])
        pnames = list(ui_service.COMPONENT_OPTIONS["generator"][name]["params"])
        seed = sels["generator"]["params"] if sels["generator"]["name"] == name else {}
        sels["generator"] = {"name": name, "params": _render_params("generator", name, pnames, seed)}
        st.caption("Clicking the **LLM Generation** card sends the reranked chunk text to "
                   "this model to generate the answer. Every provider but Ollama is an "
                   "external API and needs its key in .env.")


# ---------------------------------------------------------------------------
# Actions (run from inside the stage pop-ups) + their result views
# ---------------------------------------------------------------------------

def _build_config_or_stop(selections, what):
    try:
        return ui_service.config_from_selections(selections)
    except Exception as e:
        st.error(f"Invalid {what} configuration: {e}")
        st.stop()


def _idx_selections():
    """chunker/embedder/store/extractor from the live config; query-side pinned to seed
    defaults so the built/cached pipeline is stable while retrieval is tuned."""
    s = st.session_state.selections
    return {"chunker": s["chunker"], "embedder": s["embedder"], "store": s["store"],
            "text_extractor": s.get("text_extractor"),
            "retriever": st.session_state.defaults["retriever"],
            "selection": st.session_state.defaults["selection"],
            "reranker": st.session_state.defaults["reranker"]}


def _extractor_spec():
    """The configured text_extractor (config.json form), None if all media is embedded directly."""
    return ui_service.extractor_config(st.session_state.selections.get("text_extractor"))


def _extraction():
    """The last extraction, only while it matches the current extractor settings."""
    ex, spec = st.session_state.get("extracted"), _extractor_spec()
    if ex and spec is not None and ex["sig"] == ui_service.config_signature(spec):
        return ex
    return None


def _by_file():
    return (_extraction() or {}).get("by_file")


def _collection_label(store_params):
    return store_params.get("collection") or ", ".join(
        sorted(set((store_params.get("collections") or {}).values()))) or "?"


def _needs_extraction():
    """Some uploaded media is set to be turned into text, and that hasn't run yet."""
    docs = st.session_state.get("documents") or []
    return ui_service.needs_extraction(_extractor_spec(), docs) and not _extraction()


def _ready_docs_or_warn():
    """The docs to chunk/index, or None after warning what's still missing."""
    docs = st.session_state.get("documents")
    if not docs:
        st.warning("Upload documents first — open the **Documents** card.")
        return None
    if _needs_extraction():
        st.warning("This upload has media — run **Text Extraction** first.")
        return None
    return docs


def _chunk_sig(docs):
    csig = ui_service.config_signature(st.session_state.selections["chunker"])
    extracted = len((_extraction() or {}).get("rows", []))
    return f"{csig}|{len(docs)}:{sum(len(d.page_content) for d in docs)}|{extracted}"


def _fresh_preview():
    """The chunk preview, only while it matches the current chunker and documents."""
    prev = st.session_state.get("preview")
    docs = st.session_state.get("documents")
    if not prev or not docs or prev["sig"] != _chunk_sig(docs):
        return None
    return prev


def _do_chunking(docs):
    idx = _idx_selections()
    config = _build_config_or_stop(idx, "indexing")
    try:
        embedder = get_embedder(ui_service.config_signature(idx["embedder"]), idx["embedder"])
        rows, stats = ui_service.preview_chunks(config, docs, embedder, _by_file())
        st.session_state.preview = {"sig": _chunk_sig(docs), "rows": rows, "stats": stats}
    except Exception as e:
        st.session_state.pop("preview", None)
        st.error(f"Chunking failed: {e}")


def _do_index(docs, recreate):
    idx = _idx_selections()
    config = _build_config_or_stop(idx, "indexing")
    coll = _collection_label(idx["store"]["params"])
    st.session_state.pop("index_stats", None)
    try:
        pipeline = get_pipeline(ui_service.config_signature(idx), config)
        stats = ui_service.run_indexing(pipeline, docs, recreate=recreate, by_file=_by_file())
        stats["collection"] = coll
        st.session_state.index_stats = stats
    except Exception as e:
        # The store wraps its cause (ActianVectorAIException.original); show that too.
        cause = getattr(e, "original", None) or e.__cause__
        detail = f"{e}" + (f"  →  {type(cause).__name__}: {cause}" if cause else "")
        st.error(f"Indexing failed: {detail}")
        if not recreate:
            st.info(
                f"`{coll}` is created automatically if it's missing. If it already exists "
                "with a different vector dimension than the current embedder, upserts fail — "
                "open the **Vector Store** config (gear icon), tick **Recreate … on next "
                "index**, then click the card again to rebuild it at the right dimension."
            )


def _current_question():
    """The question to act on: the saved one, else the current input."""
    return (st.session_state.get("question")
            or st.session_state.get("question_input") or "").strip()


def _query_pipeline():
    """Build (cached) the query pipeline for the current selections, or halt with a
    config error (st.stop)."""
    sels = st.session_state.selections
    config = _build_config_or_stop(sels, "query")
    return get_pipeline(ui_service.config_signature(sels), config)


def _run_extraction():
    """Text Extraction card: run the configured extractor once; indexing reuses it."""
    st.session_state.pop("_run", None)
    docs = st.session_state.get("documents")
    if not docs:
        st.warning("Upload documents first — open the **Documents** card.")
        return
    spec = _extractor_spec()
    if not ui_service.needs_extraction(spec, docs):
        st.info("Nothing to extract: the uploaded media is set to be embedded directly.")
        return
    try:
        with st.spinner("Extracting text…"):
            by_file, rows, failed = ui_service.extract_documents(spec, docs)
    except Exception as e:
        st.error(f"Text extraction failed: {e}")
        return
    st.session_state.extracted = {"sig": ui_service.config_signature(spec),
                                  "by_file": by_file, "rows": rows}
    st.session_state.pop("preview", None)  # chunks built from old text are now stale
    if failed:
        st.warning(f"No text from {len(failed)} file(s), left out of the index: "
                   + ", ".join(failed) + ". The server log has the reason.")
    st.caption(f"Done · {len(rows)} text piece(s)")


def _run_chunking():
    st.session_state.pop("_run", None)
    docs = _ready_docs_or_warn()
    if not docs:
        return
    with st.spinner("Chunking…"):
        _do_chunking(docs)
    if prev := st.session_state.get("preview"):
        st.caption(f"Done · {prev['stats']['num_chunks']} chunks")


def _run_indexing():
    st.session_state.pop("_run", None)
    docs = _ready_docs_or_warn()
    if not docs:
        return
    recreate = st.session_state.get("recreate_next", False)
    with st.spinner("Embedding & storing…"):
        _do_index(docs, recreate)
    if recreate and st.session_state.get("index_stats"):
        st.session_state.recreate_next = False  # one rebuild, not one per click
    _index_stats_view()


def _run_retrieval():
    """Search Vector Store card: retrieval only. Resets any prior rerank/answer."""
    st.session_state.pop("_run", None)
    question = _current_question()
    if not question:
        st.warning("Add a question first — open the **Question** card.")
        return
    media = st.session_state.get("question_media", [])
    try:
        with st.spinner("Searching vector store…"):
            pipeline = _query_pipeline()
            t0 = time.perf_counter()
            retrieved = ui_service.run_search(pipeline, question, media)
            ms = round((time.perf_counter() - t0) * 1000)
    except Exception as e:
        st.error(f"Search failed: {e}")
        return
    st.session_state.last_query = {"question": question, "media": media, "retrieved": retrieved,
                                   "sources": None, "answer": None, "ms": ms}
    st.caption(f"Done · {len(retrieved)} chunks retrieved")


def _run_reranking():
    """Reranking card: rerank the retrieved chunks (needs a prior search)."""
    st.session_state.pop("_run", None)
    lq = st.session_state.get("last_query")
    if not lq or not lq.get("retrieved"):
        st.warning("Run **Search Vector Store** first — reranking acts on its results.")
        return
    try:
        with st.spinner("Reranking…"):
            sources = ui_service.run_rerank(_query_pipeline(), lq["question"], lq["retrieved"],
                                             lq.get("media", []))
    except Exception as e:
        st.error(f"Reranking failed: {e}")
        return
    lq["sources"] = sources
    lq["answer"] = None  # selection changed → any prior answer is stale
    st.caption(f"Done · {len(sources)} selected")


def _run_generation():
    """LLM Generation card: answer from the reranked selection, or from the search top-k
    if Reranking wasn't run. Clicking the card is the explicit opt-in to an external LLM."""
    st.session_state.pop("_run", None)
    lq = st.session_state.get("last_query")
    if not lq or not lq.get("retrieved"):
        st.warning("Run **Search Vector Store** first — the answer uses its results.")
        return
    pipeline = _query_pipeline()
    if lq.get("sources") is None:
        lq["sources"] = lq["retrieved"]
    if not lq["sources"]:
        st.warning("No selected sources to answer from.")
        return
    if (env := missing_api_key(pipeline.generator_id.split(":")[0])):
        st.warning(f"Set **{env}** in `.env` to generate the answer with "
                   f"`{pipeline.generator_id}`.")
        return
    try:
        with st.spinner(f"Generating answer with {pipeline.generator_id}…"):
            lq["answer"] = ui_service.run_answer(pipeline, lq["question"], lq["sources"],
                                                 lq.get("media", []))
        lq["answer_model"] = pipeline.generator_id
    except Exception as e:
        st.error(f"Answer generation failed: {e}")


def _index_stats_view():
    stats = st.session_state.get("index_stats")
    if not stats:
        return
    st.success(f"Indexed {stats['num_docs']} document(s) into {stats['num_chunks']} "
               f"chunks in '{stats.get('collection', '?')}'.")

def _source_label(source):
    """'crete_2017.mp4 @ 0:40-0:48': the file name, not the stored path."""
    media = source.get("media") or {}
    name = Path(str(source.get("source") or media.get("ref") or "?")).name
    if span := _span(source):
        return f"{name} @ {span}"
    return f"{name} p.{media['page']}" if media.get("page") else name


def _source_media(source):
    """The image, or the recording at the moment it came from, behind a source."""
    media = source.get("media") or {}
    ref = media.get("ref")
    modality = media.get("source_modality") or media.get("modality")
    if not ref or modality not in ("image", "video", "audio"):
        return
    if not os.path.exists(ref):
        # Indexing keeps only a reference, so the file can be gone or on another host.
        st.caption("Source file not reachable from here.")
        return
    if modality == "image":
        st.image(ref)
        return
    player = st.video if modality == "video" else st.audio
    player(ref, start_time=int(media.get("start_s") or 0),
           end_time=int(media["end_s"]) if media.get("end_s") else None)


def _source_expanders(sources):
    for i, s in enumerate(sources, 1):
        score = f"retrieval {s['retrieval_score']:.3f}"
        if s.get("rerank_score") is not None:
            score = f"rerank {s['rerank_score']:.3f} · " + score
        with st.expander(f"[{i}] {_source_label(s)} · {score}"):
            if s["content"]:
                st.write(s["content"])
            _source_media(s)


def _query_results_view():
    lq = st.session_state.get("last_query")
    if not lq:
        st.caption("Save a question and run the steps from the cards to see the answer here.")
        return
    st.caption(f'Question: “{lq["question"]}”')
    sources = lq.get("sources")
    if lq.get("answer"):
        model = lq.get("answer_model")
        st.markdown(f"**Answer**{f' · {model}' if model else ''}")
        st.success(lq["answer"])
    elif sources:
        st.info("Click the **LLM Generation** card to generate the answer with Gemini.")
    elif sources is None:
        st.info("Retrieved chunks are ready — click **LLM Generation** for the answer, "
                "or **Reranking** first to reorder them.")
        return
    if sources:
        st.markdown(f"**Sources** ({len(sources)})")
        _source_expanders(sources)


# ---------------------------------------------------------------------------
# Stage pop-up (st.dialog) — configures the stage and runs its action
# ---------------------------------------------------------------------------

def _stage_body(box):
    section = BOX_SECTION.get(box)

    if box == "idx-docs":
        st.write("Upload text, code, images, PDFs, audio or video to index.")
        # No `type=`: Streamlit would print the extension list; the loader reports
        # unsupported files as skipped instead.
        files = st.file_uploader("Documents", accept_multiple_files=True, key="doc_uploader")
        if files:
            docs, skipped = ui_service.documents_from_uploads(files)
            for reason in skipped:
                st.warning(f"Skipped {reason}")
            st.session_state.documents = docs
            # New uploads invalidate any prior extraction/chunks.
            st.session_state.pop("extracted", None)
            st.session_state.pop("preview", None)
        docs = st.session_state.get("documents")
        if docs:
            titles = list(dict.fromkeys(d.metadata.get("title", "?") for d in docs))
            st.success(f"{len(titles)} file(s) loaded: " + ", ".join(titles[:6])
                       + ("…" if len(titles) > 6 else ""))
            if ui_service.has_media(docs):
                st.info("Contains media — choose in **Text Extraction** whether to turn it "
                        "into text or embed it directly.")
        else:
            st.caption("No documents loaded yet.")

    elif box == "idx-ocr":
        _render_section_config("text_extractor")
        st.caption("Close this and click the **Text Extraction** card to run it; the "
                   "extracted text shows on the → after this stage.")

    elif box == "idx-chunk":
        _render_section_config("chunker")
        st.caption("Close this and click the **Chunking** card to run chunking with these settings.")

    elif box == "idx-embed":
        _render_section_config("embedder")
        st.caption("Chunks are embedded with this model; the vectors are written to the "
                   "store in the **Storing** step.")

    elif box == "idx-store":
        _render_section_config("store")
        coll = _collection_label(st.session_state.selections["store"]["params"])
        # Copied out on change: Streamlit drops widget state once the pop-up closes, and
        # the flag has to survive until the card is clicked.
        st.checkbox(
            f"Recreate '{coll}' on next index (drops & rebuilds — destroys existing vectors)",
            value=st.session_state.get("recreate_next", False), key="recreate_widget",
            on_change=lambda: st.session_state.update(
                recreate_next=st.session_state.recreate_widget))
        st.caption("Close this and click the **Storing** card to embed + store with these settings.")

    elif box == "qry-q":
        question = st.text_input("Question", placeholder="What is our refund policy?",
                                 key="question_input")
        files = st.file_uploader("Attach media (optional)",
                                 accept_multiple_files=True, key="question_uploader",
                                 help="Embedded with the question as one vector, which "
                                      "needs a multimodal embedder (gemini_multimodal).")
        if st.button("Save question", type="primary", disabled=not question.strip(),
                     width="stretch"):
            embedder = st.session_state.selections["embedder"]["name"]
            try:
                if files and embedder != "gemini_multimodal":
                    raise ValueError("Attachments are embedded with the question, which needs "
                                     f"the gemini_multimodal embedder (now: {embedder}).")
                media = ui_service.question_media(files or [])
            except ValueError as e:  # wrong embedder, or not an image/audio/video file
                st.error(str(e))
            else:
                st.session_state.question = question.strip()
                st.session_state.question_media = media
                st.session_state.pop("last_query", None)  # clear results for the new question
                st.rerun()
        if st.session_state.get("question"):
            n = len(st.session_state.get("question_media", []))
            st.caption(f'Saved: “{st.session_state["question"]}”'
                       + (f" with {n} attachment(s)" if n else "")
                       + ". Close this, then click **Search Vector Store**, then "
                         "**LLM Generation** (optionally **Reranking** in between).")
        else:
            st.caption("Save a question, then run the steps from the cards.")

    elif box == "qry-embed":
        st.caption("Shared with indexing — the question is embedded with the same model.")
        _render_section_config("embedder")

    elif box == "qry-out":
        _query_results_view()

    elif section:
        _render_section_config(section)


def open_stage_dialog(box):
    @st.dialog(TITLES[box], width="large", on_dismiss="rerun", icon=f":material/{ICONS[box]}:")
    def _dlg():
        _stage_body(box)
    _dlg()


# ---------------------------------------------------------------------------
# Diagram building blocks
# ---------------------------------------------------------------------------

def _card(box_id, mode="open"):
    """A stage card (icon over name + description).

    mode='open'   : the whole card is one button that opens the stage pop-up.
    mode='run'    : body runs the stage action; a gear opens the config pop-up.
    mode='config' : body is inert — only the gear (config pop-up) is clickable.
    """
    label = f"**{TITLES[box_id]}**  \n:gray[{DESCRIPTIONS[box_id]}]"
    if mode == "open":
        if st.button(label, key=f"card-{box_id}", icon=f":material/{ICONS[box_id]}:",
                     width="stretch", help=f"Open {TITLES[box_id]}"):
            st.session_state._click = box_id
        return

    with st.container(border=True, key=f"box-{box_id}"):
        row = st.columns([8, 1], vertical_alignment="center")
        with row[1]:
            if st.button(" ", icon=":material/settings:", key=f"cfg-{box_id}",
                         help=f"{TITLES[box_id]} settings"):
                st.session_state._click = box_id
        with row[0]:
            clicked = st.button(label, key=f"body-{box_id}", icon=f":material/{ICONS[box_id]}:",
                                width="stretch", disabled=(mode == "config"),
                                help=(f"Run {TITLES[box_id]}" if mode == "run" else None))
            if clicked and mode == "run":
                st.session_state._run = box_id


def _arrow(col):
    col.markdown(
        "<div style='text-align:center;font-size:1.5rem;color:#cbd5e1'>&rarr;</div>",
        unsafe_allow_html=True,
    )


def _data_arrow(col, key, render_fn):
    with col.popover("→", help="Show the data flowing across this step",
                     width="stretch", key=f"arrow-{key}"):
        render_fn()


def _extracted_popover():
    st.markdown("**Extracted text**")
    ex = _extraction()
    if not ex:
        st.caption("Click the **Text Extraction** card to turn media into text here.")
        return
    st.dataframe(ex["rows"], width="stretch", hide_index=True, column_config={
        "source": st.column_config.TextColumn("source", width="medium"),
        "from": st.column_config.TextColumn("from", width="small", help="Source modality"),
        "where": st.column_config.TextColumn("where", width="small", help="Page or span"),
        "chars": st.column_config.NumberColumn("chars", width="small"),
        "text": st.column_config.TextColumn("text", width="large"),
    })


def _chunks_popover():
    st.markdown("**Chunks**")
    prev = _fresh_preview()
    if not prev:
        if st.session_state.get("preview"):
            st.caption("Settings or documents changed — click the **Chunking** card "
                       "again to re-chunk.")
        else:
            st.caption("Click the **Chunking** card to run it and see chunks here.")
        return
    table = [{"#": i, "chars": r["chars"], "content": r["content"]}
             for i, r in enumerate(prev["rows"], 1)]
    st.dataframe(table, width="stretch", hide_index=True, column_config={
        "#": st.column_config.NumberColumn("#", width="small"),
        "chars": st.column_config.NumberColumn("chars", width="small"),
        "content": st.column_config.TextColumn("content", width="large"),
    })


def _chunk_no(source):
    """Chunk's original number from its chunk_id ('chnk5' → 5), matching the Chunking
    table so the reordering across steps is readable."""
    m = re.search(r"(\d+)\s*$", str(source.get("chunk_id", "")))
    return int(m.group(1)) if m else None


def _span(source):
    """'0:12-0:24' for a chunk that came from a moment in a recording, else None."""
    media = source.get("media") or {}
    if media.get("start_s") is None:
        return None
    return f"{clock(media['start_s'])}-{clock(media['end_s'])}"


def _query_results_table(sources):
    """Chunking-style table: original chunk # / content / similarity (retrieval score).
    `sources` is pre-ordered by the caller, so the # column shows the reordering."""
    # A native media chunk carries no text at all, so without the span column its row
    # is blank and every candidate looks identical.
    timed = any(_span(s) for s in sources)
    table = [{"#": _chunk_no(s), **({"when": _span(s) or ""} if timed else {}),
              # A media chunk has no text; name the file it came from instead.
              "content": s["content"] or f"[{_source_label(s)}]",
              "similarity": s.get("retrieval_score")} for s in sources]
    st.dataframe(table, width="stretch", hide_index=True, column_config={
        "#": st.column_config.NumberColumn("#", width="small"),
        "when": st.column_config.TextColumn("when", width="small"),
        "content": st.column_config.TextColumn("content", width="large"),
        "similarity": st.column_config.NumberColumn("similarity", width="small", format="%.4f"),
    })


def _retrieval_popover():
    st.markdown("**Search Vector Store**")
    lq = st.session_state.get("last_query")
    if not lq or not lq.get("retrieved"):
        st.caption("Click the **Search Vector Store** card to retrieve chunks here.")
        return
    # retrieval order: highest similarity first.
    ordered = sorted(lq["retrieved"], key=lambda s: s.get("retrieval_score") or 0.0, reverse=True)
    _query_results_table(ordered)


def _rerank_popover():
    st.markdown("**Reranking**")
    lq = st.session_state.get("last_query")
    if not lq or lq.get("sources") is None:
        st.caption("Click the **Reranking** card to rerank the retrieved chunks.")
        return
    if not lq["sources"]:
        st.caption("Reranking selected no chunks.")
        return
    if all(s.get("rerank_score") is None for s in lq["sources"]):
        st.caption("Reranking is off — the search top-k is used as is.")
    # rerank order: highest cross-encoder score first (score not shown; the
    # similarity column stays the retrieval score).
    ordered = sorted(lq["sources"], key=lambda s: s.get("rerank_score") or 0.0, reverse=True)
    _query_results_table(ordered)


# ---------------------------------------------------------------------------
# Workflow sections
# ---------------------------------------------------------------------------

def _render_chunk_embed_store(cols):
    """The Chunking → chunks → Embedding → Vector Store tail, shared by both indexing
    layouts. `cols` is the 5 columns: chunk, chunks-arrow, embed, arrow, store."""
    with cols[0]:
        _card("idx-chunk", mode="run")
        if st.session_state.get("_run") == "idx-chunk":
            _run_chunking()
    _data_arrow(cols[1], "chunks", _chunks_popover)
    with cols[2]:
        _card("idx-embed", mode="config")
    _arrow(cols[3])
    with cols[4]:
        _card("idx-store", mode="run")
        if st.session_state.get("_run") == "idx-store":
            _run_indexing()


def render_indexing():
    with st.container(key="sec-index"):
        st.markdown("#### Indexing")
        # Text Extraction shows once media is loaded: it decides extract vs embed directly.
        show_ocr = ui_service.has_media(st.session_state.get("documents") or [])
        if show_ocr:
            c = st.columns([3, 1, 3, 1, 3, 1, 3, 1, 3], vertical_alignment="center")
            with c[0]:
                _card("idx-docs")
            _arrow(c[1])
            with c[2]:
                _card("idx-ocr", mode="run")
                if st.session_state.get("_run") == "idx-ocr":
                    _run_extraction()
            _data_arrow(c[3], "extracted", _extracted_popover)
            _render_chunk_embed_store(c[4:9])
        else:
            c = st.columns([3, 1, 3, 1, 3, 1, 3], vertical_alignment="center")
            with c[0]:
                _card("idx-docs")
            _arrow(c[1])
            _render_chunk_embed_store(c[2:7])


def render_store_link():
    """Dashed connector showing Search Vector Store reads the same store Vector Store
    writes to, bridging the two workflow sections."""
    # viewBox 0..1000 maps to 0..100% width (card centres ≈ 89.5% / 41.5%).
    st.markdown(
        "<div style='position:relative;height:56px;margin:-2px 0 2px;'>"
        "<svg width='100%' height='56' viewBox='0 0 1000 56' preserveAspectRatio='none' "
        "style='display:block;overflow:visible;'>"
        "<path d='M 895 5 L 415 51' stroke='#6366f1' stroke-width='2' stroke-dasharray='7 5' "
        "fill='none' vector-effect='non-scaling-stroke'/></svg>"
        "<div style='position:absolute;left:89.5%;top:0;width:9px;height:9px;border-radius:50%;"
        "background:#6366f1;transform:translate(-50%,-50%);'></div>"
        "<div style='position:absolute;left:41.5%;top:51px;width:9px;height:9px;border-radius:50%;"
        "background:#6366f1;transform:translate(-50%,-50%);'></div></div>",
        unsafe_allow_html=True,
    )


def render_querying():
    with st.container(key="sec-query"):
        st.markdown("#### Querying")
        q = st.columns([3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3], vertical_alignment="center")
        with q[0]:
            _card("qry-q")
        _arrow(q[1])
        with q[2]:
            _card("qry-embed", mode="config")
        _arrow(q[3])
        with q[4]:
            _card("qry-retr", mode="run")
            if st.session_state.get("_run") == "qry-retr":
                _run_retrieval()
        _data_arrow(q[5], "retrieval", _retrieval_popover)
        with q[6]:
            _card("qry-rank", mode="run")
            if st.session_state.get("_run") == "qry-rank":
                _run_reranking()
        _data_arrow(q[7], "rerank", _rerank_popover)
        with q[8]:
            _card("qry-llm", mode="run")
            if st.session_state.get("_run") == "qry-llm":
                _run_generation()
        _arrow(q[9])
        with q[10]:
            _card("qry-out")


def render_footer():
    st.divider()
    set_enabled(st.toggle("Enable tracing (Phoenix)", value=False,
                          help="Export spans to a local, offline Phoenix instance."))
    with st.expander("Current config (JSON)"):
        # config.json shape: selections carry UI-only keys RagConfig rejects.
        exported = ui_service.config_dict(st.session_state.selections)
        st.json(exported)
        st.download_button("Download config.json", json.dumps(exported, indent=2),
                           file_name="config.json", mime="application/json")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def _init_state():
    ss = st.session_state
    if "selections" not in ss:
        ss.selections = ui_service.default_selections()
    if "defaults" not in ss:
        ss.defaults = ui_service.default_selections()


def main():
    _inject_base_css()
    _init_state()
    st.title("RAG Pipeline")

    render_indexing()
    render_store_link()
    render_querying()
    render_footer()

    # A clicked card opens its pop-up. st.dialog is fragment-backed, so it stays open
    # across edits; dismissing reruns and won't reopen (_click is only set on click).
    box = st.session_state.pop("_click", None)
    if box:
        open_stage_dialog(box)


main()
