import json
import mimetypes
import sys
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from .embedding import embed_query
from .observability import record_documents, trace
from .reranking import select
from .utils import AudioClip, VideoClip, media_block

_MEDIA_KEYS = ("ref", "modality", "source_modality", "mime_type", "page",
               "start_s", "end_s", "frame_s")
_CODE_KEYS = ("language", "scope", "start_line", "end_line")

ANSWER_PROMPT = """\
Answer the question using only the following context.{media_note}
{context}

Question: {question}

Answer in prose without mentioning the bracketed source labels. Use nothing from your own \
knowledge: no standards, conventions or typical layouts to fill a gap, even when the \
context names one. If the context or the attached media does not show the answer itself, \
say "I don't know"."""

CONTEXT_MEDIA_NOTE = " The attached media is part of that context — read it as well as the text."

# Else the model takes the user's own picture for retrieved evidence.
QUESTION_MEDIA_NOTE = (
    "The question comes with the user's own media, attached below. It is part of the "
    "question, not context: use it to understand what is asked, and take the answer from "
    "the context only.")


def _run_name(stage):
    return f"{stage}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


def _cid(doc):
    return str(doc.metadata.get("chunk_id"))


def _pick(metadata, keys):
    return {k: v for k in keys if (v := metadata.get(k)) is not None}


def _clip(modality, ref, start_s=0.0, end_s=None):
    return (VideoClip if modality == "video" else AudioClip)(ref, start_s, end_s)


def _source_dict(doc, retrieval_score, rerank_score=None):
    return {
        "chunk_id": _cid(doc),
        "source": doc.metadata.get("context_id") or doc.metadata.get("title"),
        "rerank_score": round(float(rerank_score), 4) if rerank_score is not None else None,
        "retrieval_score": round(float(retrieval_score), 4),
        "content": doc.page_content,
        "media": _pick(doc.metadata, _MEDIA_KEYS),
        "code": _pick(doc.metadata, _CODE_KEYS),
    }


def _as_document(source):
    return Document(page_content=source["content"],
                    metadata={"chunk_id": source["chunk_id"], "context_id": source["source"],
                              **source["media"], **source["code"]})


def _trace_rows(sources):
    for s in sources:
        score = s["rerank_score"] if s["rerank_score"] is not None else s["retrieval_score"]
        yield (s["chunk_id"], s["content"] or f"[{cite(s)}]", score,
               {"source": s["source"], **s["media"], **s["code"]})


def clock(seconds):
    """12.5 -> '0:12', 3792 -> '1:03:12'."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def cite(source):
    media = source.get("media") or {}
    name = str(source.get("source") or "")
    if media.get("start_s") is not None:
        return f"{name} @ {clock(media['start_s'])}-{clock(media['end_s'])}"
    if media.get("page") is not None:
        return f"{name} p.{media['page']}"
    return name


def attachments(sources, limit=None):
    """(citation, image path or clip) per media source, deduplicated, in rank order."""
    out, seen = [], set()
    for source in sources:
        media = source.get("media") or {}
        ref, start_s = media.get("ref"), media.get("start_s")
        modality = media.get("source_modality") or media.get("modality")
        if ref is None or modality not in ("image", "video", "audio") or (ref, start_s) in seen:
            continue
        seen.add((ref, start_s))
        item = ref if modality == "image" else _clip(modality, ref, start_s or 0.0, media.get("end_s"))
        out.append((cite(source), item))
    return out[:limit]


def query_media(paths):
    out = []
    for path in map(Path, paths):
        if not path.is_file():
            raise FileNotFoundError(f"attachment not found: {path}")
        kind = (mimetypes.guess_type(str(path))[0] or "").split("/")[0]
        if kind not in ("image", "video", "audio"):
            raise ValueError(f"can't query with {path.name}: not an image, audio or video file")
        out.append(path if kind == "image" else _clip(kind, str(path)))
    return out


def _media_refs(media):
    return [str(getattr(m, "ref", m)) for m in media]


def _fuse(pipeline, vector, k, names):
    """"max" keeps the best raw score; "weighted" min-max normalises per name (separate
    spaces aren't comparable), then sums by `vector_weights`."""
    hits = {}  # chunk id -> (doc, {name: score})
    for name in names:
        for doc, score in pipeline.store.search(vector, k, using=name):
            hits.setdefault(_cid(doc), (doc, {}))[1][name] = score

    if pipeline.fusion == "max":
        fused = [(doc, max(scores.values())) for doc, scores in hits.values()]
    else:
        for name in names:
            values = [scores[name] for _, scores in hits.values() if name in scores]
            if not values:
                continue
            lo, hi = min(values), max(values)
            for _, scores in hits.values():
                if name in scores:
                    scores[name] = (scores[name] - lo) / ((hi - lo) or 1.0)
        weights = pipeline.vector_weights or {}
        fused = [(doc, sum(weights.get(n, 1.0) * v for n, v in scores.items()))
                 for doc, scores in hits.values()]
    return sorted(fused, key=lambda pair: pair[1], reverse=True)[:k]


def run_retrieval(pipeline, question, vector_names=None, media=()):
    names = pipeline.vector_names if vector_names is None else vector_names
    with trace(name=_run_name("retrieval"),
               inputs={"question": question, "query_media": _media_refs(media),
                       "k": pipeline.k, "vector_names": names}) as span:
        vector = embed_query(pipeline.embedder, question, media)
        scored = (_fuse(pipeline, vector, pipeline.k, names) if names
                  else pipeline.store.search(vector, pipeline.k))
        retrieved = [_source_dict(doc, score) for doc, score in scored]
        record_documents(span, _trace_rows(retrieved))
        if span.is_recording():
            span.set_attribute("retrieved_ids", [r["chunk_id"] for r in retrieved])
            span.set_attribute("output.value", json.dumps(retrieved, default=str))
            span.set_attribute("output.mime_type", "application/json")
    return retrieved


def run_reranking(pipeline, question, retrieved, media=()):
    if not retrieved:
        return []
    docs = [_as_document(r) for r in retrieved]
    reranker = pipeline.reranker
    sees_media = getattr(reranker, "handles_media", False)
    # A text-only reranker would score every text-free chunk 0.
    rerank = reranker is not None and (sees_media or any(d.page_content.strip() for d in docs))

    with trace(name=_run_name("reranking"),
               inputs={"question": question, "use_reranker": rerank,
                       "selection": pipeline.selection, "fixed_k": pipeline.fixed_k,
                       "min_k": pipeline.min_k, "g": pipeline.g}) as span:
        if rerank:
            try:
                scored = (reranker(question, docs, media) if media and sees_media
                          else reranker(question, docs))
            except Exception as exc:
                # Reranking only refines the order; a rate limit or bad reply keeps retrieval's.
                rerank = False
                error = f"{type(exc).__name__}: {exc}"
                print(f"reranker failed, keeping retrieval order: {error}", file=sys.stderr)
                span.set_attribute("rerank_error", error)
        if not rerank:
            scored = [(d, r["retrieval_score"]) for d, r in zip(docs, retrieved)]
        if pipeline.selection is None:
            selected = [d for d, _ in scored]
        else:
            cut_k = pipeline.fixed_k if pipeline.selection == "fixed" else pipeline.min_k
            selected = select(scored, pipeline.selection, cut_k, pipeline.g,
                              pipeline.max_per_source, pipeline.dedupe_spans)

        retrieval_scores = {r["chunk_id"]: r["retrieval_score"] for r in retrieved}
        rerank_scores = {_cid(d): s for d, s in scored} if rerank else {}
        sources = [_source_dict(d, retrieval_scores[_cid(d)], rerank_scores.get(_cid(d)))
                   for d in selected]
        record_documents(span, _trace_rows(sources))
        span.set_attribute("num_sources", len(sources))
    return sources


def run_query(pipeline, question, vector_names=None, media=()):
    retrieved = run_retrieval(pipeline, question, vector_names, media)
    sources = run_reranking(pipeline, question, retrieved, media)
    return {"retrieved": retrieved, "sources": sources}


def _passage(source):
    # An empty passage makes the model say "I don't know" despite the attached media.
    body = (source["content"] or "").strip()
    return f"[{cite(source)}]\n{body or '(no text — attached below as media)'}"


def generate_answer(pipeline, question, sources, attach_images=True, max_images=4,
                    media=()):
    """Source media is capped at `max_images`; the question's own `media` always goes."""
    if pipeline.generator is None:
        raise ValueError("answering needs a 'generator' section in config.json")

    # The store keeps only paths, so a file gone since indexing is skipped, not fatal.
    attached, missing = [], []
    for label, item in (attachments(sources, max_images) if attach_images else []):
        try:
            # Labelled, or two attached sounds can't be told apart.
            attached += [{"type": "text", "text": f"[{label}] attached:"}, media_block(item)]
        except Exception as exc:
            missing.append(f"{label}: {type(exc).__name__}: {exc}")
    if missing:
        print(f"answer: skipped {len(missing)} unreadable attachment(s): {missing}",
              file=sys.stderr)

    prompt = ANSWER_PROMPT.format(media_note=CONTEXT_MEDIA_NOTE if attached else "",
                                  context="\n\n".join(_passage(s) for s in sources),
                                  question=question)
    blocks = [{"type": "text", "text": prompt}, *attached]
    if media:
        blocks += [{"type": "text", "text": QUESTION_MEDIA_NOTE}, *(media_block(m) for m in media)]

    with trace(name=_run_name("answering"),
               inputs={"question": question, "query_media": _media_refs(media),
                       "generator": pipeline.generator_id, "num_sources": len(sources),
                       "num_attachments": len(attached) // 2,
                       "missing_attachments": missing}) as span:
        answer = pipeline.generator([HumanMessage(content=blocks)])
        if span.is_recording():
            span.set_attribute("output.value", answer)
            span.set_attribute("output.mime_type", "text/plain")
    return answer
