import json
import math
import re
from collections import defaultdict

from langchain_core.messages import HumanMessage

from .generation import build_chat
from .utils import AudioClip, VideoClip, image_block, media_block, video_frame

RERANKERS = {}  # name -> (factory, judges media)

LLM_RERANK_HEAD = """Rate how well each passage answers the question. A passage may be
an image, a frame from a video, or a video or audio clip instead of text; judge what it
shows or what can be heard in it.

Question: {query}"""

LLM_RERANK_TAIL = """Reply with JSON only: an object mapping each passage number to a relevance score
from 0 (irrelevant) to 10 (fully answers the question). Score every passage."""


def reranker(name, media=False):
    def register(fn):
        RERANKERS[name] = (fn, media)
        return fn
    return register


def build_reranker(spec):
    try:
        factory, media = RERANKERS[spec.name]
    except KeyError:
        raise ValueError(f"unknown reranker {spec.name!r}; "
                         f"registered: {', '.join(sorted(RERANKERS))}") from None
    rerank = factory(**spec.params)
    rerank.handles_media = media
    return rerank


def _by_score(docs, scores):
    return sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)


def _sigmoid(x):
    # Split so math.exp never overflows on a large negative logit.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@reranker("cross_encoder")
def _cross_encoder(model, trust_remote_code=False, max_length=None):
    encoder = None

    def rerank(query, docs):
        nonlocal encoder
        if encoder is None:
            from sentence_transformers import CrossEncoder
            encoder = CrossEncoder(model, trust_remote_code=trust_remote_code, max_length=max_length)
        logits = encoder.predict([(query, d.page_content) for d in docs])
        # Sigmoid to 0-1, the scale gradient selection expects.
        return _by_score(docs, [_sigmoid(float(x)) for x in logits])

    return rerank


def _parse_scores(raw, n):
    """0-1 scores for passages 0..n-1 from the judge's JSON reply."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    found = re.search(r"\{.*\}", text, flags=re.DOTALL)  # a chatty reply may wrap the object
    try:
        parsed = json.loads(found.group(0) if found else text)
        if isinstance(parsed, dict) and not any(str(i) in parsed for i in range(n)):
            # JSON mode sometimes nests them, e.g. {"reasoning": ..., "scores": {...}}.
            parsed = next((v for v in parsed.values() if isinstance(v, dict)), parsed)
        return [max(0.0, min(1.0, float(parsed.get(str(i), 0)) / 10)) for i in range(n)]
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"llm reranker returned unparseable scores: {raw[:200]!r}") from exc


@reranker("llm", media=True)
def _llm(provider, max_chars=500, max_images=8, clips=False, **generator_params):
    """An LLM judge that also sees each candidate's media. `clips` sends audio and video
    as clips (provider must read them); otherwise video is judged on one frame and audio
    on its text only. `max_images` caps all attached media."""
    if provider == "gemini":
        # With many media parts, flash drifts into prose unless JSON mode enforces it.
        generator_params.setdefault("response_mime_type", "application/json")
    chat = build_chat(provider, **generator_params)

    def candidate_media(doc):
        # By the chunk's own modality first: a soundtrack or frame cut from a video is
        # judged as that, not as the video.
        meta = doc.metadata
        ref, modality = meta.get("ref"), meta.get("modality")
        source = meta.get("source_modality") or modality
        start, end = meta.get("start_s") or 0.0, meta.get("end_s")
        if ref is None:
            return None
        if modality == "image" and meta.get("frame_s") is not None:
            return image_block(video_frame(ref, meta["frame_s"]))
        if modality == "audio":
            return media_block(AudioClip(ref, start, end)) if clips else None
        if source == "image":
            return image_block(ref, meta.get("mime_type"))
        if source == "video":
            if clips and modality == "video":
                return media_block(VideoClip(ref, start, end))
            return image_block(video_frame(ref, start))
        return None

    def question_media(item):
        if isinstance(item, AudioClip):
            return None
        if isinstance(item, VideoClip):
            return image_block(video_frame(item.ref, item.start_s))
        return image_block(item)

    def rerank(query, docs, query_media=()):
        blocks = [{"type": "text", "text": LLM_RERANK_HEAD.format(query=query)}]
        if attached := [b for b in map(question_media, query_media) if b is not None]:
            blocks += [{"type": "text", "text": "The question includes this media:"}, *attached]
        blocks.append({"type": "text", "text": "Passages:"})
        shown = 0
        for i, doc in enumerate(docs):
            text = doc.page_content[:max_chars].strip()
            # Labelled before its media so the model ties it to a passage number.
            blocks.append({"type": "text", "text": f"[{i}] {text or '(no text — see the media below)'}"})
            if shown < max_images:
                try:
                    media = candidate_media(doc)
                except Exception:
                    media = None  # file gone since indexing: judge the text alone
                if media is not None:
                    blocks.append(media)
                    shown += 1
        blocks.append({"type": "text", "text": LLM_RERANK_TAIL})
        message = [HumanMessage(content=blocks)]
        try:
            scores = _parse_scores(chat(message), len(docs))
        except ValueError:
            scores = _parse_scores(chat(message), len(docs))  # a non-JSON reply is usually a one-off
        return _by_score(docs, scores)

    return rerank


def gradient_select(scored, min_k, g):
    """The top `min_k`, then more while each score stays above `g` x the min_k-th score."""
    if not scored:
        return []
    selected = [d for d, _ in scored[:min_k]]
    baseline = scored[min(min_k, len(scored)) - 1][1]
    for doc, score in scored[min_k:]:
        if baseline <= 0 or score <= g * baseline:
            break
        selected.append(doc)
    return selected


def cap_per_source(scored, max_per_source):
    """At most `max_per_source` chunks per document, so one long video can't fill the cut."""
    if not max_per_source:
        return scored
    seen, kept = defaultdict(int), []
    for doc, score in scored:
        key = doc.metadata.get("context_id")
        if key is None or seen[key] < max_per_source:
            seen[key] += 1
            kept.append((doc, score))
    return kept


def dedupe_spans(scored):
    """The best-ranked candidate per (recording, span): a frame, soundtrack and transcript
    of one segment would otherwise take several slots. Unspanned chunks are kept."""
    seen, kept = set(), []
    for doc, score in scored:
        meta = doc.metadata
        if meta.get("start_s") is not None:
            key = (meta.get("ref") or meta.get("context_id"), meta["start_s"], meta.get("end_s"))
            if key in seen:
                continue
            seen.add(key)
        kept.append((doc, score))
    return kept


def select(scored, mode, min_k, g=None, max_per_source=None, dedupe=False):
    if dedupe:
        scored = dedupe_spans(scored)
    scored = cap_per_source(scored, max_per_source)
    if mode == "fixed":
        return [d for d, _ in scored[:min_k]]
    if mode == "gradient":
        if g is None:
            raise ValueError("selection mode 'gradient' requires param 'g'")
        return gradient_select(scored, min_k, g)
    raise ValueError(f"unknown selection mode {mode!r}; use 'fixed' or 'gradient'")
