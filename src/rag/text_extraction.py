"""Text extraction: turns images, scanned PDF pages and recordings into text."""

from __future__ import annotations

import math
import sys
from functools import partial
from typing import Callable

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from .generation import build_chat
from .utils import AudioClip, VideoClip, image_block, media_block, span, video_frame

TEXT_EXTRACTORS: dict[str, Callable] = {}

CAPTION_PROMPT = """\
You are writing a search index entry for an image. People will find it by typing short
natural-language queries, so describe what someone would search for.

Cover, in this order, as plain prose (no bullets, no headings):
1. Subjects: who or what is in it, with species, age group, clothing, color and material
   where visible ('a toddler in a yellow sweater').
2. Actions: what the subjects are doing, with concrete verbs ('swims', 'pets').
3. Setting: the place, indoor or outdoor, lighting, and the background details that
   define it ('pool', 'living room', 'lab').
4. Notable objects: only those that stand out or take part in the action, including any
   readable text, logos, brand names, numbers or screen content exactly as shown.

Rules:
- Use the common everyday word for each thing, not just a technical one.
- Be specific and factual: prefer 'a golden retriever licks a toddler's hand' over
  'an animal interacts with a person'.
- Do NOT speculate about meaning, intent or emotion beyond what is visible.
- Do NOT describe framing or composition.
- Keep it under {max_chars} characters."""

CLIP_PROMPT = """\
You are writing a search index entry for a video clip. People will find it by typing short
natural-language queries, so describe what someone would search for.

Cover, in this order, as plain prose (no bullets, no headings):
1. Subjects: who or what is in it, with species, age group, clothing, color and material
   where visible ('a toddler in a yellow sweater').
2. Actions: what the subjects do and what happens during the clip, with concrete verbs
   ('swims', 'pets').
3. Setting: the place, indoor or outdoor, time of day, weather, lighting, and the
   background details that define it ('pool', 'living room', 'lab').
4. Notable objects: only those that stand out or take part in the action, including any
   readable text, logos, brand names, numbers or screen content exactly as shown.
5. Sounds: significant sounds other than speech (music genre or mood, animals, engines,
   alarms, crowd noise, impacts) and how prominent each is.

Rules:
- Use the common everyday word for each thing, not just a technical one.
- Be specific and factual: prefer 'a golden retriever licks a toddler's hand' over
  'an animal interacts with a person'.
- Do NOT speculate about meaning, intent or emotion beyond what is visible or audible.
- Do NOT describe camera movement or how the footage is edited.
- Do NOT transcribe or summarize speech; a transcript already covers it.
- Keep it under {max_chars} characters."""

AUDIO_PROMPT = """\
You are writing a search index entry for an audio clip. People will find it by typing short
natural-language queries, so describe what someone would search for.

Cover, in this order, as plain prose (no bullets, no headings):
1. Sounds: each significant sound other than speech (music genre or mood, animals,
   engines, alarms, crowd noise, impacts, room tone) and its likely source ('a dog
   barking'). How a voice sounds (shouting, laughing, whispering) counts.
2. Prominence: how loud or prominent each sound is.
3. Timing: roughly when in the clip each one happens.

Rules:
- Use the common everyday word for each thing, not just a technical one.
- Be specific and factual: prefer 'a dog barking' over 'a canine vocalization'.
- Do NOT speculate about meaning, intent or emotion beyond what is audible.
- Do NOT transcribe or summarize speech; a transcript already covers it.
- If there is nothing audible but speech, answer with nothing at all.
- Keep it under {max_chars} characters."""

TEXT_SHARE = 0.7  # of a piece's max_chars, an enabled caption fills the rest


def text_extractor(name: str):
    def register(fn):
        TEXT_EXTRACTORS[name] = fn
        return fn
    return register


def build_text_extractor(spec):
    try:
        factory = TEXT_EXTRACTORS[spec.name]
    except KeyError:
        raise ValueError(f"unknown text extractor {spec.name!r}; "
                         f"registered: {', '.join(sorted(TEXT_EXTRACTORS))}") from None
    return factory(**spec.params)


def _caption(client, prompt: str, max_chars: int, text: str, media_blocks: list) -> str:
    # The caption gets what the text leaves of the piece, or all of it with no text.
    room = max_chars - round(max_chars * TEXT_SHARE) if text else max_chars
    content = [{"type": "text", "text": prompt.replace("{max_chars}", str(room))}, *media_blocks]
    return client([HumanMessage(content=content)]).strip()


def _compose(text: str, caption: str) -> str:
    if text and caption:
        return f"{text}\n\nCaption: {caption}"
    return text or caption


def _split_text(text: str, max_chars: int) -> list[str]:
    """Word-boundary pieces of at most `max_chars`. Text that fits keeps its line breaks."""
    if len(text) <= max_chars:
        return [text]
    out, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > max_chars:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        out.append(current)
    return out


def _project(documents, to_text, keep_media=False, failed=None):
    """Replaces each media doc with the (text, extra_metadata) pieces `to_text` returns.

    If `to_text` raises, the whole file (every doc sharing its context_id) is dropped,
    so a re-index keeps its old chunks rather than a partial set. `failed` lets
    _multimodal share that across calls. `keep_media` also emits the media doc."""
    failed = set() if failed is None else failed
    out, problems = [], []
    for doc in documents:
        modality = doc.metadata.get("modality", "text")
        if modality in ("text", "code"):
            out.append(doc)
            continue
        if keep_media:
            out.append(doc)
        name = doc.metadata.get("context_id") or doc.metadata.get("title")
        try:
            pieces = [(text, where) for text, where in to_text(doc, modality) if text]
        except Exception as exc:
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
            if cid := doc.metadata.get("context_id"):
                failed.add(cid)
            continue
        if not pieces:
            problems.append(f"{name}: no extractable text")
            continue
        out += [Document(page_content=text,
                         metadata={**doc.metadata, "modality": "text",
                                   "source_modality": doc.metadata.get("source_modality", modality),
                                   **where})
                for text, where in pieces]
    if problems:
        print(f"text_extractor: no text from {len(problems)} doc(s): {problems}",
              file=sys.stderr)
    return [d for d in out if d.metadata.get("context_id") not in failed]


def _ocr(image, lang: str) -> str:
    import pytesseract
    return pytesseract.image_to_string(image, lang=lang).strip()


def _render_pdf_page(ref, page: int):
    import fitz
    from PIL import Image

    with fitz.open(ref) as pdf:
        pix = pdf[page - 1].get_pixmap(dpi=200)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


@text_extractor("image_to_text")
def _image_to_text(ocr_lang: str = "eng", max_chars: int = 500,
                   caption_provider: str | None = None,
                   caption_model: str = "gemini-2.5-flash",
                   caption_prompt: str = CAPTION_PROMPT, keep_media: bool = False,
                   **client_kwargs):
    """The PDF text layer, else OCR, plus an optional caption. Long text is split into
    pieces that each carry the caption, since each is retrieved alone."""
    client = (build_chat(caption_provider, model=caption_model, temperature=0, **client_kwargs)
              if caption_provider else None)
    text_chars = round(max_chars * TEXT_SHARE) if client else max_chars

    def to_text(doc, modality):
        if modality not in ("image", "pdf"):
            raise NotImplementedError(f"image_to_text can't read {modality}")
        ref = doc.metadata["ref"]
        text = doc.page_content.strip()
        # Rasterise a PDF page only when OCR or the captioner needs its pixels.
        page = (_render_pdf_page(ref, doc.metadata.get("page", 1))
                if modality == "pdf" and (client or not text) else None)
        if not text:
            if page is not None:
                text = _ocr(page, ocr_lang)
            else:
                from PIL import Image
                with Image.open(ref) as image:
                    text = _ocr(image, ocr_lang)
        caption = ""
        if client:
            source = ref if page is None else page
            caption = _caption(client, caption_prompt, max_chars, text,
                               [image_block(source, doc.metadata.get("mime_type"))])
        return [(_compose(part, caption), {}) for part in _split_text(text, text_chars)]

    return partial(_project, to_text=to_text, keep_media=keep_media)


def _speech_windows(ref, model, max_chars, silent_window_s, **whisper_kwargs):
    """(text, start_s, end_s) runs of Whisper segments up to `max_chars`; an oversized
    segment stays whole. A recording with no speech gets empty-text windows instead,
    so captions alone can still index it."""
    from .utils import duration_s, whisper_transcript  # late, so tests can patch utils

    runs, run, size = [], [], 0
    for segment in whisper_transcript(ref, model, **whisper_kwargs):
        text = segment[2]
        if not text:
            continue
        if run and size + len(text) + 1 > max_chars:
            runs.append(run)
            run, size = [], 0
        run.append(segment)
        size += len(text) + 1
    if run:
        runs.append(run)
    if runs:
        return [(" ".join(text for _, _, text in run), run[0][0], run[-1][1]) for run in runs]

    total = duration_s(ref)
    starts = (i * silent_window_s for i in range(math.ceil(total / silent_window_s)))
    return [("", start, min(start + silent_window_s, total)) for start in starts]


@text_extractor("av_to_text")
def _av_to_text(model: str = "base", language: str | None = None,
                device: str = "auto", compute_type: str = "int8",
                vad: bool = True, max_chars: int = 500,
                silent_window_s: float = 10.0,
                caption_provider: str | None = None,
                caption_model: str = "gemini-2.5-flash",
                caption_prompt: str = CLIP_PROMPT,
                audio_prompt: str = AUDIO_PROMPT,
                caption_frames: int = 0, keep_media: bool = False,
                **client_kwargs):
    """A Whisper transcript per window, plus an optional caption of what the window
    showed (video) or sounded like besides speech (audio). Windows are runs of Whisper
    segments. `caption_frames` > 0 captions video from that many stills, for
    image-only models."""
    client = (build_chat(caption_provider, model=caption_model, temperature=0, **client_kwargs)
              if caption_provider else None)
    text_chars = round(max_chars * TEXT_SHARE) if client else max_chars
    whisper = dict(language=language, device=device, compute_type=compute_type, vad=vad)

    def media(ref, modality, start_s, end_s):
        if modality == "video" and caption_frames:
            step = (end_s - start_s) / caption_frames
            return [image_block(video_frame(ref, start_s + step * (i + 0.5)))
                    for i in range(caption_frames)]
        clip = (VideoClip if modality == "video" else AudioClip)(ref, start_s, end_s)
        return [media_block(clip)]

    def to_text(doc, modality):
        if modality not in ("audio", "video"):
            raise NotImplementedError(f"av_to_text can't read {modality}")
        ref = doc.metadata["ref"]
        prompt = caption_prompt if modality == "video" else audio_prompt
        pieces = []
        for text, start_s, end_s in _speech_windows(ref, model, text_chars, silent_window_s,
                                                    **whisper):
            caption = (_caption(client, prompt, max_chars, text, media(ref, modality, start_s, end_s))
                       if client else "")
            pieces.append((_compose(text, caption), span(start_s, end_s)))
        return pieces

    return partial(_project, to_text=to_text, keep_media=keep_media)


@text_extractor("multimodal")
def _multimodal(methods: dict):
    """One extractor per modality, `methods` = {modality: {"name", "params"}}, like the
    multimodal chunker. Modalities without one pass through untouched."""
    from config import RagComponent

    extractors = {modality: build_text_extractor(RagComponent(**spec))
                  for modality, spec in methods.items()}

    def extract(documents):
        out, failed = [], set()
        for doc in documents:
            extractor = extractors.get(doc.metadata.get("modality", "text"))
            if extractor is None:
                out.append(doc)
            elif isinstance(extractor, partial) and extractor.func is _project:
                out += extractor([doc], failed=failed)
            else:  # custom extractors can't report failures
                out += extractor([doc])
        # A PDF's text pages bypass the extractors; drop them if a sibling page failed.
        return [d for d in out if d.metadata.get("context_id") not in failed]

    return extract
