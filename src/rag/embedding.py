import random
import time

from .utils import AudioClip, VideoClip, video_frame

EMBEDDERS = {}
_TRANSIENT = {429, 500, 502, 503, 504}


def embedder(name):
    def register(fn):
        EMBEDDERS[name] = fn
        return fn
    return register


def build_embedder(spec):
    try:
        factory = EMBEDDERS[spec.name]
    except KeyError:
        raise ValueError(f"unknown embedder {spec.name!r}; "
                         f"registered: {', '.join(sorted(EMBEDDERS))}") from None
    return factory(**spec.params)


def _transient(exc) -> bool:
    # LangChain wraps the SDK's error, so the status may sit further down the chain.
    while exc is not None:
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if status in _TRANSIENT or isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _with_retries(call, attempts: int = 5):
    """`call()`, retried with backoff on rate limits and server errors."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:
            if attempt == attempts - 1 or not _transient(exc):
                raise
            time.sleep(2 ** attempt + random.random())


def _text_only(model, encode):
    def guarded(items, query=False):
        if any(not isinstance(i, str) for i in items):
            raise ValueError(f"{model!r} embeds text only; enable 'text_extractor' "
                             "to project media to text")
        return encode(items, query)
    return guarded


@embedder("ollama")
def _ollama(model, dim, num_ctx=None, base_url=None):
    from langchain_ollama import OllamaEmbeddings

    kwargs = {k: v for k, v in (("num_ctx", num_ctx), ("base_url", base_url)) if v is not None}
    client = OllamaEmbeddings(model=model, dimensions=dim, **kwargs)
    return _text_only(model, lambda items, query: client.embed_documents(items))


@embedder("sentence_transformer")
def _sentence_transformer(model, dim, max_seq_length=None, trust_remote_code=False,
                          query_prompt=None, document_prompt=None,
                          batch_size=32, device=None, normalize=True):
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model, truncate_dim=dim, device=device,
                             trust_remote_code=trust_remote_code)
    if max_seq_length is not None:
        st.max_seq_length = max_seq_length
    takes_media = set(getattr(st, "modalities", ["text"])) != {"text"}  # CLIP-family

    def encode(items, query=False):
        prompt = query_prompt if query else document_prompt
        texts = [i for i, x in enumerate(items) if isinstance(x, str)]
        media = [i for i, x in enumerate(items) if not isinstance(x, str)]
        vectors = [None] * len(items)
        # Multimodal models reject a mixed batch.
        for group, kw in ((texts, {"prompt": prompt} if prompt else {}), (media, {})):
            if group:
                batch = st.encode([items[i] for i in group], batch_size=batch_size,
                                  normalize_embeddings=normalize, **kw)
                for i, vector in zip(group, batch.tolist()):
                    vectors[i] = vector
        return vectors

    return encode if takes_media else _text_only(model, encode)


@embedder("gemini")
def _gemini(model, dim, batch_size=100, api_key=None):
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    client = GoogleGenerativeAIEmbeddings(
        model=model, **({"google_api_key": api_key} if api_key else {}))

    def encode(items, query):
        # The query/document task types are trained asymmetrically.
        return _with_retries(lambda: client.embed_documents(
            items, batch_size=batch_size, output_dimensionality=dim,
            task_type="RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"))

    return _text_only(model, encode)


@embedder("gemini_multimodal")
def _gemini_multimodal(model, dim, project, location, audio_track=False):
    """`audio_track` adds an "audio" vector per video chunk (its soundtrack alone), next
    to "content"; the store then needs `vector_names: ["content", "audio"]`."""
    import io
    import mimetypes
    from pathlib import Path

    from google import genai
    from google.genai import types

    client = genai.Client(vertexai=True, project=project, location=location)
    config = types.EmbedContentConfig(output_dimensionality=dim)

    def part(item):
        if isinstance(item, str):
            return types.Part(text=item)
        if isinstance(item, (VideoClip, AudioClip)):
            return types.Part.from_bytes(data=item.read(), mime_type=item.mime)
        if isinstance(item, Path):  # an image attached to a query
            mime = mimetypes.guess_type(str(item))[0] or "image/png"
            return types.Part.from_bytes(data=item.read_bytes(), mime_type=mime)
        if hasattr(item, "save"):  # PIL image
            buffer = io.BytesIO()
            item.save(buffer, format="PNG")
            return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")
        raise ValueError(f"{model!r}: cannot embed a {type(item).__name__}")

    def one(item):
        # A list is a query with its media, embedded as one vector; empty text is no part.
        parts = item if isinstance(item, list) else [item]
        contents = [types.Content(parts=[part(p) for p in parts if p != ""])]
        # One content per call: the model rejects batches.
        response = _with_retries(lambda: client.models.embed_content(
            model=model, contents=contents, config=config))
        return list(response.embeddings[0].values)

    def encode(items, query=False):
        if not audio_track or query:
            return [one(item) for item in items]
        vectors = []
        for item in items:
            named = {"content": one(item)}
            if isinstance(item, VideoClip):
                # workaround: the model didn't embed the soundtrack of a video clip
                named["audio"] = one(AudioClip(item.ref, item.start_s, item.end_s))
            vectors.append(named)
        return vectors

    encode.fuses_media = True
    return encode


def load_content(chunk):
    meta = chunk.metadata
    modality = meta.get("modality", "text")
    if modality in ("text", "code"):
        return chunk.page_content
    if modality == "image":
        if meta.get("frame_s") is not None:  # a frame derived from a video chunk
            return video_frame(meta["ref"], meta["frame_s"])
        from PIL import Image

        with Image.open(meta["ref"]) as image:
            return image.convert("RGB")  # a copy, so the file handle closes
    if modality in ("video", "audio"):
        clip = VideoClip if modality == "video" else AudioClip
        return clip(meta["ref"], meta.get("start_s", 0.0), meta.get("end_s"))
    raise NotImplementedError(f"no content loader for modality {modality!r}")


def embed_documents(encode, chunks):
    return encode([load_content(c) for c in chunks])


def embed_query(encode, query, media=()):
    """media (attached to the question) is embedded with the text as one vector, which
    needs a model with one space for every modality."""
    if not media:
        return encode([query], query=True)[0]
    if not getattr(encode, "fuses_media", False):
        raise ValueError("this embedder can't embed a question together with media.")
    return encode([[query, *media]], query=True)[0]
