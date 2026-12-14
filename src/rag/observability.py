import json
import os
from contextlib import contextmanager

from opentelemetry import trace as _otel

_enabled = os.getenv("RAG_OBSERVABILITY", "1").strip() != "0"
_tracer = None


def set_enabled(flag):
    global _enabled
    _enabled = bool(flag)


def is_enabled():
    return _enabled


def record(span, **attrs):
    if span.is_recording():
        span.set_attributes({k: v for k, v in attrs.items() if v is not None})


# Phoenix renders a documents panel — one row per chunk with its score and metadata —
# only for spans that carry the OpenInference retrieval convention. Plain attributes
# show up as a bare count, which is why a stage has to opt in explicitly.
_MAX_DOCUMENTS = 50


def record_documents(span, documents, limit=_MAX_DOCUMENTS):
    """`documents` is an iterable of (id, content, score, metadata). Capped because
    every document becomes four span attributes and a big index would bury the trace."""
    if not span.is_recording():
        return
    from itertools import islice

    attrs = {"openinference.span.kind": "RETRIEVER"}
    for i, (doc_id, content, score, metadata) in enumerate(islice(documents, limit)):
        at = f"retrieval.documents.{i}.document"
        attrs[f"{at}.id"] = str(doc_id)
        attrs[f"{at}.content"] = content or ""
        if score is not None:
            attrs[f"{at}.score"] = float(score)
        if metadata:
            attrs[f"{at}.metadata"] = json.dumps(metadata, default=str)
    span.set_attributes(attrs)


def _get_tracer():
    global _tracer
    if _tracer is None:
        from phoenix.otel import register

        _tracer = register(project_name="rag-demo", batch=True, verbose=False).get_tracer("rag")
    return _tracer


@contextmanager
def trace(name, inputs=None):
    if not _enabled:
        yield _otel.INVALID_SPAN
        return
    with _get_tracer().start_as_current_span(name) as span:
        if inputs is not None:
            span.set_attribute("input.value", json.dumps(inputs, default=str))
            span.set_attribute("input.mime_type", "application/json")
        yield span
