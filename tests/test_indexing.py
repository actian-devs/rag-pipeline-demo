"""Tests for the re-index lifecycle."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.rag import observability
from src.rag.indexing import build_knowledge_base
from src.rag.vector_store import Store


@pytest.fixture(autouse=True)
def _no_tracing():
    previous = observability.is_enabled()
    observability.set_enabled(False)  # keeps trace() off the Phoenix exporter
    yield
    observability.set_enabled(previous)


def _docs(*context_ids):
    return [Document(page_content=f"body of {c}", metadata={"context_id": c})
            for c in context_ids]


_EMBEDDER_ID = "sentence_transformer:tiny:8"


def _embedder(items, query=False):
    return [[1.0, 0.0] for _ in items]


def _pipeline(events=None, foreign=False):
    events = [] if events is None else events
    writes = []  # (chunks, point_ids) per write

    def _upsert(ids, vectors, chunks):
        writes.append((chunks, ids))
        events.append(("add", len(chunks)))

    store = Store(
        recreate=lambda: events.append(("recreate", None)),
        search=lambda vector, k: [],
        upsert=_upsert,
        ensure=lambda: events.append(("ensure", None)),
        delete_docs=lambda ids: events.append(("delete", set(ids))),
        old_embedder_trace=lambda embedder_id: foreign,
    )
    return SimpleNamespace(store=store, chunker=list, embedder=_embedder,
                           text_extractor=None, text_extractor_id=None,
                           writes=writes, embedder_id=_EMBEDDER_ID, dim=2)


def test_old_chunks_are_deleted_before_the_new_ones_land():
    events = []
    build_knowledge_base(_docs("a.txt", "b.txt"), _pipeline(events))
    assert events == [("ensure", None), ("delete", {"a.txt", "b.txt"}), ("add", 2)]


def test_reindexing_the_same_document_does_not_accumulate():
    collection = []

    def _delete(context_ids):
        collection[:] = [c for c in collection
                         if c.metadata["context_id"] not in context_ids]

    store = Store(
        recreate=lambda: collection.clear(),
        search=lambda vector, k, using=None: [],
        upsert=lambda ids, vectors, chunks: collection.extend(chunks),
        ensure=lambda: None,
        delete_docs=_delete,
        old_embedder_trace=lambda embedder_id: False,
    )
    pipeline = SimpleNamespace(store=store, chunker=list, embedder=_embedder,
                               text_extractor=None, text_extractor_id=None,
                               embedder_id=_EMBEDDER_ID, dim=2)

    build_knowledge_base(_docs("a.txt"), pipeline)
    build_knowledge_base(_docs("a.txt"), pipeline)
    assert len(collection) == 1


def test_chunk_ids_are_numbered_per_document():
    pipeline = _pipeline()
    pipeline.chunker = lambda docs: [Document(page_content=part, metadata=dict(d.metadata))
                                     for d in docs for part in d.page_content.split("|")]
    docs = [Document(page_content="one|two", metadata={"context_id": "a.txt"}),
            Document(page_content="three", metadata={"context_id": "b.txt"})]
    build_knowledge_base(docs, pipeline)
    chunks, _ = pipeline.writes[0]
    assert [c.metadata["chunk_id"] for c in chunks] == ["a.txt_0", "a.txt_1", "b.txt_0"]


def test_extracted_pieces_skip_the_chunker():
    pipeline = _pipeline()
    pipeline.chunker = lambda docs: [Document(page_content=part, metadata=dict(d.metadata))
                                     for d in docs for part in d.page_content.split("|")]
    text = Document(page_content="one|two", metadata={"context_id": "a.txt"})
    image = Document(page_content="", metadata={"context_id": "pic.png", "modality": "image"})
    piece = Document(page_content="ocr|words\n\nCaption: a cat",
                     metadata={"context_id": "pic.png", "modality": "text"})
    pipeline.text_extractor = lambda docs: [piece if d is image else d for d in docs]

    build_knowledge_base([text, image], pipeline)

    chunks, _ = pipeline.writes[0]
    # The text doc is still split; the extracted piece arrives whole, caption attached.
    assert [c.page_content for c in chunks] == ["one", "two", "ocr|words\n\nCaption: a cat"]


def test_point_ids_are_the_same_on_every_run():
    pipeline = _pipeline()
    build_knowledge_base(_docs("a.txt"), pipeline)
    build_knowledge_base(_docs("a.txt"), pipeline)
    first, second = pipeline.writes[0][1], pipeline.writes[1][1]
    assert len(first) == 1 and first == second


def test_chunks_are_stamped_with_the_embedder():
    pipeline = _pipeline()
    build_knowledge_base(_docs("a.txt"), pipeline)
    chunks, _ = pipeline.writes[0]
    assert chunks[0].metadata["embedding_model"] == _EMBEDDER_ID


def test_points_from_another_embedder_are_rejected():
    pipeline = _pipeline(foreign=True)
    with pytest.raises(ValueError, match="different embedder"):
        build_knowledge_base(_docs("a.txt"), pipeline)
    assert pipeline.writes == []


def test_recreate_skips_the_embedder_check():
    pipeline = _pipeline(foreign=True)
    build_knowledge_base(_docs("a.txt"), pipeline, recreate=True)
    assert len(pipeline.writes) == 1


def test_a_document_that_produced_no_chunks_keeps_its_old_ones():
    events = []
    pipeline = _pipeline(events)
    pipeline.text_extractor = lambda docs: [d for d in docs if d.metadata["context_id"] != "b.mp4"]

    build_knowledge_base(_docs("a.txt", "b.mp4"), pipeline)

    # b.mp4 failed extraction: deleting it now would drop it from the collection.
    assert ("delete", {"a.txt"}) in events


def test_a_document_the_chunker_fails_on_is_skipped_whole():
    events = []
    pipeline = _pipeline(events)

    def chunker(docs):
        if docs[0].page_content == "body of b.pdf p2":
            raise RuntimeError("corrupt page")
        return list(docs)

    pipeline.chunker = chunker
    docs = _docs("a.txt", "b.pdf") + [Document(page_content="body of b.pdf p2",
                                               metadata={"context_id": "b.pdf"})]

    build_knowledge_base(docs, pipeline)

    # b.pdf's good first page is dropped too, so its old chunks are not replaced by half.
    chunks, _ = pipeline.writes[0]
    assert [c.metadata["context_id"] for c in chunks] == ["a.txt"]
    assert ("delete", {"a.txt"}) in events


def test_a_document_that_fails_to_embed_keeps_its_old_chunks():
    events = []
    pipeline = _pipeline(events)

    def embedder(items, query=False):
        if "body of bad.mp4" in items:
            raise RuntimeError("413 payload too large")
        return [[1.0, 0.0] for _ in items]

    pipeline.embedder = embedder

    build_knowledge_base(_docs("a.txt", "bad.mp4", "c.txt"), pipeline)

    # The batch call fails, the per-document retry isolates bad.mp4, and it is never
    # deleted: embedding happens before any old chunk is touched.
    assert ("delete", {"a.txt", "c.txt"}) in events
    assert not any(kind == "delete" and "bad.mp4" in ids for kind, ids in events)


def test_a_setup_failure_stops_the_run_without_deleting_anything():
    events = []
    pipeline = _pipeline(events)

    def embedder(items, query=False):
        raise RuntimeError("401 bad key")

    pipeline.embedder = embedder

    with pytest.raises(RuntimeError, match="whole batch"):
        build_knowledge_base(_docs("a.txt", "b.txt"), pipeline)
    assert events == [("ensure", None)]


def test_a_crash_keeps_the_rounds_already_written(monkeypatch):
    from src.rag import indexing

    monkeypatch.setattr(indexing, "FILES_PER_ROUND", 1)
    pipeline = _pipeline()

    def embedder(items, query=False):
        if "body of b.mp4" in items:
            raise KeyboardInterrupt  # not an Exception: nothing catches it
        return [[1.0, 0.0] for _ in items]

    pipeline.embedder = embedder

    with pytest.raises(KeyboardInterrupt):
        build_knowledge_base(_docs("a.txt", "b.mp4"), pipeline)
    assert [[c.metadata["context_id"] for c in chunks] for chunks, _ in pipeline.writes] == [["a.txt"]]


def test_a_vector_size_other_than_dim_stops_with_a_clear_message():
    pipeline = _pipeline()
    pipeline.dim = 3072  # e.g. a 384-dim model configured with the wrong dim

    with pytest.raises(ValueError, match=r"\[2\]-dim vectors but its 'dim' is 3072"):
        build_knowledge_base(_docs("a.txt"), pipeline)
