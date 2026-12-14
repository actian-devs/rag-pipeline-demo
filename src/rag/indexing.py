import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from .embedding import embed_documents
from .observability import record, record_documents, trace


def _assign_chunk_ids(chunks):
    # Numbered per document so a re-indexed doc reuses its ids and overwrites in place.
    seen = defaultdict(int)
    for c in chunks:
        cid = c.metadata.get("context_id")
        if cid is None:
            raise ValueError("chunk has no 'context_id'")
        c.metadata["chunk_id"] = f"{cid}_{seen[cid]}"
        seen[cid] += 1


_CHUNK_META = ("chunk_strategy", "modality", "source_modality", "ref", "start_s",
               "end_s", "page", "language", "scope", "start_line", "end_line")


def _as_documents(chunks):
    """The chunks themselves, not just how many. A native media chunk has no text, so
    its metadata (which recording, which span) is the only thing that identifies it."""
    for c in chunks:
        metadata = {k: v for k in _CHUNK_META if (v := c.metadata.get(k)) is not None}
        yield c.metadata.get("chunk_id"), c.page_content, None, metadata


FILES_PER_ROUND = 8  # each round is extracted, chunked, embedded and written before the next
EMBED_BATCH = 64     # chunks per embedding call: bounds decoded media held in memory


def _rounds(documents, size):
    """Documents grouped by source file, `size` files per round. A file never spans two
    rounds: its chunk ids and the swap of its old chunks need all of it at once."""
    by_file = {}
    for d in documents:
        by_file.setdefault(d.metadata.get("context_id"), []).append(d)
    files = list(by_file.values())
    for i in range(0, len(files), size):
        yield [d for file in files[i:i + size] for d in file]


def _batches(chunks, size):
    """Chunks grouped by document, packed into batches of about `size` chunks. A
    document is never split, so its old chunks are swapped out in one go."""
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c.metadata["context_id"], []).append(c)
    batch, n = [], 0
    for group in by_doc.items():
        batch.append(group)
        n += len(group[1])
        if n >= size:
            yield batch
            batch, n = [], 0
    if batch:
        yield batch


def _embed_batch(embedder, groups, problems):
    """(context_id, chunks, vectors) per document that embedded. One call for the batch;
    if it fails, one per document, so a bad file costs only itself."""
    try:
        vectors = embed_documents(embedder, [c for _, cs in groups for c in cs])
    except Exception as exc:
        if len(groups) > 1:
            return [done for group in groups for done in _embed_batch(embedder, [group], problems)]
        problems.append(f"{groups[0][0]}: {type(exc).__name__}: {exc}")
        return []
    out, i = [], 0
    for cid, cs in groups:
        out.append((cid, cs, vectors[i:i + len(cs)]))
        i += len(cs)
    return out


def extract_and_chunk(documents, pipeline, failed):
    # Extracted pieces are already sized with their caption attached, so they skip the
    # chunker, which would cut the caption off the text it describes.
    extracted = []
    if pipeline.text_extractor is not None:
        with trace(name="extract") as span:
            # Text and code come back as the same objects, anything else is extracted.
            raw = {id(d) for d in documents}
            projected = pipeline.text_extractor(documents)
            documents = [d for d in projected if id(d) in raw]
            extracted = [d for d in projected if id(d) not in raw]
            record(span, num_docs=len(projected))

    with trace(name="chunk") as span:
        chunks, skipped, problems = [], set(), []
        for doc in documents:
            try:
                chunks += pipeline.chunker([doc])
            except Exception as exc:
                cid = doc.metadata.get("context_id")
                problems.append(f"{cid}: {type(exc).__name__}: {exc}")
                skipped.add(cid)
        if problems:
            print(f"chunker: skipped {len(problems)} doc(s): {problems}", file=sys.stderr)
        # The whole file is skipped, extracted pieces and sibling pages included, so a
        # re-index keeps its old chunks instead of a partial set.
        chunks = [c for c in chunks + extracted if c.metadata.get("context_id") not in skipped]
        failed |= skipped
        _assign_chunk_ids(chunks)
        for c in chunks:
            c.metadata["embedding_model"] = pipeline.embedder_id
            if pipeline.text_extractor_id:
                c.metadata["text_extractor"] = pipeline.text_extractor_id
        record_documents(span, _as_documents(chunks))
        record(span, num_chunks=len(chunks), num_docs=len(documents), num_failed=len(skipped))
    return chunks


def _embed_and_store(batch, pipeline, recreate, problems, norms, ms):
    """Embeds first and only then swaps the documents' old chunks for the new ones, so a
    failed embedding leaves a document as it was. Returns the chunks written."""
    with trace(name="embed", inputs={"chunks": sum(len(cs) for _, cs in batch)}):
        start = time.perf_counter()
        done = _embed_batch(pipeline.embedder, batch, problems)
        ms["embed"] += (time.perf_counter() - start) * 1000
    if len(batch) > 1 and not done:
        # Every document failing points at the setup (key, quota, outage), not the data.
        raise RuntimeError(f"embedding failed for a whole batch; last error: {problems[-1]}")
    stored = [c for _, cs, _ in done for c in cs]
    if not stored:
        return []
    vectors = [v for _, _, vs in done for v in vs]
    sizes = {len(vec) for v in vectors for vec in (v.values() if isinstance(v, dict) else [v])}
    if sizes != {pipeline.dim}:
        # A model that can't produce `dim` returns its own size; the store would reject it.
        raise ValueError(f"the embedder returns {sorted(sizes)}-dim vectors but its 'dim' is "
                         f"{pipeline.dim}; set 'dim' to the model's size and recreate the collection")
    with trace(name="store", inputs={"chunks": len(stored)}):
        start = time.perf_counter()
        if not recreate:
            pipeline.store.delete_docs({cid for cid, _, _ in done})
        pipeline.store.upsert(
            [str(uuid.uuid5(uuid.NAMESPACE_URL, c.metadata["chunk_id"])) for c in stored],
            vectors, stored)
        ms["store"] += (time.perf_counter() - start) * 1000
    for v in vectors:
        # Named vectors (e.g gemini_multimodal's content/audio) get norms per name.
        for name, vec in (v.items() if isinstance(v, dict) else [("", v)]):
            norms[name].append(float(np.linalg.norm(vec)))
    return stored


def build_knowledge_base(documents, pipeline, recreate=False):
    if recreate:
        pipeline.store.recreate()
    else:
        pipeline.store.ensure()
        # Two models' vectors in one collection would break search silently.
        if pipeline.store.old_embedder_trace(pipeline.embedder_id):
            raise ValueError(f"collection holds chunks from a different embedder than "
                             f"{pipeline.embedder_id!r}; re-index with --recreate or use a new collection")

    documents = list(documents)
    written, lengths, failed, problems = [], [], set(), []
    norms, ms = defaultdict(list), defaultdict(float)
    with trace(name="rounds", inputs={"documents": len(documents)}) as span:
        # Round by round, so a crash loses at most one round of paid extraction work.
        for docs in _rounds(documents, FILES_PER_ROUND):
            chunks = extract_and_chunk(docs, pipeline, failed)
            lengths += [len(c.page_content) for c in chunks]
            for batch in _batches(chunks, EMBED_BATCH):
                written += _embed_and_store(batch, pipeline, recreate, problems, norms, ms)
        if problems:
            print(f"embedder: skipped {len(problems)} doc(s): {problems}", file=sys.stderr)
        if lengths and not written:
            raise RuntimeError(f"no document could be embedded; last error: {problems[-1]}")

        stats = {
            "chunk_chars_min": min(lengths, default=0),
            "chunk_chars_mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
            "chunk_chars_max": max(lengths, default=0),
        }
        if written:
            stats |= {
                "embed_latency_ms_per_doc": ms["embed"] / len(written),
                "store_latency_ms_per_doc": round(ms["store"] / len(written), 3),
                "word_length_mean": sum(len(c.page_content.split()) for c in written) / len(written),
            }
            for name, values in norms.items():
                suffix = f"_{name}" if name else ""
                stats[f"norm_mean{suffix}"] = float(np.mean(values))
                stats[f"norm_std{suffix}"] = float(np.std(values))
        record(span, num_written=len(written), num_failed=len(failed) + len(problems), **stats)

    index_stats = {"num_chunks": len(written), "num_docs": len(documents),
                   "num_failed": len(failed) + len(problems), **stats}
    return written, index_stats


def run_index(pipeline, documents, recreate=False):
    run_name = f"indexing-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    with trace(name=run_name, inputs={"recreate_collection": recreate, "documents": len(documents)}) as span:
        chunks, index_stats = build_knowledge_base(documents, pipeline, recreate=recreate)
        span.set_attributes({"documents": len(documents), "chunks": len(chunks)})
    print(f"Indexed {len(documents)} documents into {len(chunks)} chunks.")
    return chunks, index_stats
