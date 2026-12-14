from dataclasses import dataclass
from typing import Callable

from langchain_core.documents import Document

STORES = {}


def store(name):
    def register(fn):
        STORES[name] = fn
        return fn
    return register


@dataclass
class Store:
    recreate: Callable
    ensure: Callable
    upsert: Callable            # (ids, vectors, chunks)
    search: Callable            # (vector, k, using=None) -> [(doc, score)]
    delete_docs: Callable       # (context_ids)
    old_embedder_trace: Callable  # (embedder_id) -> True if other embedders' chunks exist


def build_store(spec, dim):
    try:
        factory = STORES[spec.name]
    except KeyError:
        raise ValueError(f"unknown store {spec.name!r}; "
                         f"registered: {', '.join(sorted(STORES))}") from None
    return factory(dim, **spec.params)


@store("actian_ai_db")
def _actian_ai_db(dim, host, distance, collection=None, collections=None, vector_names=None,
                  route_by="modality", rrf_k=60):
    """One `collection`, or one per modality via `collections` ({modality: name}, several
    may share one) searched together and merged by RRF."""
    from actian_vectorai import VectorAIClient

    if (collection is None) == (collections is None):
        raise ValueError("actian_ai_db needs exactly one of 'collection' or 'collections'")
    client = VectorAIClient(host)
    client.connect()
    if collection is not None:
        return _actian_collection(client, collection, dim, distance, vector_names)

    by_name = {name: _actian_collection(client, name, dim, distance, vector_names)
               for name in set(collections.values())}
    return multi_store({route: by_name[name] for route, name in collections.items()},
                       route_by, rrf_k)


def _actian_collection(client, collection, dim, distance, vector_names=None):
    from actian_vectorai import Distance, Field, FilterBuilder, PointStruct, VectorParams

    d = getattr(Distance, distance.capitalize())
    # Named vectors only for a multi-vector embedder (gemini_multimodal with audio_track).
    params = ({name: VectorParams(size=dim, distance=d) for name in vector_names}
              if vector_names else VectorParams(size=dim, distance=d))

    def where(field, condition):
        return FilterBuilder().must(condition(Field(f"metadata.{field}"))).build()

    def upsert(ids, vectors, chunks):
        client.upload_points(collection, [
            PointStruct(id=pid, vector=vector,
                        payload={"page_content": chunk.page_content, "metadata": chunk.metadata})
            for pid, vector, chunk in zip(ids, vectors, chunks)])

    def search(vector, k, using=None):
        return [(Document(page_content=p.payload["page_content"], metadata=p.payload["metadata"]),
                 p.score)
                for p in client.points.search(collection, vector, limit=k, using=using)]

    def delete_docs(context_ids):
        client.points.delete(collection, filter=where(
            "context_id", lambda f: f.any_of(list(context_ids))))

    def old_embedder_trace(embedder_id):
        return client.points.count(collection, filter=where(
            "embedding_model", lambda f: f.except_of([embedder_id]))) > 0

    return Store(
        recreate=lambda: client.collections.recreate(collection, vectors_config=params),
        ensure=lambda: client.collections.get_or_create(collection, vectors_config=params),
        upsert=upsert,
        search=search,
        delete_docs=delete_docs,
        old_embedder_trace=old_embedder_trace,
    )


def rrf(ranked_lists, k, rrf_k=60):
    """Reciprocal rank fusion: 1/(rrf_k + rank) per list a doc appears in. Ranks only, so
    collections with differently scaled scores merge fairly."""
    fused = {}
    for ranked in ranked_lists:
        for rank, (doc, _) in enumerate(ranked, start=1):
            entry = fused.setdefault(str(doc.metadata.get("chunk_id")), [doc, 0.0])
            entry[1] += 1.0 / (rrf_k + rank)
    return [tuple(e) for e in sorted(fused.values(), key=lambda e: e[1], reverse=True)[:k]]


def multi_store(stores, route_by="modality", rrf_k=60):
    """One Store over several, keyed by a metadata value (e.g. modality). Writes are
    routed; searches hit every collection and merge by RRF. Two keys may share a Store."""
    distinct = list({id(s): s for s in stores.values()}.values())

    def upsert(ids, vectors, chunks):
        routes = [c.metadata.get(route_by, "text") for c in chunks]
        if unknown := set(routes) - set(stores):
            raise ValueError(f"no collection for {route_by}={sorted(unknown)}; "
                             f"configured: {sorted(stores)}")
        for route in dict.fromkeys(routes):
            picked = [i for i, r in enumerate(routes) if r == route]
            stores[route].upsert([ids[i] for i in picked], [vectors[i] for i in picked],
                                 [chunks[i] for i in picked])

    def search(vector, k, using=None):
        return rrf([s.search(vector, k, using=using) for s in distinct], k, rrf_k)

    def each(attr):
        return lambda *args: [getattr(s, attr)(*args) for s in distinct]

    return Store(
        recreate=each("recreate"),
        ensure=each("ensure"),
        upsert=upsert,
        search=search,
        delete_docs=each("delete_docs"),
        old_embedder_trace=lambda embedder_id: any(each("old_embedder_trace")(embedder_id)),
    )
