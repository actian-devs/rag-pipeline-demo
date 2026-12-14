"""Text chunkers."""

from types import SimpleNamespace

from .registry import chunker


@chunker("text_recursive", modality="text", strategy="fast")
def _text_recursive(chunk_size, chunk_overlap):
    def chunk(documents):
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
        )
        chunks = splitter.split_documents(documents)

        return chunks

    return chunk


@chunker("text_semantic", modality="text", strategy="semantic")
def _text_semantic(embedder, breakpoint_threshold_type="percentile",
                   breakpoint_threshold_amount=None, buffer_size=1, number_of_chunks=None,
                   max_chars=500, min_chunk_size=None):
    def chunk(documents):
        from langchain_experimental.text_splitter import SemanticChunker
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        embeddings = SimpleNamespace(
            embed_documents=lambda texts: embedder(list(texts)),
            embed_query=lambda text: embedder([text], query=True)[0],
        )
        splitter = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type=breakpoint_threshold_type,
            breakpoint_threshold_amount=breakpoint_threshold_amount,
            buffer_size=buffer_size,
            number_of_chunks=number_of_chunks,
            min_chunk_size=min_chunk_size,
            add_start_index=True,
        )
        # Semantic breaks have no size cap: text without sentence punctuation (OCR,
        # tables, logs) comes back whole and overflows the embedder's input limit.
        cap = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0,
                                             add_start_index=True)
        chunks = []
        for c in splitter.split_documents(documents):
            if len(c.page_content) <= max_chars:
                chunks.append(c)
                continue
            for piece in cap.split_documents([c]):
                piece.metadata["start_index"] += c.metadata["start_index"]  # relative to c
                chunks.append(piece)
        return chunks

    return chunk
