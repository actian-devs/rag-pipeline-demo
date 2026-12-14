"""Code chunkers."""

from __future__ import annotations

from langchain_core.documents import Document

from .registry import chunker


def _parser(language):
    from tree_sitter_language_pack import get_parser

    try:
        return get_parser(language)
    except Exception:  # missing grammar, or its download failed
        return None


def _dense(source: bytes) -> int:
    """Non-whitespace length."""
    return len(b"".join(source.split()))


def _spans(node, source, max_chars):
    """Byte ranges of the largest AST nodes that fit the budget."""
    if not node.children or _dense(source[node.start_byte:node.end_byte]) <= max_chars:
        return [(node.start_byte, node.end_byte)]
    return [s for child in node.children for s in _spans(child, source, max_chars)]


def _merge(spans, source, max_chars):
    """Pack the fragments produced by _spans that fit in the budget."""
    merged = []
    start, end = spans[0]
    for next_start, next_end in spans[1:]:
        if _dense(source[start:next_end]) <= max_chars:
            end = next_end
        else:
            merged.append((start, next_start))
            start, end = next_start, next_end
    merged.append((start, end))
    return merged


def _scope(root, source, start, end):
    """The scope the chunk is in."""
    raw = source[start:end]
    at = start + len(raw) - len(raw.lstrip())
    node = root.descendant_for_byte_range(at, at)
    names = []
    while node is not None:
        name = node.child_by_field_name("name")
        if name is not None:
            names.append(source[name.start_byte:name.end_byte].decode())
        node = node.parent
    return names[::-1]


def _ast_chunks(doc, parser, max_chars, context_header):
    source = doc.page_content.encode()
    root = parser.parse(source).root_node
    chunks = []
    for start, end in _merge(_spans(root, source, max_chars), source, max_chars):
        text = source[start:end].decode()
        if not text.strip():
            continue
        scope = _scope(root, source, start, end)
        first_line = source[:start].count(b"\n") + 1
        metadata = {**doc.metadata,
                    "scope": " > ".join(scope),
                    "start_line": first_line,
                    "end_line": first_line + text.count("\n")}
        if context_header:
            # The embedder otherwise sees identifiers a raw body never mentions.
            path = (doc.metadata.get("rel_path") or doc.metadata.get("context_id")
                    or doc.metadata.get("source", ""))
            scope_line = f"# Scope: {metadata['scope']}\n" if scope else ""
            text = f"# {path}\n{scope_line}{text}"
        chunks.append(Document(page_content=text, metadata=metadata))
    return chunks


@chunker("code_ast", modality="code", strategy="fast")
def _code_ast(max_chars=500, context_header=True):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # No grammar for the language, fallback to recursive splitting
    lines = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0,
                                          add_start_index=True)

    def chunk(documents):
        out = []
        for doc in documents:
            parser = _parser(doc.metadata.get("language", ""))
            out.extend(_ast_chunks(doc, parser, max_chars, context_header) if parser
                       else lines.split_documents([doc]))
        return out

    return chunk
