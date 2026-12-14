"""Load files and folders into LangChain Documents."""

from __future__ import annotations

import hashlib
import mimetypes
import os
from pathlib import Path
from typing import Callable, Iterator, Literal

from langchain_core.documents import Document
from langchain_core.documents.base import Blob as MediaBlob

Modality = Literal["text", "code", "image", "audio", "video", "pdf"]

# Extension -> tree-sitter grammar name.
_CODE_EXT = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".kts": "kotlin",
    ".swift": "swift", ".rb": "ruby", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
    ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".cs": "csharp", ".scala": "scala",
    ".php": "php", ".lua": "lua", ".pl": "perl", ".sh": "bash", ".bash": "bash",
    ".zsh": "bash", ".sql": "sql", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".json": "json", ".tf": "hcl", ".proto": "proto", ".vue": "vue",
}

_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "dist", "build",
              ".mypy_cache", ".pytest_cache", ".ruff_cache"}


# Python's built-in table only, so routing doesn't depend on the host's mime.types
_MIMES = mimetypes.MimeTypes()
for _ext, _mime in {".log": "text/plain", ".jsonl": "text/plain", ".webp": "image/webp", ".m4a": "audio/mp4",
                    ".flac": "audio/flac", ".ogg": "audio/ogg", ".mkv": "video/x-matroska",
                    ".m4v": "video/mp4"}.items():
    _MIMES.add_type(_mime, _ext)


def _skip(path: Path, root: Path) -> bool:
    # Relative parts only: a source that itself lives under build/ must still load.
    return (".min." in path.name or bool(_SKIP_DIRS & set(path.relative_to(root).parts)))


def _git_ignored(root: Path, files: list[Path]) -> set[Path]:
    import subprocess

    absolute = {str(f.resolve()): f for f in files}
    try:
        done = subprocess.run(["git", "-C", str(root), "check-ignore", "--stdin"],
                              input="\n".join(absolute), capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError):
        return set()
    if done.returncode not in (0, 1):  # 1 only means nothing matched
        return set()
    return {absolute[line] for line in done.stdout.splitlines() if line in absolute}


UPLOAD_DIR = Path(os.environ.get("RAG_UPLOAD_DIR", Path(__file__).parent / "uploads"))


def save_upload(data: bytes, name: str, root: Path | None = None) -> Path:
    """Stores an upload as <root>/<content hash>/<name>: the same file always lands on the
    same path (so re-uploading replaces its chunks), different files never collide, and
    it stays readable for answers after the request ends."""
    name = Path(name).name  # never a path the client chose
    if name in ("", ".", ".."):
        name = "upload"
    path = Path(root or UPLOAD_DIR) / hashlib.sha256(data).hexdigest()[:16] / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def text_doc(text: str, metadata: dict) -> Document:
    return Document(page_content=text, metadata={**metadata, "modality": "text"})


def ref_doc(modality: Modality, ref: Path, metadata: dict,
            text: str | None = None) -> Document:
    return Document(page_content=text or "",
                    metadata={**metadata, "modality": modality, "ref": str(ref)})


# Parser registry
PARSERS: dict[str, Callable] = {}
_MIME_ROUTES: list[tuple[str, str]] = []   # (mime prefix, parser name)


def parser(name: str, *mime_prefixes: str):
    def register(fn):
        PARSERS[name] = fn
        for prefix in mime_prefixes:
            _MIME_ROUTES.append((prefix, name))
        return fn
    return register


def _detect_mime(path: Path) -> str:
    mime, _ = _MIMES.guess_type(path)
    if mime:
        return mime
    with path.open("rb") as fh:  # unknown extension: check magic bytes
        head = fh.read(12)
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head[4:12] in (b"ftypmp42", b"ftypisom"):
        return "video/mp4"
    return "application/octet-stream"


def _route(mime: str) -> str | None:
    for prefix, name in _MIME_ROUTES:
        if mime.startswith(prefix):
            return name
    return None


@parser("text", "text/")
def _parse_text(blob: MediaBlob, meta: dict) -> Iterator[Document]:
    text = blob.as_string()
    if text.strip():
        yield text_doc(text, meta)


@parser("pdf", "application/pdf")
def _parse_pdf(blob: MediaBlob, meta: dict) -> Iterator[Document]:
    import fitz
    with fitz.open(blob.path) as doc:
        for i, page in enumerate(doc, 1):  # one Document per page
            page_meta = {**meta, "page": i, "num_pages": len(doc)}
            text = page.get_text().strip()
            if text:
                yield ref_doc("text", blob.path, {**page_meta, "source_modality": "pdf"}, text)
            else:
                yield ref_doc("pdf", blob.path, page_meta)


@parser("code")
def _parse_code(blob: MediaBlob, meta: dict) -> Iterator[Document]:
    text = blob.as_string()
    if text.strip():
        yield Document(page_content=text, metadata=meta)


@parser("image", "image/")
def _parse_image(blob: MediaBlob, meta: dict) -> Iterator[Document]:
    from PIL import Image
    # Raises on SVG/HEIC and corrupt files: better skipped here than failing at embed time.
    with Image.open(blob.path) as im:
        meta = {**meta, "width": im.width, "height": im.height}
    yield ref_doc("image", blob.path, meta)


@parser("audio", "audio/")
def _parse_audio(blob: MediaBlob, meta: dict) -> Iterator[Document]:
    yield ref_doc("audio", blob.path, meta)


@parser("video", "video/")
def _parse_video(blob: MediaBlob, meta: dict) -> Iterator[Document]:
    yield ref_doc("video", blob.path, meta)


class _Unroutable(Exception):
    pass


def _load_file(f: Path, root: Path) -> list[Document]:
    language = _CODE_EXT.get(f.suffix.lower())
    if language:
        name, mime = "code", "text/plain"
    else:
        mime = _detect_mime(f)
        name = _route(mime)
    if name is None:
        raise _Unroutable(f"unroutable {mime}")
    rel = f.relative_to(root) if root.is_dir() else Path(f.name)
    meta = {
        # Identity must not depend on which folder was passed: indexing dir/ and then
        # dir/sub/, or two report.pdf from different folders, would otherwise collide.
        "context_id": str(f.resolve()),
        "rel_path": str(rel),
        "title": f.name,
        "source": str(f),
        "mime_type": mime,
        "modality": name,
    }
    if language:
        meta["language"] = language
    blob = MediaBlob.from_path(f, mime_type=mime, guess_type=False)
    # Materialised so a PDF failing on page 5 is skipped whole, not indexed as pages 1-4.
    return list(PARSERS[name](blob, meta))


def load(source: str | Path, on_skip: Callable[[Path, str], None] | None = None,
         use_gitignore: bool = True) -> Iterator[Document]:
    """Walk a file or folder and lazily yield Documents, reporting what was skipped.

    Skips anything with no parser, git ignored and anything that doesn't decode."""
    root = Path(source)
    if not root.exists():
        raise FileNotFoundError(f"document source not found: {root}")
    if root.is_dir():
        files = sorted(p for p in root.rglob("*") if p.is_file() and not _skip(p, root))
        ignored = _git_ignored(root, files) if use_gitignore else set()
        if ignored:
            files = [f for f in files if f not in ignored]
            if on_skip:  # one line, not one per file
                on_skip(root, f"{len(ignored)} paths ignored by .gitignore")
    else:
        files = [root]

    for f in files:
        try:
            docs = _load_file(f, root)
        except _Unroutable as e:
            reason = str(e)
        except UnicodeDecodeError:
            reason = "not valid UTF-8"
        except OSError as e:
            reason = f"unreadable: {e.strerror or e}"
        except Exception as e:  # a corrupt or encrypted file must not abort the folder
            reason = f"failed to parse: {type(e).__name__}: {e}"
        else:
            yield from docs
            continue
        if on_skip:
            on_skip(f, reason)
