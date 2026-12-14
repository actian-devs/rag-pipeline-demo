"""HTTP wrapper around the RAG pipeline, for integrating it into an application.

    uv run uvicorn server:app --reload     # http://localhost:8000/docs

The pipeline is built once at startup from config.json, so a config change needs
a restart. Endpoints mirror the CLI: index a path or uploads, retrieve sources, answer.

Settings (environment):
    RAG_API_KEY        required in the X-API-Key header on every endpoint but /health.
                       Unset, /index and /config are disabled and /query stays open,
                       which only suits a local, loopback-bound instance.
    RAG_DOCS_ROOT      the only folder `/index source=` may read from (default ./docs).
    RAG_MAX_UPLOAD_MB  per-file upload limit (default 200).
"""

from dotenv import load_dotenv

load_dotenv()

import hmac
import json
import os
import tempfile
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from config import RagConfig
from loaders import load, save_upload
from src.rag.generation import missing_api_key
from src.rag.indexing import run_index
from src.rag.observability import set_enabled
from src.rag.pipeline import build_pipeline
from src.rag.querying import generate_answer, query_media, run_query

CONFIG_PATH = os.getenv("RAG_CONFIG", "config.json")
API_KEY = os.getenv("RAG_API_KEY") or None
DOCS_ROOT = Path(os.getenv("RAG_DOCS_ROOT", "docs")).resolve()
MAX_UPLOAD_BYTES = int(os.getenv("RAG_MAX_UPLOAD_MB", "200")) * 1024 * 1024
_SECRET_PARAMS = ("api_key", "key", "token", "secret", "password", "credentials")

# One worker: indexing writes one shared collection, so jobs run one after another.
_indexer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="index")
_jobs: OrderedDict[str, dict] = OrderedDict()
_MAX_JOBS = 100  # finished jobs kept for status lookups


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("RAG_OBSERVABILITY") == "0":
        set_enabled(False)
    app.state.config = RagConfig.load(CONFIG_PATH)   # fail fast on a bad config
    app.state.pipeline = build_pipeline(app.state.config)
    yield
    _indexer.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="RAG pipeline",
    description="Index documents and retrieve grounded sources over a configurable RAG pipeline.",
    version="0.1.0",
    lifespan=lifespan,
)


def _check_key(x_api_key: str | None):
    if not hmac.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


def reader(x_api_key: str | None = Header(default=None)):
    """Reads stay open without RAG_API_KEY, for a local loopback-bound instance."""
    if API_KEY:
        _check_key(x_api_key)


def admin(x_api_key: str | None = Header(default=None)):
    """Writes and config never run unauthenticated."""
    if not API_KEY:
        raise HTTPException(status_code=403, detail="set RAG_API_KEY to enable this endpoint")
    _check_key(x_api_key)


def _read_upload(f: UploadFile) -> bytes:
    """The upload's bytes, refused past the size limit while reading, not after."""
    data = bytearray()
    while chunk := f.file.read(1024 * 1024):
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"{f.filename}: over "
                                f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    return bytes(data)


def _redact(value):
    if isinstance(value, dict):
        return {k: "***" if any(s in k.lower() for s in _SECRET_PARAMS) else _redact(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


class QueryRequest(BaseModel):
    question: str
    answer: bool | None = Field(
        default=None,
        description="Generate an LLM answer. Default: yes when config.json configures a "
                    "'generator' and its API key is set, no otherwise.",
    )
    attach_images: bool = Field(
        default=True,
        description="Send the original images behind image-derived sources to the answering model.",
    )


@app.get("/health")
def health():
    pipeline = app.state.pipeline
    try:
        pipeline.store.search([0.0] * pipeline.dim, 1)
        store = "ok"
    except Exception as exc:
        store = f"error: {type(exc).__name__}"  # no details on an unauthenticated route
    return {"status": "ok" if store == "ok" else "degraded",
            "embedder": pipeline.embedder_id, "store": store}


@app.get("/config", dependencies=[Depends(admin)])
def get_config():
    return _redact(json.loads(Path(CONFIG_PATH).read_text()))


def _run_job(job_id: str, sources: list[Path], recreate: bool):
    job = _jobs[job_id]
    job.update(status="running", started=_now())
    try:
        skipped: list[str] = []
        documents = [d for source in sources
                     for d in load(source, on_skip=lambda p, why: skipped.append(f"{p.name} ({why})"))]
        if not documents:
            raise ValueError("no indexable documents")
        chunks, stats = run_index(app.state.pipeline, documents, recreate=recreate)
        job.update(status="done", result={"indexed_documents": len(documents),
                                          "chunks": len(chunks), "skipped": skipped,
                                          "stats": stats})
    except Exception as exc:
        job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    job["finished"] = _now()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@app.post("/index", status_code=202, dependencies=[Depends(admin)])
def index(
    source: str | None = Form(default=None,
                              description="Path under RAG_DOCS_ROOT, as the server sees it."),
    files: list[UploadFile] | None = File(default=None, description="Documents to upload instead."),
    recreate: bool = Form(default=False,
                          description="Drop and rebuild the collection first. Destructive."),
):
    """Queues an indexing job and returns at once; poll the returned status_url."""
    if bool(source) == bool(files):
        raise HTTPException(status_code=400, detail="pass exactly one of 'source' or 'files'")
    if source:
        root = Path(source)
        root = (root if root.is_absolute() else DOCS_ROOT / root).resolve()
        if not root.is_relative_to(DOCS_ROOT):
            raise HTTPException(status_code=403, detail=f"source must be under {DOCS_ROOT}")
        if not root.exists():
            raise HTTPException(status_code=404, detail=f"source not found: {source}")
        sources = [root]
    else:
        # Kept, not temporary: answers read an image or clip back from its path.
        sources = [save_upload(_read_upload(f), f.filename or "upload") for f in files]

    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"id": job_id, "status": "queued", "created": _now()}
    while len(_jobs) > _MAX_JOBS and next(iter(_jobs.values()))["status"] in ("done", "failed"):
        _jobs.popitem(last=False)
    _indexer.submit(_run_job, job_id, sources, recreate)
    return {"job_id": job_id, "status_url": f"/index/{job_id}"}


@app.get("/index/{job_id}", dependencies=[Depends(admin)])
def index_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="unknown job (jobs live in memory and "
                                                    "are lost on restart)")
    return _jobs[job_id]


def _want_answer(pipeline, answer: bool | None) -> bool:
    if pipeline.generator is None:
        err_msg = "config.json has no 'generator' section"
    else:
        env = missing_api_key(pipeline.generator_id.split(":")[0])
        err_msg = f"{env} is not set" if env else None
    want_answer = not err_msg if answer is None else answer
    if want_answer and err_msg:
        raise HTTPException(status_code=503,
                            detail=f"{err_msg}; retry with \"answer\": false for sources only")
    return want_answer


def _answer(pipeline, question, want_answer, attach_images, media=()):
    result = run_query(pipeline, question, media=media)
    text = (generate_answer(pipeline, question, result["sources"],
                            attach_images=attach_images, media=media)
            if want_answer else None)
    return {"answer": text, **result}


@app.post("/query", dependencies=[Depends(reader)])
def query(req: QueryRequest):
    pipeline = app.state.pipeline
    return _answer(pipeline, req.question, _want_answer(pipeline, req.answer),
                   req.attach_images)


@app.post("/query/upload", dependencies=[Depends(reader)])
def query_upload(
    question: str = Form(default="", description="May be empty when files are attached."),
    files: list[UploadFile] = File(description="Images, audio or video to search with, "
                                               "embedded together with the question."),
    answer: bool | None = Form(default=None, description="As in /query."),
    attach_images: bool = Form(default=True, description="As in /query."),
):
    pipeline = app.state.pipeline
    if not getattr(pipeline.embedder, "fuses_media", False):
        raise HTTPException(status_code=400,
                            detail="querying with files needs the gemini_multimodal embedder")
    want_answer = _want_answer(pipeline, answer)
    # Kept until the answer is written: clips are cut from these files lazily.
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, f in enumerate(files):
            # Prefixed so two uploads called image.png don't overwrite each other.
            path = Path(tmp) / f"{i}_{Path(f.filename or 'upload').name}"
            path.write_bytes(_read_upload(f))
            paths.append(path)
        try:
            media = query_media(paths)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return _answer(pipeline, question, want_answer, attach_images, media)
