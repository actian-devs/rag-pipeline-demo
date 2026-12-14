"""The HTTP service's guards: auth, the docs root, upload limits, config redaction, jobs."""

import importlib
import json
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("hello")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"embedder": {"name": "gemini", "params": {"api_key": "s3cret"}}}))
    indexed = []

    def build(api_key=None, max_mb="1"):
        for name, value in {"RAG_API_KEY": api_key, "RAG_DOCS_ROOT": str(docs),
                            "RAG_MAX_UPLOAD_MB": max_mb, "RAG_CONFIG": str(config)}.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        import loaders
        import server
        monkeypatch.setattr(loaders, "UPLOAD_DIR", tmp_path / "uploads")
        server = importlib.reload(server)  # it reads its settings at import
        monkeypatch.setattr(server.RagConfig, "load", lambda path: None)
        monkeypatch.setattr(server, "build_pipeline", lambda config: object())
        monkeypatch.setattr(server, "run_index", lambda pipeline, documents, recreate:
                            indexed.append(documents) or ([Document(page_content="c")], {}))
        return TestClient(server.app), server

    build.indexed = indexed
    build.docs = docs
    return build


def test_writes_are_refused_without_a_configured_key(make_client):
    client, _ = make_client(api_key=None)
    with client:
        assert client.post("/index", data={"source": "a.txt"}).status_code == 403
        assert client.get("/config").status_code == 403


def test_a_wrong_key_is_rejected_and_config_secrets_are_redacted(make_client):
    client, _ = make_client(api_key="k")
    with client:
        assert client.get("/config", headers={"X-API-Key": "nope"}).status_code == 401
        config = client.get("/config", headers={"X-API-Key": "k"}).json()
    assert config["embedder"]["params"]["api_key"] == "***"


def test_source_outside_the_docs_root_is_refused(make_client):
    client, _ = make_client(api_key="k")
    with client:
        r = client.post("/index", data={"source": "../config.json"}, headers={"X-API-Key": "k"})
    assert r.status_code == 403


def test_an_upload_over_the_limit_is_refused(make_client):
    client, _ = make_client(api_key="k", max_mb="1")
    with client:
        r = client.post("/index", files={"files": ("big.txt", b"x" * (1024 * 1024 + 1))},
                        headers={"X-API-Key": "k"})
    assert r.status_code == 413


def test_indexing_runs_as_a_job_with_a_status_url(make_client):
    client, _ = make_client(api_key="k")
    with client:
        r = client.post("/index", data={"source": "a.txt"}, headers={"X-API-Key": "k"})
        assert r.status_code == 202
        url = r.json()["status_url"]
        for _ in range(50):
            job = client.get(url, headers={"X-API-Key": "k"}).json()
            if job["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
    assert job["status"] == "done" and job["result"]["chunks"] == 1
    assert len(make_client.indexed) == 1
