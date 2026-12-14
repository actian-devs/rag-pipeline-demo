"""Report on the services the pipeline needs, as named in config.json.

Warns rather than fails: it is useful to run this before everything is up.
Invoked by setup.sh, or directly with `uv run python scripts/check_setup.py`.
"""

import json
import shutil
import socket
import urllib.request
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "config.json"
OLLAMA = "http://localhost:11434"


def ok(message):
    print(f"  ok    {message}")


def warn(message):
    print(f"  warn  {message}")


def port_open(host_port):
    host, _, port = host_port.rpartition(":")
    try:
        socket.create_connection((host or "localhost", int(port)), timeout=3).close()
        return True
    except OSError:
        return False


def check_ollama(model):
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as response:
            installed = [m["name"] for m in json.load(response).get("models", [])]
    except OSError:
        warn(f"Ollama is not answering on {OLLAMA} — start it with `ollama serve`")
        return
    # The API reports an explicit tag, which config.json may leave off.
    if model in installed or f"{model}:latest" in installed:
        ok(f"Ollama is serving {model}")
    else:
        warn(f"Ollama is missing the embedding model — run `ollama pull {model}`")


def main():
    if not CONFIG.exists():
        warn(f"no {CONFIG.name} yet — copy config.template.json to {CONFIG.name}")
        return
    config = json.loads(CONFIG.read_text())
    embedder, store = config["embedder"], config["store"]

    if embedder["name"] == "ollama":
        check_ollama(embedder["params"]["model"])
    else:
        ok(f"embedder {embedder['name']!r} runs in-process, so Ollama is not needed")

    host = store["params"]["host"]
    if port_open(host):
        ok(f"vector store is reachable at {host}")
    else:
        warn(f"nothing listening at {host} — start Actian VectorAI, "
             "or point store.host in config.json somewhere else")

    if "text_extractor" not in config:
        ok("no text_extractor configured, so the pipeline indexes text only")
    elif shutil.which("tesseract"):
        ok("tesseract is installed, so images and scanned PDFs can be OCR'd")
    else:
        warn("tesseract is not on PATH — OCR will fail (`brew install tesseract`)")


if __name__ == "__main__":
    main()
