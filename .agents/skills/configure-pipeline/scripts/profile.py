"""Quick, read-only profile of this machine and, optionally, a data folder.

The folder pass looks at names and sizes only: no file is opened, so it stays fast on
large sources, and it stops after MAX_FILES. Prints no contents or secret values.
Run from the repo root:
    uv run python .agents/skills/configure-pipeline/scripts/profile.py [<folder-or-file>]
"""

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

# Private on purpose: extensions must route the way indexing routes them.
from loaders import _CODE_EXT, _MIMES, _route, _skip  # noqa: E402

MAX_FILES = 20_000


def profile_data(source):
    root = Path(source)
    paths = [root] if root.is_file() else root.rglob("*")
    files = defaultdict(int)
    mb = defaultdict(float)
    seen = 0
    for f in paths:
        if not f.is_file() or (f is not root and _skip(f, root)):
            continue
        seen += 1
        if seen > MAX_FILES:
            break
        if _CODE_EXT.get(f.suffix.lower()):
            modality = "code"
        else:
            # Extension only; unknown ones would need a magic-byte read, so count them apart.
            mime, _ = _MIMES.guess_type(f)
            modality = (_route(mime) if mime else None) or "unknown"
        files[modality] += 1
        mb[modality] += f.stat().st_size / 2**20
    return {
        "files": dict(files),
        "total_mb": {m: round(v, 1) for m, v in mb.items()},
        "truncated_at": MAX_FILES if seen > MAX_FILES else None,
    }


def _dotenv():
    env = Path(".env")
    if not env.exists():
        return {}
    pairs = {}
    for line in env.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and (value := value.strip().strip("'\"")):
            pairs[name.strip()] = value
    return pairs


def _ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _accelerator():
    try:
        import torch
    except ImportError:
        return "unknown (torch missing)"
    if torch.cuda.is_available():
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps (Apple GPU)"
    return "cpu only"


def _ollama_models():
    if not shutil.which("ollama"):
        return None
    out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
    if out.returncode:
        return "installed, not running"
    return [line.split()[0] for line in out.stdout.splitlines()[1:] if line.strip()]


def _store_reachable():
    for name in ("config.json", "config.template.json"):
        if Path(name).exists():
            host = json.loads(Path(name).read_text()).get("store", {}).get("params", {}).get("host")
            break
    else:
        return None
    host = os.environ.get("RAG_STORE_HOST", host)
    if not host or ":" not in host:
        return {"host": host, "reachable": None}
    h, port = host.rsplit(":", 1)
    try:
        with socket.create_connection((h, int(port)), timeout=2):
            return {"host": host, "reachable": True}
    except OSError:
        return {"host": host, "reachable": False}


def profile_machine():
    env = {**_dotenv(), **os.environ}
    creds = env.get("GOOGLE_APPLICATION_CREDENTIALS")  # a path, not a secret
    return {
        "os": f"{platform.system()} {platform.machine()}",
        "ram_gb": _ram_gb(),
        "accelerator": _accelerator(),
        "ollama_models": _ollama_models(),
        "google_api_key_set": bool(env.get("GOOGLE_API_KEY")),
        "vertex_credentials_file": bool(creds and Path(creds).exists()),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "tesseract": bool(shutil.which("tesseract")),
        "store": _store_reachable(),
    }


if __name__ == "__main__":
    report = {"machine": profile_machine()}
    if len(sys.argv) > 1:
        report["data"] = profile_data(sys.argv[1])
    print(json.dumps(report, indent=2))
