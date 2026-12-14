#!/usr/bin/env bash
# Install dependencies, create .env, check external services.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
    echo "uv is required: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "Installing dependencies"
# av: audio/video decoding and Whisper. Add --extra benchmark for multimodal_benchmark/.
uv sync --extra av

if [[ ! -f config.json ]]; then
    cp config.template.json config.json
    echo "Created config.json from config.template.json (edit store.host to match your vector store)"
fi

if [[ ! -f .env ]]; then
    cp .env.example .env
    echo "Created .env (add the corresponding API keys if using a cloud model API"
fi

# Ollama is optional.
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"

ask() {
    local answer=""
    read -rp "$1" answer || true
    echo "${answer:-$2}"
}

ollama_up() {
    curl -sf --max-time 3 "$OLLAMA_URL/api/tags" >/dev/null
}

start_ollama() {
    if ! command -v ollama >/dev/null; then
        echo "  ollama is not installed — get it from https://ollama.com/download, then re-run this script"
        return 0
    fi
    if ollama_up; then
        echo "  ollama already serving at $OLLAMA_URL"
    else
        local log="${TMPDIR:-/tmp}/ollama-serve.log"
        echo "  starting ollama serve (log: $log)"
        nohup ollama serve >"$log" 2>&1 &
        local up=""
        for _ in $(seq 20); do
            if ollama_up; then
                up=1
                echo "  ollama is serving at $OLLAMA_URL"
                break
            fi
            sleep 0.5
        done
        if [[ -z $up ]]; then
            echo "  ollama did not come up within 10s — see $log"
            return 0
        fi
    fi
    echo "  pull a model with \`ollama pull <model>\`, then name it in config.json"
}

if [[ -t 0 ]]; then
    if [[ $(ask "Start Ollama for local embedding/answering? [y/N] " n) =~ ^[Yy] ]]; then
        start_ollama
    fi
else
    echo "Skipping the Ollama prompt (stdin is not a terminal)"
fi

echo "Checking external services"
uv run python scripts/check_setup.py

cat <<'EOF'

Next:
  uv run main.py index --source <file-or-folder>      index your documents
  uv run main.py query "your question"                retrieve sources
  uv run uvicorn server:app --reload                  HTTP API on localhost:8000/docs
  uv run streamlit run app.py                         UI
EOF
