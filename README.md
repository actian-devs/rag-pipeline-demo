# Multimodal RAG Pipeline

A RAG pipeline over text, code, PDFs, images, audio and video, backed by [Actian VectorAI](https://docs.vectoraidb.actian.com/). Point it at a folder of mixed files, then ask questions in text or attach an image or a clip. Answers cite the exact source, down to the timestamp in a video.

Every stage is a plug-in picked by name in `config.json`: text extraction, chunking, embedding, the store, reranking and the LLM. You aren't limited to what ships here. Register your own embedder, LLM or chunker under a new name ([see below](#bring-your-own-component)), and the rest of the pipeline doesn't care.

## Try the demo in 5 steps

No coding needed. You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and about 10 GB of free disk space.

1. Install Docker Desktop and open it.
2. From the [Releases](../../releases) page, download `rag-demo.zip` and the image for your computer:
   - Mac with an Apple chip (M1 or newer): `rag-ui-demo-arm64.tar.gz`
   - Windows, Linux or an Intel Mac: `rag-ui-demo-amd64.tar.gz`

   Unzip `rag-demo.zip` and move the image file into the `rag-demo` folder.
3. In that folder, open `accept-eula.env` with a text editor. Read the licence it links to. If you agree, change the last line to `ACTIAN_VECTORAI_ACCEPT_EULA=YES` and save.
4. Open a terminal in the folder (Mac: right-click the folder, then **New Terminal at Folder**; Windows: right-click inside it, then **Open in Terminal**). Run these two lines, using the file name you downloaded:
   ```bash
   docker load -i rag-ui-demo-arm64.tar.gz
   docker compose up -d
   ```
5. Open http://localhost:8501 in your browser. The first start might take longer due to the downloads of the models.

Search runs on your computer without any account, and your files and the database stay there, kept apart from the app. Written answers are optional and come from Google Gemini: to turn them on, paste a Google API key into `settings.env` and run `docker compose up -d` again. The question and the matching passages are then sent to Google. `docker compose down` stops the demo and keeps your data; `docker compose down -v` deletes it.

## How it works

![Architecture](pipeline-blueprint.png)

Media takes one of two paths. It's either projected to text, which works with any text embedder:
- images: OCR plus captions;
- audio and video: Whisper transcripts plus clip captions.

Or it's embedded natively by a multimodal model (`gemini_multimodal`).

Text is chunked by size or meaning, and code by its syntax tree. Audio is cut at pauses and video at scene changes.

At query time, the question and any attached media are embedded and searched. The candidates can be reranked, by a cross-encoder or by an LLM that also looks at the images and frames. The top few go to the LLM along with the original media.

## Getting started

You need Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/), Docker, `ffmpeg` and `tesseract` (`brew install ffmpeg tesseract`). Google accounts are not required; only the components that call Google need them:
- Gemini answers, captions and the LLM reranker need a `GOOGLE_API_KEY`.
- `gemini_multimodal` needs a Google Cloud project with Vertex AI.
- The `ollama` embedder and generator need [Ollama](https://ollama.com/download).
- `sentence_transformer` and `cross_encoder` need nothing extra. They run in-process and download their weights from Hugging Face on first use.

Start the vector store. The flag accepts the [Actian EULA](https://docs.vectoraidb.actian.com/home/support/eula), so read it first:

```bash
docker run -d --name vectorai -p 6573-6575:6573-6575 \
  -v vectorai-data:/var/lib/actian-vectorai \
  -e ACTIAN_VECTORAI_ACCEPT_EULA=YES actian/vectorai:latest
```

Install. This also creates `.env` and `config.json` and checks the services:

```bash
./scripts/setup.sh
```

> [!NOTE]
> **Windows users**:
>
> Install Git for Windows and run shell commands using Git Bash (`uv`, `./scripts/setup.sh`, etc).
>
> Install FFmpeg and Tesseract from PowerShell using:
> ```bash
> winget install --id Gyan.FFmpeg -e
> winget install --id UB-Mannheim.TesseractOCR -e
> ```
>
> If you encounter `ModuleNotFoundError: No module named 'torchvision'`, install the missing dependency:
> ```bash
> uv add torchvision
> ```
>
> Restart your terminal after installing. If Tesseract is not found, add C:\Program Files\Tesseract-OCR to your Windows PATH.

Index and query. The default config searches fully locally and answers with Gemini, so only the answer needs `GOOGLE_API_KEY` in `.env`. Without a key you still get the sources; set `generator` to `ollama` to keep answers local too.

```bash
uv run main.py index --source <folder-or-file>
uv run main.py query "what is the refund policy?"
uv run main.py query "where was this taken?" --attach photo.jpg   # needs gemini_multimodal
```

## Demo UI

```bash
uv run streamlit run app.py   # http://localhost:8501
```

Pick the components and upload files. Then choose, per media type, whether to extract text or embed directly, and index and ask. Every step shows its output, and the answer plays the cited clips inline.

<p>
  <img src="demo_screenshot_1.png" width="49%" alt="Components">
  <img src="demo_screenshot_2.png" width="49%" alt="Answer">
</p>

## Running with Docker

The image has two targets, `api` (FastAPI) and `ui` (Streamlit). The store and Ollama run separately.

```bash
cp config.template.json config.json   # skip if setup.sh already did it
cp .env.example .env                  # set RAG_API_KEY, plus any key your config uses
mkdir -p docs                         # the only folder the API may index from

docker compose up --build rag-api     # http://localhost:8000/docs
docker compose up --build rag-ui      # http://localhost:8501
```

The containers reach the store started above at `host.docker.internal:6574`. With no store running, use `docker compose --profile with-store up` and set `ACTIAN_VECTORAI_ACCEPT_EULA=YES` and `RAG_STORE_HOST=vectorai:6574` in `.env`. For Vertex AI, point `GOOGLE_CREDENTIALS_FILE` at a key file kept outside the repo. Ports bind to `127.0.0.1` unless you set `BIND_ADDR`.

To publish the [demo](#try-the-demo-in-5-steps), run `./scripts/build_demo.sh` and attach everything in `dist/` to a release. It builds one UI image tar per CPU architecture (amd64 builds slowly on an Apple chip) and zips `demo/compose.yaml` with blank settings. The tars hold no config beyond the template and no keys; the database image is pulled separately.

## Using it from your application

**Over HTTP.** Send `X-API-Key: $RAG_API_KEY` on every call except `/health`. Without a key set, indexing and `/config` are disabled. The full API is at `/docs`.

```bash
# Index a folder under docs/ (or upload with -F files=@a.pdf), then poll the job
curl -X POST localhost:8000/index -H "X-API-Key: $RAG_API_KEY" -F source=handbook
curl localhost:8000/index/<job_id> -H "X-API-Key: $RAG_API_KEY"

curl -X POST localhost:8000/query -H "X-API-Key: $RAG_API_KEY" \
     -H 'content-type: application/json' -d '{"question": "what is the refund policy?"}'
curl -X POST localhost:8000/query/upload -H "X-API-Key: $RAG_API_KEY" \
     -F question="where is this?" -F files=@photo.jpg
```

**As a library**, from the repo root:

```python
from config import RagConfig
from loaders import load
from src.rag.pipeline import build_pipeline
from src.rag.indexing import run_index
from src.rag.querying import generate_answer, run_query

pipeline = build_pipeline(RagConfig.load("config.json"))
run_index(pipeline, list(load("handbook/")))

question = "what is the refund policy?"
sources = run_query(pipeline, question)["sources"]
print(generate_answer(pipeline, question, sources))
```

## Configuration

Each section of `config.json` is `{"name": ..., "params": {...}}`. `chunker`, `embedder`, `store` and `retriever` are required. `text_extractor`, `reranker`, `selection` and `generator` are optional. Shipped components:

| Section | Components |
| --- | --- |
| `text_extractor` | `image_to_text`, `av_to_text`, `multimodal` |
| `chunker` | `text_recursive`, `text_semantic`, `code_ast`, `audio_fixed`, `audio_semantic`, `video_fixed`, `video_semantic`, `multimodal`, `passthrough` |
| `embedder` | `sentence_transformer`, `ollama`, `gemini`, `gemini_multimodal` |
| `store` | `actian_ai_db` |
| `reranker` | `cross_encoder`, `llm` |
| `generator` | `gemini`, `ollama` |

The UI's config cards list every parameter. Tracing to a local [Phoenix](https://github.com/Arize-ai/phoenix) is off by default: set `RAG_OBSERVABILITY=1` and run `uv run phoenix serve`.

### Let an agent write it

The `configure-pipeline` [agent skill](https://agentskills.io) in `.agents/skills/` builds the config from a plain description of your data. It asks a few questions, such as what your files contain, what your questions look like and whether data may leave the machine. Then it checks the machine, writes a validated config and replies with the file name. It never overwrites an existing `config.json`; it writes `config.<setup>.json` next to it instead.

In Claude Code, run `/configure-pipeline` (the skill is linked from `.claude/skills/`):

```text
/configure-pipeline training videos, cloud is fine
```

Agents that read `.agents/skills/` pick it up the same way. Any other agent can be pointed to `.agents/skills/configure-pipeline/SKILL.md`, as `AGENTS.md` does. Use a config with a non-default name via `--config`:

```bash
uv run main.py index --source <folder> --config config.<setup>.json
```

### Bring your own component

Each stage has a registry decorator: `@text_extractor`, `@chunker`, `@embedder`, `@store`, `@reranker` or `@generator`. A component is a function that takes its params and returns a callable. Here's a new embedder in `src/rag/embedding.py`:

```python
@embedder("my_embedder")
def _my_embedder(model, dim, api_key=None):
    client = MyEmbeddingClient(model, api_key)

    def encode(items, query=False):
        return [client.embed(item) for item in items]   # one dim-sized vector per item

    return encode
```

```json
"embedder": {"name": "my_embedder", "params": {"model": "<MODEL>", "dim": 1024}}
```

That's all the pipeline needs. To show it in the UI too, add its params to `COMPONENT_OPTIONS` in `ui_service.py`.

## Multimodal benchmark

[`multimodal_benchmark/`](multimodal_benchmark/) compares three ways of indexing the same mixed corpus:
- `text`: everything projected to text;
- `single`: everything embedded natively into one collection;
- `multi`: one collection per modality, merged by rank fusion.

There are 23 questions over 11 files, spanning visual, audio, speech, text and code. Each path is scored on recall@3 and nDCG@3. Third-party media is credited in [`data/ATTRIBUTION.md`](multimodal_benchmark/data/ATTRIBUTION.md).

Its configs use Gemini and `gemini_multimodal`, so unlike the pipeline itself it needs `GOOGLE_API_KEY` and Vertex AI credentials. Set your own Google Cloud `project` in `configs/*.json` first.

```bash
uv sync --all-extras
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
uv run python multimodal_benchmark/benchmark.py --index all --query all
```

Each run writes metrics, plots, a per-question report and the configs it used to `results/<timestamp>_<paths>/`.

## Cleanup

```bash
docker compose down -v
docker rm -f vectorai && docker volume rm vectorai-data
rm -rf uploads/
```
