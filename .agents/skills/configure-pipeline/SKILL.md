---
name: configure-pipeline
description: Configure this repo's RAG pipeline (config.json) from a plain-language description of the user's data and goals. Use when the user wants to set up, pick, tune or change the pipeline configuration, e.g. "set up the pipeline for our support docs", "I have videos and diagrams, what config should I use", "make it run locally".
---

# Configure the pipeline

The user starts from `config.template.json` and has to decide what goes in each
section. Your job is to build a picture of their data, machine and goals, then reason
each section from it using `reference/playbook.md`. Read the playbook first; it explains
what every section and knob means, which facts drive it, and the evidence behind it.

Don't copy values from the template or the benchmarks. Every setting should trace back
to a fact about this user's data or resources; if you can't name the fact, find it or
ask. The user doesn't need RAG vocabulary: ask about their data and constraints, never
about chunk sizes, embedders or k.

## 1. Build the picture

The playbook lists the facts F1–F10. Most come from the user in a sentence or two;
only the machine is checked, because users rarely know it.

- The request itself: data types, domain, privacy words, speed or quality words.
- `uv run python .agents/skills/configure-pipeline/scripts/profile.py`: the machine
  (GPU, RAM, Ollama models, Gemini key / Vertex credentials present, ffmpeg, tesseract,
  store reachable). Takes seconds.
- Only if the user gave a folder and hasn't described it: add the folder as an
  argument. It counts files per type from names and sizes, opens nothing, and stops at
  20,000 files. Don't scan to confirm what the user already said.
- The current `config.json`, if any: store host, Vertex `project`/`location`.

## 2. Ask for the gaps

Questions come from what you already know, not from a fixed list. After step 1, note
which facts are still open, and which of those would change a setting. Ask only those.
A detailed request may need no questions at all; a one-line request may need two rounds.

Each round is one message with at most four questions (in Claude Code, use
AskUserQuestion). Phrase them in the user's terms, give each option a one-line
consequence, and offer "Not sure" where it helps.

First round: the open core facts. Usually some of:

- **F1/F3 What's in your data?** (several allowed) Documents & PDFs / Scanned pages or
  photos of documents / Source code / Images or diagrams / Short clips or sounds / Long
  recordings (talks, meetings, training videos).
- **F5 What do your questions look like?** A short fact found in one place / A longer
  explanation pulled from several places / Both.
- **F6 (if media is already known) Where is the answer in your images or recordings?**
  In words (printed text, what people say) / In what you see or hear (scenes, drawings,
  sounds) / Both, or not sure.
- **F7/F9 Where should it run?** On this machine, data stays here / Cloud is fine, best
  answers first. Skip when the request or the machine (no cloud credentials) decides it.

Follow-ups: when an answer opens a branch whose details the config needs. Examples:

- Media turns up in an answer → ask F6. If images and recordings may differ (labelled
  diagrams but silent footage), ask it per media type.
- Answers in what's seen or heard, but local only → explain in one sentence that local
  video/audio can only be searched through transcripts and captions, then ask: captions
  on this machine, or allow the cloud for media only?
- Cloud with native media and no Vertex `project` in the config or credentials on the
  machine → ask whether they have a Google Cloud project; without one, only text goes
  to the cloud (Gemini API key).
- Cloud and the data sounded confidential → confirm that images and clips may be sent
  to Google before turning on captions, native embedding or the LLM reranker.
- Captions needed locally but no vision model among the Ollama models → ask whether to
  pull one or go without captions.
- Hints of a non-English source → ask the language (OCR and transcription need it).
- Field or support use with media → ask whether people will ask with a photo (F10); it
  requires the multimodal embedder.

Stop asking when every remaining open fact has a robust choice: both kinds of
evidence (F6), answers that vary (F5). Three rounds at most; anything still unknown
gets that choice silently. Never re-ask what the user already said, and keep domain
(F4) to the request unless it would change the embedder. With cloud and a lot of media,
mention in the cloud question that captioning or native embedding cost grows with
volume.

## 3. Reason each section

Go through the template section by section, then add or drop optional ones:
architecture (if media) → `text_extractor` → `chunker` → `embedder` → `store` →
`retriever` → `reranker` → `selection` → `generator`. For each, pick the component from
the facts, then each param. Keep params you have no reason to set at the code default
by leaving them out. Watch the couplings:

- Chunk size and extractor `max_chars` must fit the embedder's window.
- A semantic chunker or `text_semantic` with a cloud embedder costs API calls at index.
- `audio_track` needs `store.vector_names: ["content", "audio"]`.
- Per-modality `collections` needs a reranker that can judge across them (`llm`).
- `gradient` needs `k` well above `min_k`.
- Local-only means every section local, including `generator` (it defaults to Gemini
  when absent) and captioning.
- A new embedder needs a new collection name, or the user must `--recreate`.
- Cloud captioning, reranking or embedding sends data to Google; flag it when the data
  is sensitive. Never write keys into the config.

Only use component names and params that exist in the registries under `src/rag/`.

## 4. Write

1. Write the config to the scratchpad and validate it:
   `uv run python .agents/skills/configure-pipeline/scripts/validate.py <path>`.
   Fix every ERROR first.
2. Write it without asking, and without overwriting anything:
   - no `config.json` yet → write `config.json`;
   - otherwise → write `config.<short-setup-name>.json` next to it (e.g.
     `config.support-local.json`), adding a number if that name is taken.
   Never edit `config.template.json`.
3. Reply only: "Config ready: `<file>`." For a non-default file, add how to use it:
   `--config <file>` for `main.py`, `RAG_CONFIG=<file>` for the server. Add one more
   line only if a setting depends on something the user must do first (a model to
   pull, credentials to add). Don't show the config, don't index.

## 5. Tuning afterwards

Weak answers are usually a context problem, not a model problem. Look at what was
retrieved (`--show-retrieved`, Phoenix traces) before changing anything. Answers cut
short: widen selection or chunks. The right source ranked low: reranker or embedder.
Recall flat whatever you tune: the embedder is the ceiling, so swap it.
