# Configuration playbook

How to reason from the user's data and machine to each section of `config.json`.
Evidence comes from the two whitepapers ("Why RAG systems are easy to prototype, but
hard to perfect", "The Road towards a Multimodal RAG Pipeline") and the runs under
`experiments/` and `multimodal_benchmark/results/`. Those benchmarks (SQuAD, TechQA, a
23-question internal multimodal set) are small; numbers here show direction and
magnitude, not values to copy. Derive each setting from the facts, and tell the user
which ones are informed guesses worth checking after the first index.

## The facts to establish

Every decision below reads from these. Ask the user for the data facts; check only the
machine (F8) with `scripts/profile.py`.

| Fact | How you get it |
|---|---|
| F1 Modalities and volume, incl. scanned documents | request or one question; optional quick folder count (names only) |
| F2 Text size | request ("FAQ", "manuals", "contracts"); rarely decisive, chunk size follows F5 and the embedder window |
| F3 Recording length: short clips vs long recordings | same question as F1 |
| F4 Domain language: everyday vs specialised (support, legal, medical, code-heavy) | request, folder/file names, code languages; ask if unclear |
| F5 Answer shape: one short fact in one place, or long and spread across sources | ask (can't be inferred) |
| F6 Where media answers live: in words (printed, spoken) or in what's seen/heard | ask, only when F1 has images, scans, audio or video |
| F7 May data leave the machine? | request wording ("private", "on-prem", "customer data"); ask if cloud is otherwise possible |
| F8 Compute and services: accelerator, RAM, Ollama models, Gemini key, Vertex credentials, ffmpeg, tesseract, store reachable | `profile.py` (seconds, no data read) |
| F9 Priority: latency/cost vs recall | request wording ("edge", "fast", "cheap", "best"); F8 limits it |
| F10 Will questions carry a photo or clip? | ask only if F1 has media and the user hinted at it |

## Cross-cutting choice: the architecture (multimodal data only)

Decided per media type by F6, then once for the system:

| Where answers live | Architecture | Recall on the 23-q set |
|---|---|---|
| Words: documents, code, printed labels, clear speech | Text-only index: extract text from media, one text collection | 0.48 overall; 1.0 on text, code and speech |
| What's seen or heard, user wants it simple | Shared multimodal index: one collection, native embedding | 0.74 |
| A real mix, or recall matters most | Per-modality collections, fused by RRF, LLM rerank | 0.83 |

Why each failed where it did: text-only missed nearly every purely visual video scene
(captions flatten them) and most non-speech sounds, but found a numbered diagram label
via OCR. The shared index fixed most visual scenes and missed that same label; text
queries also sit closer to text than to media (modality gap). Per-modality kept both
kinds of evidence reachable. Translation and native embedding capture different
evidence, they aren't rivals.

On the text-only path the generator still receives the original image or clip after
retrieval, so "find by words, answer from pixels" works whenever the extracted text at
least points at the right file. It breaks when many similar images differ only
visually.

Constraints: native image, audio and video need `gemini_multimodal` (Vertex, F7/F8).
Locally only images can go native (CLIP-family `sentence_transformer`); local audio
and video always take the text path. Native embedding of large archives is costly in
API quota (F1 volume, F3).

## text_extractor (optional, not in the template)

Projects media to text before chunking so a text embedder can index it. Add it when
any media type takes the text path; omit it when everything is text/code or embedded
natively. One extractor works on its own modalities; `multimodal` routes
`{"methods": {modality: {"name", "params"}}}` so images and recordings get different
extractors.

`image_to_text` (images, scanned PDF pages; needs tesseract):
- The PDF text layer, else OCR. `ocr_lang` must match the documents' language.
- `caption_provider`/`caption_model`: a VLM description added to the OCR text. Needed
  when answers depend on what's drawn rather than printed (F6). Costs one VLM call per
  image; a cloud provider receives every image (F7). Locally use `ollama` with a
  vision-capable model from F8; never guess a tag.
- `max_chars`: the whole piece, caption included (text gets 70% when captioned). Size it
  like a text chunk (see chunker) and within the embedder's window.

`av_to_text` (audio, video; needs ffmpeg):
- Whisper transcript windows. `model` trades accuracy for speed (bigger needs F8
  compute); `language` when known; `vad` skips non-speech.
- Captions per window as above: needed when visuals or non-speech sound carry answers
  (F6). Clear speech needs none. `caption_frames > 0` sends stills instead of clips,
  for captioners that only accept images.
- Recordings without speech still get `silent_window_s` windows, so captions alone can
  index them; without captions such windows carry no text.
- `keep_media: true` also keeps the original doc for native embedding: the hybrid of
  the per-modality setup (transcript in the text space, the clip natively).

## chunker

Splits documents into the units that get embedded. Extracted media pieces skip it
(already sized). `multimodal` routes each modality to `{modality}.{strategy}` with
`strategy` as one name or a `{modality: name, "default": ...}` map, per-cell params in
`methods`. Use it whenever more than one modality is present. An unregistered pair
(image, scanned PDF, or code with `"semantic"`) is not chunked, so pin `"code": "fast"`
when the default is semantic.

Text (`text_recursive` = fast, `text_semantic` = semantic):
- Size matters more than method. Recall rises steeply from tiny chunks to moderate ones
  (TechQA, MiniLM: 50 chars → 0.18, 200 → 0.41, 500 → 0.71) and flattens once a chunk
  holds a whole answer; past that point bigger chunks only add embedding latency and
  dilute the vector. So size from F5: a chunk should hold one complete answer. Short
  facts plateau early (SQuAD gained nothing past 500); long technical answers want
  larger ones.
- Hard ceiling: the embedder's context window (`max_seq_length`; roughly 4 chars per
  token). Anything past it is silently truncated.
- If most documents are shorter than the chunk size (short FAQs, notes), chunking barely matters.
- `text_semantic` places cuts where meaning shifts. It helped little on short uniform
  answers and more where answers are long and uneven (TechQA). It calls the embedder at
  index time, so with a cloud embedder it costs API calls. `max_chars` caps a chunk.
- Overlap keeps boundary context at the cost of redundant vectors; useful when answers
  straddle cuts, otherwise 0.

Code (`code_ast`): always, because character splitting orphans methods from their
class. `max_chars` counts non-whitespace; the multimodal benchmark used 500 and scored
1.0 on code. `context_header` prefixes path and scope, which helps retrieval.

Audio/video (native path only): `*_fixed` slides windows, `*_semantic` snaps cuts to
pauses (audio) or scene changes (video) nearest `target_s` within `[min_s, max_s]`.
Window length should match how long one answer lasts: a sound or a visual event spans
seconds (the benchmark used 5–10 s), a lecture topic spans longer. Shorter windows mean
more vectors and, with a cloud embedder, more API calls (F1, F3). `derive: {"video":
["audio", "image"]}` turns each video chunk into a soundtrack chunk and a frame chunk,
for per-modality collections.

`passthrough`: nothing left to chunk (e.g. only images embedded natively).

## embedder

Encodes chunks and questions into the same space; it must not change without a new
collection (indexing refuses one holding another embedder's chunks). `dim` is the
vector size: Matryoshka-capable models can be truncated to save memory and search time
at some quality cost; other models need their native size.

- `sentence_transformer`: any local Hugging Face model; `max_seq_length` is the window.
  CLIP-family models also take images. Instruction-aware models (Qwen3-Embedding) need
  `query_prompt` (omitting it cost ~1–5% recall). `trust_remote_code` for models that
  require it.
- `ollama`: local server; the model must be in F8's list. `num_ctx` is the window.
- `gemini`: cloud, text only, needs `GOOGLE_API_KEY`.
- `gemini_multimodal`: Vertex, text/image/audio/video in one space; `project`,
  `location`, credentials file. `audio_track` adds a soundtrack vector per video chunk
  (needs `store.vector_names: ["content", "audio"]`). Required for F10 (question with
  media) and for native AV.

Choosing: F7 and F8 decide local vs cloud; native media decides multimodal; F4 and F9
decide size. A small model (384-dim MiniLM, ~2 ms/doc) handled everyday language well;
specialised language favours larger models (Qwen3 0.6B, 1024-dim, ~50 ms/doc: TechQA
0.83 vs 0.79 on 8 docs, 0.73 vs 0.71 on 18). On edge hardware a small on-device model
usually beats a larger hosted one once latency counts. When chunking, k and reranking
are tuned and recall stays flat, the embedder is the ceiling.

## store

`actian_ai_db`. `host` comes from the existing config or `RAG_STORE_HOST`; check F8
reachability. `distance: "cosine"` suits normalised embeddings.
- `collection`: one space (text-only or shared architecture).
- `collections`: `{modality: name}`, several may share one; searched separately and
  merged by RRF (`rrf_k`), because scores from different spaces aren't comparable.
- `vector_names`: named vectors per point, only with `audio_track`.
Name collections after the setup so a new embedder doesn't hit an existing index.

## retriever

`name: "similarity"`. `k` is the candidate pool handed to reranking and selection: big
enough to contain every chunk an answer needs, small enough that reranking stays
cheap (cross-encoder cost grows with k; the LLM reranker sees every candidate's media).
With named vectors, `fusion` is `max` (best of the vectors) or `weighted` with
`vector_weights`.

## reranker (optional)

Re-scores the candidates with a model that reads query and chunk together.
- Pays off when one well-placed chunk answers the question (F5 short): on SQuAD it
  lifted the top-3.
- On long technical answers (TechQA) it reordered >90% of queries for no recall gain
  and ~50 ms/query. Leave it out unless the gain is shown.
- `cross_encoder`: local, text only; `max_length` caps tokens per pair. Skipped
  automatically when no candidate has text.
- `llm`: media-aware (`max_images`, `clips` to send clips, `max_chars` per candidate);
  sends candidates to its provider (F7). Needed with per-modality collections so one
  index's weak hit doesn't outrank another's best.

## selection (optional)

The cut after ranking; without it all `k` are kept.
- `fixed` (`fixed_k`): when answers sit in one place (F5 short).
- `gradient` (`min_k`, `g`): keeps extending past `min_k` while scores stay above
  `g × baseline`. When answer size swings (TechQA: one chunk for one question, fifty for
  another) no fixed k fits both, and the gradient improved recall. It only widens, so
  recall is never below fixed `min_k`; `k` must leave room above `min_k`.
- `max_per_source`: caps one document's share, so a long recording or manual can't
  take every slot (F1/F3).
- `dedupe_spans`: one candidate per recording span, when several vectors share a span
  (`derive`, `audio_track`, `keep_media`).

## generator (optional)

Writes the answer from the question, the selected text and the attached media (up to 4
by default; a call argument, not a config param). Without the section answering defaults to Gemini, so a local-only setup
(F7) must set `ollama` explicitly, with a model from F8; it can only read the media if
it's vision-capable. Keep `temperature` low for grounded answers. Media unreadable at
answer time is skipped, not fatal.

## Reference configs

`multimodal_benchmark/configs/` holds the three benchmarked setups: `text.json`
(text-only), `single.json` (shared), `multi.json` (per-modality). Read them to see a
complete, valid combination of the sections above.
