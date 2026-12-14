from dotenv import load_dotenv
load_dotenv()

import argparse
from pathlib import Path

from config import RagConfig
from loaders import load
from src.rag.indexing import run_index
from src.rag.observability import set_enabled
from src.rag.pipeline import build_pipeline
from src.rag.generation import missing_api_key
from src.rag.querying import cite, generate_answer, query_media, run_query

DEFAULT_CONFIG = Path(__file__).parent / "config.json"


def _print_sources(question, sources, preview_chars=280, heading="sources"):
    if not sources:
        print(f"\nNo results for: {question!r}\n"
              "(Is the collection indexed? Run `index --source <path>` first.)")
        return
    print(f"\nQuestion: {question}")
    print(f"Top {len(sources)} {heading}:\n")
    for i, s in enumerate(sources, 1):
        snippet = " ".join(s["content"].split())[:preview_chars]
        score = f"retrieval {s['retrieval_score']:.3f}"
        if s.get("rerank_score") is not None:
            score = f"rerank {s['rerank_score']:.3f}  ·  " + score
        # cite(), not the bare name: a native media chunk has no text, so without its
        # timestamp every candidate from one recording prints identically.
        print(f"[{i}] {cite(s)}  ·  {score}")
        if snippet:
            print(f"    {snippet}")
        elif (ref := (s.get("media") or {}).get("ref")):
            print(f"    {ref}")
        print()


def main():
    parser = argparse.ArgumentParser(description="RAG pipeline")
    parser.add_argument(
        "command", choices=["index", "query"],
        help="index: build the knowledge base.  query: retrieve sources for a question.",
    )
    parser.add_argument("text", nargs="?", help="(query) the question to ask")
    parser.add_argument(
        "--source", type=str,
        help="(index) folder or file of .txt/.md documents to index.",
    )
    parser.add_argument(
        "--recreate", action="store_true",
        help="(index) drop and rebuild the collection for a clean run.",
    )
    parser.add_argument(
        "--config", type=str, default=str(DEFAULT_CONFIG),
        help="path to the JSON pipeline config (defaults to config.json).",
    )
    parser.add_argument(
        "--all-files", action="store_true",
        help="(index) include files git ignores, which are skipped by default.",
    )
    parser.add_argument(
        "--attach", action="append", default=[], metavar="FILE",
        help="(query) image, audio or video to search with, embedded together with the "
             "question. Repeatable. Needs the gemini_multimodal embedder.",
    )
    parser.add_argument(
        "--show-retrieved", action="store_true",
        help="(query) also print the candidates as retrieved, before reranking and the cut.",
    )
    parser.add_argument(
        "--no-trace", action="store_true",
        help="disable tracing/observability (also via RAG_OBSERVABILITY=0).",
    )
    args = parser.parse_args()

    if args.no_trace:
        set_enabled(False)

    try:
        config = RagConfig.load(args.config)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"\n{e}\n")   # a config problem is the user's to fix, not a traceback
    print(f"Loaded pipeline config from {Path(args.config).name}")
    pipeline = build_pipeline(config)

    if args.command == "index":
        if not args.source:
            parser.error("index requires --source <path>")
        documents = list(load(
            args.source,
            on_skip=lambda p, reason: print(f"  skipped ({reason}): {p}"),
            use_gitignore=not args.all_files,
        ))
        run_index(pipeline, documents, recreate=args.recreate)
    else:  # query
        if not args.text and not args.attach:
            parser.error('query requires a question or an --attach file')
        question = args.text or ""
        try:
            media = query_media(args.attach)
        except (FileNotFoundError, ValueError) as e:
            parser.error(str(e))
        if media and not getattr(pipeline.embedder, "fuses_media", False):
            parser.error(f"--attach needs the gemini_multimodal embedder, not {config.embedder.name}")
        result = run_query(pipeline, question, media=media)
        if args.show_retrieved:
            _print_sources(question, result["retrieved"],
                           heading="retrieved candidates (before reranking)")
        sources = result["sources"]
        _print_sources(question, sources)
        # Answering follows the config, like reranking does: a 'generator' section
        # means answer, its absence means retrieval only.
        if sources and pipeline.generator is not None:
            env = missing_api_key(config.generator.name)
            if env:
                print(f"No answer: {config.generator.name} needs {env} in .env")
            else:
                print(f"Answer ({pipeline.generator_id}):\n{generate_answer(pipeline, question, sources, media=media)}\n")


if __name__ == "__main__":
    main()
