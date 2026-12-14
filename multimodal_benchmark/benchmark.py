"""Retrieval recall and nDCG of three ways of indexing one multimodal folder.

    uv run python multimodal_benchmark/benchmark.py --index all --query all
    uv run python multimodal_benchmark/benchmark.py --query text multi   # existing collections
    uv run python multimodal_benchmark/benchmark.py --plot [RUN_DIR]     # redraw, latest run by default
    uv run python multimodal_benchmark/benchmark.py --plot --overall     # only the overall scores

Layout: data/corpus/ is the indexed folder, data/questions.jsonl the question set with
its gold sources, configs/ one pipeline config per path. Every query run writes to its
own results/<timestamp>_<paths>/ with the configs and questions it ran.

text:   everything projected to text (captions, transcripts), one collection.
single: every modality embedded natively, one collection.
multi:  text, image and audio collections; video split into soundtrack, frame and
        transcript, results are merged by reciprocal rank fusion.
"""
from dotenv import load_dotenv
load_dotenv()

import argparse
import json
import math
import shutil
import sys
from datetime import datetime
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from config import RagConfig  # noqa: E402
from loaders import load  # noqa: E402
from src.rag.indexing import run_index  # noqa: E402
from src.rag.observability import set_enabled  # noqa: E402
from src.rag.pipeline import build_pipeline  # noqa: E402
from src.rag.querying import cite, run_query  # noqa: E402

PATHS = {"text": "text-only", "single": "single-store", "multi": "multi-store"}
K = 3  # sources scored per question
CORPUS = HERE / "data" / "corpus"
QUESTIONS = HERE / "data" / "questions.jsonl"
CONFIGS = HERE / "configs"
RESULTS = HERE / "results"


def load_questions(path=QUESTIONS):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_dataset():
    files = sorted(p for p in CORPUS.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"no corpus files under {CORPUS}")
    skipped = []
    docs = [d for f in files for d in load(f, on_skip=lambda p, why: skipped.append(f"{p.name}: {why}"))]
    if skipped:  # every corpus file is gold for some question, so none may drop out
        raise SystemExit(f"corpus files the loader skipped: {skipped}")
    return docs


def pipeline_for(path):
    return build_pipeline(RagConfig.load(CONFIGS / f"{path}.json"))


def _overlaps(candidate, gold):
    """A candidate without a span stands for the whole file."""
    start, end = candidate.get("start_s"), candidate.get("end_s")
    if start is None or end is None:
        return True
    return start < gold["end_s"] and end > gold["start_s"]


def _matches(cand, item, alternatives):
    """Whether one candidate satisfies one gold item: same file, and for a clip an
    overlap with the gold span or any alt span of the same file."""
    if cand["name"] != item["source"]:
        return False
    spans = [item] + [a for a in alternatives if a["source"] == item["source"]]
    return "start_s" not in item or any(_overlaps(cand, s) for s in spans)


def candidates_of(sources):
    out = []
    for s in sources:
        media = s.get("media") or {}
        name = Path(media.get("ref") or s["source"]).name
        out.append({"name": name, "start_s": media.get("start_s"), "end_s": media.get("end_s"),
                    "cite": cite(s)})
    return out


def score(question, sources, k=K):
    """(recall, nDCG, candidates) over the top-`k` sources. Each gold item is credited
    once, to the first candidate that matches it, so a second hit adds nothing."""
    # Cut here, not by trusting the pipeline: a config without a selection cut returns
    # the whole search top-k, which would inflate recall@k.
    candidates = candidates_of(sources[:k])
    gold, alternatives = question["gold"], question.get("alt_gold", [])
    credited, dcg = set(), 0.0
    for rank, cand in enumerate(candidates, start=1):
        item = next((i for i, g in enumerate(gold)
                     if i not in credited and _matches(cand, g, alternatives)), None)
        if item is not None:
            credited.add(item)
            dcg += 1 / math.log2(rank + 1)
    # Ideal over the cutoff, not over what came back: a short list must not inflate it.
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(gold), k) + 1))
    return len(credited) / len(gold), dcg / ideal, candidates


def run_queries(path, questions):
    pipeline = pipeline_for(path)
    rows = []
    for q in questions:
        sources = run_query(pipeline, q["question"])["sources"]
        recall, ndcg, candidates = score(q, sources)
        rows.append({"id": q["id"], "category": q["category"], "question": q["question"],
                     "recall": recall, "ndcg": ndcg,
                     "retrieved": [c["cite"] for c in candidates]})
    return rows


def summarise(rows, metric="recall"):
    by_category = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r[metric])
    out = {c: round(sum(v) / len(v), 3) for c, v in by_category.items()}
    out["overall"] = round(sum(r[metric] for r in rows) / len(rows), 3)
    return out


METRIC_FILES = {f"recall@{K}": "recall.json", f"nDCG@{K}": "ndcg.json"}


def load_metrics(out):
    """Whatever metrics a run recorded; runs older than nDCG have recall only."""
    return {name: json.loads((out / f).read_text())
            for name, f in METRIC_FILES.items() if (out / f).exists()}


def new_run_dir(paths):
    label = "all" if set(paths) == set(PATHS) else "-".join(paths)
    out = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}_{label}"
    out.mkdir(parents=True)
    # Configs and questions change between runs, so a result is only readable next to its own.
    for path in paths:
        shutil.copy(CONFIGS / f"{path}.json", out / f"config_{path}.json")
    shutil.copy(QUESTIONS, out)
    return out


def latest_run_dir():
    runs = sorted(d for d in RESULTS.glob("*_*") if (d / "recall.json").exists())
    if not runs:
        raise SystemExit(f"no runs under {RESULTS}")
    return runs[-1]


def write_report(results, out):
    lines = ["# Retrieval recall and nDCG report", ""]
    for path, rows in results.items():
        lines += [f"## {PATHS[path]}", ""]
        by_category = defaultdict(list)
        for r in rows:
            by_category[r["category"]].append(r)
        for category, items in by_category.items():
            mean = sum(r["recall"] for r in items) / len(items)
            ndcg = sum(r["ndcg"] for r in items) / len(items)
            lines += [f"### {category} — recall {mean:.2f}, nDCG {ndcg:.2f}", ""]
            for r in items:
                mark = "correct" if r["recall"] == 1 else ("partial" if r["recall"] else "wrong")
                lines.append(f"- {r['id']} [{mark}, nDCG {r['ndcg']:.2f}] {r['question']}")
                lines.append(f"  retrieved: {'; '.join(r['retrieved']) or '(nothing)'}")
            lines.append("")
    (out / "report.md").write_text("\n".join(lines))


def _bars(ax, groups, colours, fig_size, dpi, cap_px, band_last=False):
    """Grouped columns on one axes: `groups` is [(label, [(path, value), ...])]."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    xmin, xmax, ymax = -0.6, len(groups) - 0.4, 1.08
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, ymax)
    # Pixel-true geometry: bar thickness is capped and the top corners are rounded in
    # screen pixels, so both have to be converted to data units for this axes size.
    px = dpi / 100
    box = ax.get_position()
    sx = box.width * fig_size[0] * dpi / (xmax - xmin)
    sy = box.height * fig_size[1] * dpi / ymax
    per_group = max(len(bars) for _, bars in groups)
    gap = 2 * px / sx
    bar = min(0.78 / per_group - gap, cap_px * px / sx)
    radius, radius_y = 4 * px / sx, 4 * px / sy

    if band_last:
        ax.axvspan(len(groups) - 1.5, xmax, color=_STYLE["band"], zorder=0, lw=0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.yaxis.grid(True, color=_STYLE["hairline"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, pad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")

    for j, (_, bars) in enumerate(groups):
        width = len(bars) * bar + (len(bars) - 1) * gap
        for i, (path, value) in enumerate(bars):
            x = j - width / 2 + i * (bar + gap)
            if value > 0:
                ax.add_patch(FancyBboxPatch(
                    (x, 0), bar, value, boxstyle=f"round,pad=0,rounding_size={radius}",
                    mutation_aspect=radius_y / radius, fc=colours[path], lw=0, zorder=2))
                # Square the baseline end: only the data end is rounded.
                ax.add_patch(Rectangle((x, 0), bar, min(value, radius_y), fc=colours[path],
                                       lw=0, zorder=2))
            ax.text(x + bar / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=_STYLE["muted"], zorder=3)
    # Baseline alignment, or a label with a descender ("speech") rides higher than the
    # rest. Any second row (n=) is drawn separately for the same reason.
    ax.set_xticks(range(len(groups)), [label for label, _ in groups], fontsize=9.5,
                  va="baseline")
    ax.tick_params(axis="x", pad=18)


_STYLE = {"surface": "#fcfcfb", "ink": "#0b0b0b", "muted": "#52514e",
          "hairline": "#e8e7e3", "band": "#f3f2ee"}
_COLOURS = {"text": "#2a78d6", "single": "#eb6834", "multi": "#1baf7a"}


def plot(metrics, out, overall_only=False):
    """`metrics` is {"recall@3": {path: {category: score}}, "nDCG@3": ...}. Draws one
    panel per metric by category to by_category.png, or with `overall_only` the
    overall scores of every metric side by side to overall@3.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = _STYLE["ink"], _STYLE["muted"], _STYLE["surface"]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    first = next(iter(metrics.values()))
    paths = [p for p in PATHS if p in first]
    dpi = 200

    # Counted from the run's own snapshot: the live file may have been relabelled since.
    # Older runs have none, and a wrong n is worse than no n. Snapshot order also sets
    # the category order.
    counts = defaultdict(int)
    if (out / "questions.jsonl").exists():
        for q in load_questions(out / "questions.jsonl"):
            counts[q.get("category") or q["modality"]] += 1  # runs before the rename
    total = sum(counts.values())

    def legend(fig, left, y):
        handles = [plt.Rectangle((0, 0), 1, 1, fc=_COLOURS[p], lw=0) for p in paths]
        fig.legend(handles, [PATHS[p] for p in paths], loc="upper left",
                   bbox_to_anchor=(left - 0.005, y), ncol=len(paths), frameon=False,
                   fontsize=9.5, handlelength=1.0, handleheight=1.0, columnspacing=1.8,
                   handletextpad=0.6)

    if overall_only:
        size, left = (7, 5.2), 0.12
        fig = plt.figure(figsize=size, dpi=dpi, facecolor=surface)
        ax = fig.add_axes([left, 0.14, 0.98 - left, 0.62], facecolor=surface)
        groups = [(name, [(p, scores[p].get("overall", 0.0)) for p in paths])
                  for name, scores in metrics.items()]
        _bars(ax, groups, _COLOURS, size, dpi, cap_px=48)
        ax.set_ylabel("score", fontsize=9.5, labelpad=10)
        title = " and ".join(metrics)
        fig.text(left, 0.93, title[0].upper() + title[1:], fontsize=15, fontweight="bold", color=ink)
        legend(fig, left, 0.89)
        fig.savefig(out / f"overall@{K}.png", dpi=dpi, facecolor=surface)
        plt.close(fig)
        return

    scored = {c for scores in first.values() for c in scores if c != "overall"}
    categories = [c for c in counts if c in scored] + sorted(scored - set(counts)) + ["overall"]
    # Laid out in inches so one panel (an old run) and two panels share the same spacing.
    header, plot_h, below, width = 1.35, 2.6, 0.75, 11
    size = (width, header + len(metrics) * (plot_h + below) + 0.1)
    left = 0.08
    fig = plt.figure(figsize=size, dpi=dpi, facecolor=surface)
    for k, (name, scores) in enumerate(metrics.items()):
        top = header + k * (plot_h + below)
        ax = fig.add_axes([left, 1 - (top + plot_h) / size[1], 0.98 - left, plot_h / size[1]],
                          facecolor=surface)
        groups = [(c, [(p, scores[p].get(c, 0.0)) for p in paths]) for c in categories]
        _bars(ax, groups, _COLOURS, size, dpi, cap_px=32, band_last=True)
        ax.set_ylabel(name, fontsize=9.5, labelpad=10)
        overall = ax.get_xticklabels()[-1]
        overall.set_fontweight("bold")
        overall.set_color(ink)
        under = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        for j, category in enumerate(categories):
            n = total if category == "overall" else counts.get(category)
            if counts and n:
                ax.text(j, -0.47 / plot_h, f"n={n}", transform=under, ha="center",
                        va="baseline", fontsize=8.5, color=muted)

    fig.text(left, 1 - 0.42 / size[1], f"Retrieval {' and '.join(metrics)} by question category",
             fontsize=15, fontweight="bold", color=ink)
    fig.text(left, 1 - 0.68 / size[1], f"Top {K} sources scored against gold · run {out.name}",
             fontsize=9.5, color=muted)
    legend(fig, left, 1 - 0.85 / size[1])
    fig.savefig(out / "by_category.png", dpi=dpi, facecolor=surface)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    choices = [*PATHS, "all"]
    ap.add_argument("--index", nargs="+", choices=choices, default=[],
                    help="re-index the dataset (collections are recreated)")
    ap.add_argument("--query", nargs="+", choices=choices, default=[],
                    help="run the question set into a new results/<timestamp>_<paths>/")
    ap.add_argument("--plot", nargs="?", const="latest", metavar="RUN_DIR",
                    help="redraw by_category.png of a run (default: the latest)")
    ap.add_argument("--overall", action="store_true",
                    help=f"with --plot: draw only the overall scores, to overall@{K}.png")
    ap.add_argument("--trace", action="store_true", help="send spans to Phoenix")
    args = ap.parse_args()
    set_enabled(args.trace)
    expand = lambda picked: list(PATHS) if "all" in picked else picked

    if args.index:
        docs = load_dataset()
        for path in expand(args.index):
            print(f"indexing [{PATHS[path]}]")
            run_index(pipeline_for(path), list(docs), recreate=True)

    if args.query:
        questions = load_questions()
        paths = expand(args.query)
        out = new_run_dir(paths)
        results = {}
        for path in paths:
            print(f"querying [{PATHS[path]}]")
            results[path] = run_queries(path, questions)
        metrics = {name: {path: summarise(rows, "recall" if f == "recall.json" else "ndcg")
                          for path, rows in results.items()}
                   for name, f in METRIC_FILES.items()}
        for name, f in METRIC_FILES.items():
            (out / f).write_text(json.dumps(metrics[name], indent=2) + "\n")
        write_report(results, out)
        plot(metrics, out)
        plot(metrics, out, overall_only=True)
        for path in results:
            print(f"{PATHS[path]}: " + ", ".join(
                f"{name} {metrics[name][path]['overall']}" for name in METRIC_FILES))
        print(f"results in {out}")
    elif args.plot:
        out = latest_run_dir() if args.plot == "latest" else Path(args.plot)
        plot(load_metrics(out), out, overall_only=args.overall)
        print(f"plotted {out / (f'overall@{K}.png' if args.overall else 'by_category.png')}")


if __name__ == "__main__":
    main()
