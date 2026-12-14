"""Measure and tune the KB search with a labelled question set.

Run it in the Rag folder, with Ollama running and the index built (python rag_pipeline.py --build):

    python tune_retrieval.py                       # score the current settings, find the best thresholds
    python tune_retrieval.py --sweep               # also try other search settings (a few minutes)
    python tune_retrieval.py --sweep --chunks      # also try other chunk sizes (rebuilds a temporary index)

eval_questions.json holds the test questions. Each has the KB article that should come first ("expect"),
optionally other acceptable articles ("also_ok"), or "expect": null for questions the KB does NOT cover
(the known gaps and off-topic questions), where the right behaviour is to suggest nothing.
Add real ticket text to it whenever you find a question that goes wrong.

Writes tuning_report.md (readable summary) and tuning_results.csv (every question, every candidate score).
Your real index, kb_articles.json and easy_steps_cache.json are never changed.
"""
import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import rag_pipeline as rp

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "eval_questions.json"
REPORT = HERE / "tuning_report.md"
RESULTS = HERE / "tuning_results.csv"
RERANK_GRID = [round(x * 0.05, 2) for x in range(1, 19)]      # 0.05 .. 0.90
SIM_GRID = [round(0.40 + x * 0.025, 3) for x in range(17)]      # 0.40 .. 0.80
FALSE_ACCEPT_COST = 2.0   # set with --false-accept-cost


def forced(c):
    """True if the pipeline would show this result regardless of score (an exact error-code hit).
    Works with both versions of rag_pipeline: newer ones report strong_code_match, older ones only code_match."""
    return bool(c["strong_code_match"]) if "strong_code_match" in c else bool(c.get("code_match"))


def current_bar():
    if hasattr(rp, "active_threshold"):
        return rp.active_threshold()
    return rp.MIN_RERANK if rp._get_ranker() else rp.MIN_SIMILARITY


def load_questions():
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for q in qs:
        q["ok"] = {q["expect"], *q.get("also_ok", [])} if q["expect"] else set()
    return qs


def run_search(qs):
    """Search every question once; keep all candidates so thresholds can be judged afterwards without re-running."""
    out, t0 = [], time.time()
    for q in qs:
        cands = rp.search_articles(q["q"], top=rp.RERANK_CANDIDATES)
        out.append({**q, "cands": cands})
    return out, (time.time() - t0) / max(len(qs), 1)


def judge(runs, bar, field):
    """Outcome of every question if the confidence bar were `bar` on `field` ('rerank' or 'similarity')."""
    res = {"correct": 0, "wrong": 0, "missed": 0, "rejected_ok": 0, "false_accept": 0, "n_in": 0, "n_out": 0}
    for r in runs:
        shown = [c for c in r["cands"] if forced(c) or (c[field] or 0) >= bar]
        if r["ok"]:
            res["n_in"] += 1
            if not shown:
                res["missed"] += 1
            elif shown[0]["kb"] in r["ok"]:
                res["correct"] += 1
            else:
                res["wrong"] += 1
        else:
            res["n_out"] += 1
            res["false_accept" if shown else "rejected_ok"] += 1
    res["answer_rate"] = res["correct"] / max(res["n_in"], 1)            # in-KB questions answered with the right article
    res["reject_rate"] = res["rejected_ok"] / max(res["n_out"], 1)       # gap/off-topic questions correctly given nothing
    res["balanced"] = (res["answer_rate"] + res["reject_rate"]) / 2
    # Net value in questions: each right answer +1, each wrong article -1, each article shown for a question
    # the KB does not cover -FALSE_ACCEPT_COST (a confident wrong fix is worse than "no article yet").
    res["net"] = res["correct"] - res["wrong"] - FALSE_ACCEPT_COST * res["false_accept"]
    return res


def best_bar(runs, field, grid):
    """Highest net value; ties go to the higher (safer) bar."""
    scored = [(b, judge(runs, b, field)) for b in grid]
    return max(scored, key=lambda x: (x[1]["net"], -x[1]["wrong"], x[0])), scored


def ranking_quality(runs):
    """Threshold-free: is the right article first / in the top 3?"""
    ins = [r for r in runs if r["ok"]]
    hit1 = sum(1 for r in ins if r["cands"] and r["cands"][0]["kb"] in r["ok"])
    hit3 = sum(1 for r in ins if any(c["kb"] in r["ok"] for c in r["cands"][:3]))
    mrr = sum(next((1 / i for i, c in enumerate(r["cands"], 1) if c["kb"] in r["ok"]), 0) for r in ins)
    n = max(len(ins), 1)
    return {"hit1": hit1 / n, "hit3": hit3 / n, "mrr": mrr / n}


def evaluate(qs, label):
    runs, secs = run_search(qs)
    field = "rerank" if rp._get_ranker() else "similarity"
    (bar, res), table = best_bar(runs, field, RERANK_GRID if field == "rerank" else SIM_GRID)
    return {"label": label, "runs": runs, "field": field, "bar": bar, "res": res, "table": table,
            "rank": ranking_quality(runs), "current": judge(runs, current_bar(), field), "secs": secs}


def reset_caches():
    rp._store = rp._bm25 = None


def set_params(**kw):
    for k, v in kw.items():
        setattr(rp, k, v)
    reset_caches()


def score_spread(runs, field):
    """Score of the right article vs the best score on questions that should get nothing."""
    right = [next((c[field] for c in r["cands"] if c["kb"] in r["ok"]), None) for r in runs if r["ok"]]
    gaps = [max((c[field] or 0 for c in r["cands"]), default=0) for r in runs if not r["ok"]]
    right = sorted(x for x in right if x is not None)
    pct = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")
    return (f"right article: lowest {right[0]:.2f}, 10th percentile {pct(right, .1):.2f}, median {pct(right, .5):.2f}  |  "
            f"best wrong match on gap/off-topic questions: median {pct(sorted(gaps), .5):.2f}, highest {max(gaps):.2f}")


def write_report(main, sweep_rows):
    f, res = main["field"], main["res"]
    cur = main["current"]
    L = [f"# Retrieval tuning report", "",
         f"{len(main['runs'])} test questions ({cur['n_in']} covered by the KB, {cur['n_out']} gaps or off-topic). "
         f"Reranker: {'on (' + rp.RERANK_MODEL + ')' if f == 'rerank' else 'off'}. "
         f"Average search time {main['secs'] * 1000:.0f} ms per question.", "",
         "## Ranking (no threshold)", "",
         f"- Right article first: {main['rank']['hit1']:.0%}",
         f"- Right article in the top 3: {main['rank']['hit3']:.0%}",
         f"- Mean reciprocal rank: {main['rank']['mrr']:.2f}", "",
         "## Confidence bar", "",
         f"Score spread on `{f}`: {score_spread(main['runs'], f)}", "",
         f"Best bar = highest net value: +1 per right answer, -1 per wrong article, "
         f"-{FALSE_ACCEPT_COST:g} per article shown for a question the KB does not cover. "
         f"Misses still show a dashed \"Possible match\" on the agent screen, so they cost less than wrong fixes.", "",
         "| Bar | In-KB answered correctly | Wrong article shown | Missed (nothing shown) | Gaps/off-topic correctly empty | Net |",
         "| --- | --- | --- | --- | --- | --- |"]
    for b, r in main["table"]:
        mark = " **(best)**" if b == main["bar"] else (" (current)" if abs(b - current_bar()) < 1e-9 else "")
        L.append(f"| {b}{mark} | {r['correct']}/{r['n_in']} | {r['wrong']} | {r['missed']} | {r['rejected_ok']}/{r['n_out']} | {r['net']:g} |")
    const = "MIN_RERANK" if f == "rerank" else "MIN_SIMILARITY"
    L += ["", f"**Current bar {current_bar()}:** {cur['correct']}/{cur['n_in']} answered correctly, "
              f"{cur['false_accept']}/{cur['n_out']} gap/off-topic questions wrongly given an article.",
          f"**Recommended:** `{const} = {main['bar']}` — {res['correct']}/{res['n_in']} answered correctly, "
          f"{res['false_accept']}/{res['n_out']} wrongly given an article.", ""]
    if sweep_rows:
        L += ["## Other settings", "", "Each row re-runs every question. Best bar is chosen per row.", "",
              "| Setting | First | Top 3 | Best bar | Answered correctly | Gaps correctly empty | Net | ms/question |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s in sorted(sweep_rows, key=lambda s: (-s["res"]["net"], -s["rank"]["hit1"], s["secs"])):
            r = s["res"]
            L.append(f"| {s['label']} | {s['rank']['hit1']:.0%} | {s['rank']['hit3']:.0%} | {s['bar']} | "
                     f"{r['correct']}/{r['n_in']} | {r['rejected_ok']}/{r['n_out']} | {r['net']:g} | {s['secs'] * 1000:.0f} |")
        L.append("")
    L += ["## Questions that go wrong at the recommended bar", ""]
    for r in main["runs"]:
        shown = [c for c in r["cands"] if forced(c) or (c[f] or 0) >= main["bar"]]
        top = r["cands"][0] if r["cands"] else None
        tops = f"{top['kb']} ({f} {top[f] or 0:.2f})" if top else "nothing"
        if r["ok"] and (not shown or shown[0]["kb"] not in r["ok"]):
            right = next((c for c in r["cands"] if c["kb"] in r["ok"]), None)
            rs = f"{right['kb']} scored {right[f] or 0:.2f}" if right else "right article not in candidates"
            L.append(f"- **{'missed' if not shown else 'wrong'}** ({r['type']}): \"{r['q']}\" — top was {tops}; {rs}")
        elif not r["ok"] and shown:
            L.append(f"- **false accept** ({r['type']}): \"{r['q']}\" — showed {shown[0]['kb']} ({f} {shown[0][f] or 0:.2f})")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_csv(main):
    with RESULTS.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["question", "type", "expected", "rank", "kb", "similarity", "keyword", "rerank", "code_match",
                    "strong_code_match", "is_right"])
        for r in main["runs"]:
            for i, c in enumerate(r["cands"], 1):
                w.writerow([r["q"], r["type"], r["expect"] or "", i, c["kb"], c["similarity"], c["keyword"], c["rerank"],
                            c.get("code_match"), c.get("strong_code_match"), c["kb"] in r["ok"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", action="store_true", help="also try other FETCH_CHUNKS, RERANK_CANDIDATES and RRF_K values")
    ap.add_argument("--chunks", action="store_true", help="with --sweep: also try other chunk sizes (temporary index)")
    ap.add_argument("--rerank-models", default="",
                    help="with --sweep: comma-separated FlashRank models to compare, e.g. "
                         "ms-marco-TinyBERT-L-2-v2,ms-marco-MiniLM-L-12-v2,rank-T5-flan")
    ap.add_argument("--false-accept-cost", type=float, default=FALSE_ACCEPT_COST,
                    help="how many right answers one wrong suggestion on an uncovered question is worth losing (default 2)")
    args = ap.parse_args()
    globals()["FALSE_ACCEPT_COST"] = args.false_accept_cost

    qs = load_questions()
    print(f"{len(qs)} questions. Scoring current settings...")
    main_run = evaluate(qs, "current")
    print(f"  first {main_run['rank']['hit1']:.0%}, top-3 {main_run['rank']['hit3']:.0%}, best bar {main_run['bar']}")

    rows = []
    if args.sweep:
        orig = {k: getattr(rp, k) for k in ("FETCH_CHUNKS", "RERANK_CANDIDATES", "RRF_K", "RERANK_MODEL",
                                           "CHUNK_SIZE", "CHUNK_OVERLAP", "PERSIST_DIR", "ARTICLES_FILE",
                                           "EASY_STEPS_FILE", "_articles", "_ranker")}
        try:
            for fetch in (10, 20, 40):
                for cands in (5, 8, 12):
                    for k in (20, 60):
                        set_params(FETCH_CHUNKS=fetch, RERANK_CANDIDATES=cands, RRF_K=k)
                        label = f"fetch {fetch}, rerank top {cands}, RRF k {k}"
                        print("  " + label)
                        rows.append(evaluate(qs, label))
            set_params(**{k: orig[k] for k in ("FETCH_CHUNKS", "RERANK_CANDIDATES", "RRF_K")})
            for model in [m.strip() for m in args.rerank_models.split(",") if m.strip()]:
                set_params(RERANK_MODEL=model, _ranker=None)
                print(f"  reranker {model}")
                rows.append(evaluate(qs, f"reranker {model}"))
            set_params(RERANK_MODEL=orig["RERANK_MODEL"], _ranker=orig["_ranker"])
            if args.chunks:
                tmp = Path(tempfile.mkdtemp(prefix="kb_tune_"))
                try:
                    for size, overlap in ((500, 100), (900, 150), (1400, 200), (4000, 0)):
                        # Build into a temporary folder so the real index and caches are untouched.
                        set_params(CHUNK_SIZE=size, CHUNK_OVERLAP=overlap, PERSIST_DIR=tmp / f"store_{size}",
                                   ARTICLES_FILE=tmp / f"articles_{size}.json", EASY_STEPS_FILE=tmp / "steps.json")
                        print(f"  chunk size {size} (building temporary index)")
                        rp.build_index()
                        rp._articles = None
                        rows.append(evaluate(qs, f"chunk {size}/{overlap}" + (" (whole article)" if size >= 4000 else "")))
                finally:
                    reset_caches()
                    shutil.rmtree(tmp, ignore_errors=True)       # may fail on Windows while Chroma holds files; harmless
        finally:
            set_params(**orig)

    write_report(main_run, rows)
    write_csv(main_run)
    print(f"\nWrote {REPORT.name} and {RESULTS.name}")
    const = "MIN_RERANK" if main_run["field"] == "rerank" else "MIN_SIMILARITY"
    r = main_run["res"]
    print(f"Recommended {const} = {main_run['bar']}  ({r['correct']}/{r['n_in']} answered correctly, "
          f"{r['false_accept']}/{r['n_out']} gap/off-topic questions wrongly given an article)")


if __name__ == "__main__":
    main()
