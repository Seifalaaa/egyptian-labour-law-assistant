"""All evaluation scripts in one file, one subcommand per evaluation:

  retrieval  step 2: BM25 / multilingual-e5-base / bge-m3 / hybrid on the evaluation set
  rerank     step 3: bge-reranker-v2-m3 on top of bge-m3, and the dynamic-k experiment
  finetuned  step 4: fine-tuned embedding models vs base bge-m3 (with and without the re-ranker)
  answers    run the answering pipeline on a question set and score the answers (uses the LLM)
  compare    compare two prompt versions from the cached answers (no API calls)

Usage:  python scripts/evaluate.py retrieval
        python scripts/evaluate.py rerank
        python scripts/evaluate.py finetuned [--questions data/user_questions.csv] [--models ...] [--no-rerank]
        python scripts/evaluate.py answers --llm fake --questions data/evaluation_questions.csv
        python scripts/evaluate.py answers --llm gemini --judge            # data/user_questions.csv
        python scripts/evaluate.py compare [--old v1] [--new v2]
        python scripts/evaluate.py <subcommand> --help

Each section below starts with the full description of its evaluation.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from finetune import split
from rag import (DEFAULT_GEMINI_MODEL, DEFAULT_K, DEFAULT_RETRIEVER, PIPELINE_NOTES, PROMPT_VERSION, RERANKER, RETRIEVERS, ROOT,
                 SCOPE_ARTICLE, Answerer, BM25Retriever, DenseEncoder, DenseRetriever, HybridRRF, QuotaExceeded,
                 Reranker, Retriever, available_dense_models, bm25_tokens, build_chunks, load_articles, make_llm)



# ================================================================================ retrieval
# Step 2: compare retrieval methods on the evaluation set.
#
# Methods: BM25, multilingual-e5-base, bge-m3, hybrid (RRF of BM25 + the better embedding model,
# chosen by mean Recall@3 over all in-scope questions, ties broken by MRR).
#
# Index configurations (each later one adds a fix to the previous):
#   baseline         - the index as first evaluated
#   +stopword fix    - [evaluation-informed] "عن بعد" kept as one BM25 token (BM25/hybrid only)
#   +penalty titles  - [evaluation-informed] penalty articles carry the titles of the sections of the
#                      articles they cite  (= the final index)
#
# Metrics (out-of-scope questions excluded), at article level:
#   Hit@k     = at least one correct article in the top k
#   Recall@k  = correct articles in top k / min(k, number of correct articles)
#   P-Hit@1   = the top-1 article is the *primary* article (first one listed in the row)
#   MRR       = mean of 1 / rank of the primary article in the full ranking

KS = (1, 3, 5, 10)
TYPES = ("formal", "colloquial", "multi")
OUT = ROOT / "results"
METRIC_KEYS = [f"Hit@{k}" for k in KS] + [f"R@{k}" for k in KS] + ["P-Hit@1", "MRR"]
CONFIGS = {  # name: (phrase_fix, penalty_refs)
    "baseline": (False, False),
    "+stopword fix": (True, False),
    "+penalty titles (final)": (True, True),
}
FINAL = "+penalty titles (final)"


def load_eval(include_out_of_scope=False):
    rows = list(csv.DictReader(open(ROOT / "data" / "evaluation_questions.csv", encoding="utf-8-sig")))
    for r in rows:
        r["gold"] = [g for g in r["expected_articles"].split(";") if g]
    return rows if include_out_of_scope else [r for r in rows if r["type"] in TYPES]


def question_metrics(ranking, gold):
    ids = [aid for aid, _ in ranking]
    m = {}
    for k in KS:
        found = len(set(ids[:k]) & set(gold))
        m[f"Hit@{k}"] = float(found > 0)
        m[f"R@{k}"] = found / min(k, len(gold))
    m["P-Hit@1"] = float(ids[0] == gold[0])
    m["MRR"] = 1.0 / (ids.index(gold[0]) + 1) if gold[0] in ids else 0.0
    m["primary_rank"] = ids.index(gold[0]) + 1 if gold[0] in ids else None
    return m


def aggregate(per_q, rows, subset):
    sel = [per_q[r["id"]] for r in rows if subset == "all" or r["type"] == subset]
    return {"n": len(sel), **{k: sum(m[k] for m in sel) / len(sel) for k in METRIC_KEYS}}


def md_table(table, cols, first=("method", "subset")):
    lines = ["| " + " | ".join(first + tuple(cols)) + " |", "|" + "---|" * (len(first) + len(cols))]
    for t in table:
        lines.append("| " + " | ".join(str(t[f]) for f in first) + " | " + " | ".join(
            str(t[c]) if c == "n" else f"{t[c]:.2f}" for c in cols) + " |")
    return lines


def run_retrieval():
    rows = load_eval()
    articles = {a["id"]: a for a in load_articles()}
    encoders = {}
    for name in ("e5-base", "bge-m3"):
        t = time.time()
        encoders[name] = DenseEncoder(name)
        print(f"loaded {name} in {time.time() - t:.0f}s")

    results = {}  # (config, method) -> {"rank": {qid: ranking}, "pq": {qid: metrics}}
    info = {}
    for cfg, (phrase_fix, penalty_refs) in CONFIGS.items():
        chunks = build_chunks(penalty_refs=penalty_refs)
        bm25 = BM25Retriever(chunks, phrase_fix=phrase_fix)
        dense = {n: DenseRetriever(e, chunks) for n, e in encoders.items()}
        for n, d in dense.items():
            info[(cfg, n)] = f"{d.n_truncated} chunks truncated at {d.max_len} tokens, {d.n_encoded} newly encoded"
        rets = {"BM25": bm25, **dense}
        if cfg == "baseline":  # choose the better embedding model once, on the original index
            tmp = {n: {r["id"]: question_metrics(d.rank(r["question"]), r["gold"]) for r in rows}
                   for n, d in dense.items()}
            better = max(tmp, key=lambda n: (aggregate(tmp[n], rows, "all")["R@3"],
                                             aggregate(tmp[n], rows, "all")["MRR"]))
        rets[f"Hybrid (BM25+{better})"] = HybridRRF([bm25, dense[better]])
        for m, r in rets.items():
            rk = {q["id"]: r.rank(q["question"]) for q in rows}
            results[(cfg, m)] = {"rank": rk, "pq": {q["id"]: question_metrics(rk[q["id"]], q["gold"]) for q in rows}}
        print(cfg, "done")

    methods = ["BM25", "e5-base", "bge-m3", f"Hybrid (BM25+{better})"]
    chunks = build_chunks()

    # ---------------------------------------------------------------- tables
    main = [{"method": m, "subset": s, **aggregate(results[(FINAL, m)]["pq"], rows, s)}
            for m in methods for s in TYPES + ("all",)]
    before_after = [{"method": m, "index": cfg, **aggregate(results[(cfg, m)]["pq"], rows, s), "subset": s}
                    for m in methods for cfg in CONFIGS for s in ("colloquial", "formal", "all")
                    if not (cfg == "+stopword fix" and m in ("e5-base", "bge-m3"))]  # dense unaffected
    OUT.mkdir(exist_ok=True)
    with open(OUT / "retrieval_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "method", "subset", "n"] + METRIC_KEYS)
        w.writeheader()
        for (cfg, m) in results:
            for s in TYPES + ("all",):
                a = aggregate(results[(cfg, m)]["pq"], rows, s)
                w.writerow({"index": cfg, "method": m, "subset": s,
                            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}})
    json.dump({m: {q: results[(FINAL, m)]["rank"][q][:20] for q in results[(FINAL, m)]["rank"]} for m in methods},
              open(OUT / "retrieval_rankings_top20.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({f"{c} | {m}": v["pq"] for (c, m), v in results.items()},
              open(OUT / "retrieval_per_question.json", "w", encoding="utf-8"), indent=1)

    # ---------------------------------------------------------------- report
    def short(aid):
        a = articles[aid]
        title = (a.get("section") or a.get("chapter") or a.get("book") or {}).get("title", "إصدار")
        return f"{aid.replace('labour-', 'م')} ({title})"

    cols = ["n"] + METRIC_KEYS
    md = ["# Step 2 - retrieval comparison", "",
          f"{len(rows)} in-scope questions (out-of-scope excluded), {len(chunks)} chunks "
          f"(article 1 split into {sum(c['article_id'] == 'labour-1' for c in chunks)} terms). "
          f"Better embedding model by mean R@3 on the original index: **{better}**. "
          f"R@1 equals Hit@1 by definition.", "",
          f"## Results on the final index ({FINAL})", ""] + md_table(main, cols) + [
          "", "## Before / after the two evaluation-informed fixes", "",
          "Both fixes were found by inspecting failures on this evaluation set, so the 'after' numbers are "
          "optimistic: the evaluation set was used to choose them. Dense models are unaffected by the "
          "stopword fix, so they have no '+stopword fix' row.", ""] + md_table(
          before_after, ["n", "Hit@1", "Hit@3", "Hit@10", "R@3", "R@10", "P-Hit@1", "MRR"],
          first=("method", "index", "subset")) + ["", "### Questions whose primary-article rank changed", ""]
    for m in methods:
        steps = list(CONFIGS) if m.startswith(("BM25", "Hybrid")) else ["baseline", FINAL]
        for prev, cur in zip(steps, steps[1:]):
            ch = [(r["id"], results[(prev, m)]["pq"][r["id"]]["primary_rank"],
                   results[(cur, m)]["pq"][r["id"]]["primary_rank"]) for r in rows]
            ch = [c for c in ch if c[1] != c[2]]
            md.append(f"- **{m}**, {prev} -> {cur}: " + (", ".join(f"{q} {x}->{y}" for q, x, y in ch) or "no change"))
    md += ["", "Model notes: " + "; ".join(f"{m} [{c}]: {v}" for (c, m), v in info.items() if c == FINAL), "",
           "## Failures on the final index (primary article not in the top 3)", ""]
    for m in methods:
        pq, rk = results[(FINAL, m)]["pq"], results[(FINAL, m)]["rank"]
        fails = [r for r in rows if (pq[r["id"]]["primary_rank"] or 999) > 3]
        md.append(f"### {m} - {len(fails)} failures")
        for r in fails:
            top = ", ".join(short(a) for a, _ in rk[r["id"]][:3])
            md.append(f"- **{r['id']}** ({r['type']}) {r['question']}  \n  primary {short(r['gold'][0])} "
                      f"at rank {pq[r['id']]['primary_rank']}; top-3: {top}")
        md.append("")
    (OUT / "retrieval_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:60]))

# ================================================================================ rerank
# Step 3: re-ranker on top of bge-m3, then the dynamic-k experiment.
#
# Pipeline: bge-m3 (final index) top-20 articles -> BAAI/bge-reranker-v2-m3 scores each
# (question, best-matching chunk of the article) pair -> articles re-sorted by re-ranker score.
# Final ranking for rank metrics = the 20 re-ranked articles followed by bge-m3 ranks 21+.
#
# Dynamic k: keep every re-ranked article with score > t (at least 1, at most 10).
#   - per question: P = correct kept / kept, R = correct kept / all correct, F1 = 2PR/(P+R)
#   - t is tuned to maximise mean per-question F1 over the 35 in-scope questions
#     (ties: the median of the tied thresholds)
#   - in-sample (tuned and scored on the same 35 questions: optimistic) and leave-one-out
#     (each question scored with a threshold tuned on the other 34: the honest number)
#   - compared with fixed top-k (k = 1, 3, 5, 10), with and without the re-ranker
#   - out-of-scope questions reported separately, plus an "allow 0" variant that may return nothing
# Scores are cached in index/rerank_cache.json (key = model + query + passage), so re-runs and later
# experiments (e.g. query rewriting) only score new pairs.

POOL = 20
MIN_K, MAX_K = 1, 10


def rerank_all(rows, dense, reranker):
    """qid -> {"bge": full bge-m3 ranking, "pool": [(article_id, rerank_score)] sorted desc}"""
    out = {}
    for i, r in enumerate(rows, 1):
        bge = dense.rank(r["question"])
        best_chunk = dense.best_chunk_per_article(r["question"])
        cands = [aid for aid, _ in bge[:POOL]]
        scores = reranker.score(r["question"], [best_chunk[a] for a in cands])
        out[r["id"]] = {"bge": bge, "pool": sorted(zip(cands, scores), key=lambda x: -x[1])}
        print(f"\r{i}/{len(rows)} questions re-ranked", end="", flush=True)
    print()
    return out


def full_ranking(res):
    head = [a for a, _ in res["pool"]]
    return [(a, 0.0) for a in head] + [x for x in res["bge"] if x[0] not in head]


# ------------------------------------------------------------------------- dynamic k
def select(pool, t, min_k=MIN_K, max_k=MAX_K):
    keep = [a for a, s in pool if s > t][:max_k]
    return keep if len(keep) >= min_k else [a for a, _ in pool[:min_k]]


def prf(keep, gold):
    found = len(set(keep) & set(gold))
    p = found / len(keep) if keep else 0.0  # returning nothing for an in-scope question counts as a miss
    r = found / len(gold)
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "k": len(keep)}


def mean_prf(items):
    return {m: sum(x[m] for x in items) / len(items) for m in ("P", "R", "F1", "k")} if items else {}


def tune(pools, golds, qids, min_k=MIN_K):
    cands = sorted({s for q in qids for _, s in pools[q]} | {-1.0})
    f1 = {t: mean_prf([prf(select(pools[q], t, min_k), golds[q]) for q in qids])["F1"] for t in cands}
    best = max(f1.values())
    tied = [t for t in cands if abs(f1[t] - best) < 1e-12]
    return statistics.median_low(tied), best


def run_rerank():
    rows_all = load_eval(include_out_of_scope=True)
    rows = [r for r in rows_all if r["type"] in TYPES]
    golds = {r["id"]: r["gold"] for r in rows_all}
    t0 = time.time()
    dense = DenseRetriever(DenseEncoder("bge-m3"), build_chunks())
    reranker = Reranker()
    print(f"models loaded in {time.time() - t0:.0f}s; scoring {len(rows_all)} x {POOL} pairs")
    t0 = time.time()
    res = rerank_all(rows_all, dense, reranker)
    print(f"re-ranking took {time.time() - t0:.0f}s")
    pools = {q: v["pool"] for q, v in res.items()}

    # ---------------------------------------------------------------- 1. rank metrics
    pq_bge = {r["id"]: question_metrics(res[r["id"]]["bge"], r["gold"]) for r in rows}
    pq_rr = {r["id"]: question_metrics(full_ranking(res[r["id"]]), r["gold"]) for r in rows}
    rank_table = [{"method": m, "subset": s, **aggregate(pq, rows, s)}
                  for m, pq in (("bge-m3", pq_bge), ("bge-m3 + re-ranker", pq_rr)) for s in TYPES + ("all",)]
    in_pool = sum(r["gold"][0] in [a for a, _ in pools[r["id"]]] for r in rows)

    # ---------------------------------------------------------------- 2. dynamic k
    qids = [r["id"] for r in rows]
    t_in, _ = tune(pools, golds, qids)
    loo_t, loo = {}, {}
    for q in qids:
        t, _ = tune(pools, golds, [x for x in qids if x != q])
        loo_t[q], loo[q] = t, prf(select(pools[q], t), golds[q])
    variants = {
        f"dynamic, t={t_in:.3f} tuned in-sample (optimistic)": {q: prf(select(pools[q], t_in), golds[q]) for q in qids},
        "dynamic, leave-one-out threshold (honest)": loo,
    }
    for k in (1, 3, 5, 10):
        variants[f"fixed top-{k}, re-ranked"] = {q: prf([a for a, _ in pools[q][:k]], golds[q]) for q in qids}
    for k in (1, 3, 5):
        variants[f"fixed top-{k}, bge-m3 only"] = {q: prf([a for a, _ in res[q]["bge"][:k]], golds[q]) for q in qids}
    dyn_table = [{"method": m, "subset": s, "n": len(sel),
                  **mean_prf([v[r["id"]] for r in rows if r["id"] in sel])}
                 for m, v in variants.items() for s in TYPES + ("all",)
                 for sel in [[r["id"] for r in rows if s == "all" or r["type"] == s]]]

    # threshold curve (in-scope) + out-of-scope behaviour with "allow 0"
    oos = [r for r in rows_all if r["type"] == "out_of_scope" and not r["gold"]]
    curve = []
    for t in sorted({0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, round(t_in, 3)}):
        m = mean_prf([prf(select(pools[q], t), golds[q]) for q in qids])
        empty_in = sum(not select(pools[q], t, min_k=0) for q in qids)
        empty_oos = sum(not select(pools[r["id"]], t, min_k=0) for r in oos)
        curve.append({"t": t, **m, "in-scope empty (allow 0)": empty_in, "out-of-scope empty (allow 0)": empty_oos})
    top1 = {r["id"]: pools[r["id"]][0][1] for r in rows_all}
    in_top1 = sorted(top1[q] for q in qids)

    # ---------------------------------------------------------------- report
    json.dump({q: {"bge_top20": res[q]["bge"][:POOL], "reranked": pools[q]} for q in res},
              open(OUT / "rerank_scores.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["n"] + METRIC_KEYS
    md = ["# Step 3 - re-ranker and dynamic k", "",
          f"Pool: bge-m3 top-{POOL} on the final index. Re-ranker: `{RERANKER}` (sigmoid score in [0, 1]); "
          f"each article is represented by its best-matching chunk. "
          f"The primary article is in the pool for {in_pool}/{len(rows)} in-scope questions, "
          f"which caps P-Hit@1 at {in_pool / len(rows):.2f}.", "",
          "## Rank metrics (in-scope questions)", ""] + md_table(rank_table, cols) + [
          "", "## Dynamic k vs fixed top-k (in-scope questions)", "",
          f"Dynamic: keep articles with re-ranker score > t, at least {MIN_K}, at most {MAX_K}. "
          "P, R, F1 are per-question then averaged; k = mean number of articles returned. "
          f"Leave-one-out thresholds ranged {min(loo_t.values()):.3f}-{max(loo_t.values()):.3f}.", ""] + md_table(
          dyn_table, ["n", "P", "R", "F1", "k"]) + [
          "", "## Threshold curve (all 35 in-scope; min 1 / max 10)", "",
          "Last two columns: the 'allow 0' variant (no minimum) - how many in-scope questions would wrongly "
          f"get no article, and how many of the {len(oos)} out-of-scope questions with no answer correctly get none.",
          ""] + md_table(curve, ["P", "R", "F1", "k", "in-scope empty (allow 0)", "out-of-scope empty (allow 0)"],
                         first=("t",)) + [
          "", "## Out-of-scope questions", "",
          f"In-scope top-1 re-ranker scores: min {in_top1[0]:.3f}, median {statistics.median(in_top1):.3f}, "
          f"max {in_top1[-1]:.3f}.", ""]
    for r in rows_all:
        if r["type"] == "out_of_scope":
            p = pools[r["id"]]
            md.append(f"- **{r['id']}** {r['question']} - top-1 {p[0][0]} score {p[0][1]:.3f}; "
                      f"returned with t={t_in:.3f}: {len(select(p, t_in))} article(s)"
                      + (f"; gold {r['gold'][0]} at re-ranked position "
                         f"{[a for a, _ in p].index(r['gold'][0]) + 1 if r['gold'][0] in [a for a, _ in p] else 'not in pool'}"
                         if r["gold"] else ""))
    md += ["", "## Per question (in-scope): primary-article rank bge-m3 -> re-ranked, articles kept by dynamic k", ""]
    for r in rows:
        md.append(f"- {r['id']} ({r['type']}): {pq_bge[r['id']]['primary_rank']} -> {pq_rr[r['id']]['primary_rank']}; "
                  f"kept {select(pools[r['id']], t_in)} (gold {r['gold']})")
    (OUT / "rerank_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

# ================================================================================ finetuned
# Step 4 evaluation: fine-tuned embedding models vs base bge-m3 on a question set that was never used in
# training or in generating the training data: the 40 evaluation questions (default) or the team's 20
# held-out questions (--questions data/user_questions.csv).
#
# Models: bge-m3 (base) + every fine-tuned folder in models/ (e.g. bge-m3-ft-all, bge-m3-ft-synthetic).
# For each: the embedding alone, and embedding top-20 -> bge-reranker-v2-m3 (same pipeline as step 3).
# Reported per question type (formal, colloquial, multi, all) - formal included to check that
# fine-tuning did not hurt it - plus:
#   - Pool@20: primary article within the top 20 (what the re-ranker can reach)
#   - trained vs held-out: questions whose primary article was among the 31 articles held out of all
#     training pairs (only 3 questions: q04, q27, q29 - indicative only)
#   - per-question primary rank changes, with each colloquial/multi question's word overlap with its gold
#     articles' colloquial rewrite (the file shares an author with the evaluation questions)
# Output: results/finetune_results_<question file>.md / .csv / _per_question.json

COLS = ["Hit@1", "Hit@3", "Hit@10", "R@3", "R@10", "P-Hit@1", "MRR", "Pool@20"]


def overlap_with_colloquial(rows):
    """share of each question's content words found in its gold articles' colloquial rewrite / original text"""
    col = {a["id"]: a["colloquial_text"] for a in
           json.load(open(ROOT / "data" / "labour_law_colloquial.json", encoding="utf-8"))["articles"]}
    org = {a["id"]: a["text"] for a in load_articles()}
    out = {}
    for r in rows:
        q = set(bm25_tokens(r["question"]))
        if not q or not r["gold"]:
            continue
        c = set().union(*[set(bm25_tokens(col[g])) for g in r["gold"]])
        o = set().union(*[set(bm25_tokens(org[g])) for g in r["gold"]])
        out[r["id"]] = (len(q & c) / len(q), len(q & o) / len(q))
    return out


def load_inscope_questions(path):
    """In-scope questions (formal / colloquial / multi) with their gold articles, primary first."""
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        r["gold"] = [g for g in r["expected_articles"].split(";") if g]
    return [r for r in rows if r["type"] in TYPES and r["gold"]]


CAVEAT = {
    "evaluation_questions": (
        "**Data caveat:** `data/labour_law_colloquial.json` was generated by the same AI assistant that wrote "
        "these evaluation questions, so wording may overlap with the colloquial test questions. Colloquial and multi "
        "questions share on average 47% of their content words with their gold articles' colloquial rewrite, "
        "vs 27% with the original text. The `-ft-synthetic` model is trained only on Gemini-generated questions "
        "(Gemini never saw the evaluation questions) and is the comparison without that overlap."),
    "user_questions": (
        "**About this set:** 20 questions written by the team (10 formal, 10 colloquial), a held-out test set: "
        "nothing was tuned on it, and it shares no author with the colloquial rewrite or the synthetic questions. "
        "14 of its 17 gold articles also appear in the 40 evaluation questions."),
}


def run_finetuned():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "data" / "evaluation_questions.csv"))
    ap.add_argument("--models", help="comma-separated; default: bge-m3 + all fine-tuned models in models/")
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()
    models = args.models.split(",") if args.models else \
        ["bge-m3"] + [m for m in available_dense_models() if m.startswith("bge-m3-ft")]
    qpath = Path(args.questions)
    tag = qpath.stem
    rows = load_inscope_questions(qpath)
    types = [t for t in TYPES if any(r["type"] == t for r in rows)]
    chunks = build_chunks()
    held_out = split([])[2]
    reranker = None if args.no_rerank else Reranker()

    per_q, table, ranks = {}, [], {}
    for name in models:
        t = time.time()
        dense = DenseRetriever(DenseEncoder(name), chunks)
        variants = {name: {r["id"]: dense.rank(r["question"]) for r in rows}}
        if reranker:
            res = rerank_all(rows, dense, reranker)
            variants[f"{name} + re-ranker"] = {q: full_ranking(v) for q, v in res.items()}
        for vname, rankings in variants.items():
            pq = {}
            for r in rows:
                m = question_metrics(rankings[r["id"]], r["gold"])
                m["Pool@20"] = float(m["primary_rank"] is not None and m["primary_rank"] <= POOL)
                pq[r["id"]] = m
            per_q[vname] = pq
            ranks[vname] = {q: m["primary_rank"] for q, m in pq.items()}
            for subset in tuple(types) + ("all",):
                sel = [pq[r["id"]] for r in rows if subset == "all" or r["type"] == subset]
                table.append({"method": vname, "subset": subset, "n": len(sel),
                              **{k: sum(m[k] for m in sel) / len(sel) for k in COLS}})
            for grp, keep in (("primary trained", lambda r: r["gold"][0] not in held_out),
                              ("primary held out", lambda r: r["gold"][0] in held_out)):
                sel = [pq[r["id"]] for r in rows if keep(r)]
                table.append({"method": vname, "subset": grp, "n": len(sel),
                              **{k: sum(m[k] for m in sel) / len(sel) for k in COLS}})
        print(f"{name}: done in {time.time() - t:.0f}s (passages encoded now: {dense.n_encoded})", flush=True)

    ov = overlap_with_colloquial(rows)
    out = [f"# Fine-tuned embedding models vs base bge-m3: {qpath.name}", "",
           f"{len(rows)} in-scope questions, never used for training or for generating training data "
           "(out-of-scope questions excluded). Pool@20 = primary article in the top 20 (the re-ranker's reach). "
           "\"+ re-ranker\" = the model's top 20 re-scored by bge-reranker-v2-m3.", "",
           CAVEAT.get(tag, ""), "",
           f"Held-out articles (excluded from every kind of training pair): {len(held_out)}; evaluation questions "
           f"whose primary article is held out: {[r['id'] for r in rows if r['gold'][0] in held_out]}.", ""]
    for subset in tuple(types) + ("all", "primary trained", "primary held out"):
        out += [f"## {subset}", ""] + md_table([t for t in table if t["subset"] == subset], ["n"] + COLS) + [""]
    names = list(per_q)
    out += ["## Primary-article rank per question", "",
            "overlap = share of the question's content words found in the gold articles' colloquial rewrite "
            "(vs original text).", "",
            "| q | type | held out | overlap col / orig | " + " | ".join(names) + " |",
            "|---|---|---|---|" + "---|" * len(names)]
    for r in rows:
        o = ov.get(r["id"])
        out.append(f"| {r['id']} | {r['type']} | {'yes' if r['gold'][0] in held_out else ''} | "
                   f"{f'{o[0]:.2f} / {o[1]:.2f}' if o else ''} | " +
                   " | ".join(str(ranks[n][r["id"]]) for n in names) + " |")
    (OUT / f"finetune_results_{tag}.md").write_text("\n".join(out), encoding="utf-8")
    with open(OUT / f"finetune_results_{tag}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "subset", "n"] + COLS)
        w.writeheader()
        w.writerows(table)
    json.dump(per_q, open(OUT / f"finetune_results_{tag}_per_question.json", "w", encoding="utf-8"), indent=1)
    print("\n".join(out))

# ================================================================================ answers
# Answer evaluation: run the answering pipeline on a question set and score the answers.
#
# Per question:
#   in-scope (formal / colloquial / multi):
#     refused        the system declined (false refusal: the law does answer it)
#     primary_cited  the primary (first) expected article is cited
#     any_cited      at least one expected article is cited
#     cite_P, cite_R cited ∩ expected / cited,  cited ∩ expected / expected
#     in_context     the primary article was among the articles sent to the LLM (tells retrieval misses
#                    apart from generation misses)
#   out-of-scope:
#     refused        the system declined (correct behaviour)
#     scope_ok       for questions whose expected article is the scope article (issuance-1, e.g. q37):
#                    scope == "excluded" and issuance-1 cited
#   consistency (only where the CSV has a reference answer, and only with --judge):
#     an LLM judge compares the answer with the reference: consistent / partially_consistent / inconsistent.
#     The judge is the same model family as the answerer, so it may be lenient; spot-check its verdicts.
#
# Answers and verdicts are cached in results/answers/ (key = question + retriever + llm + k + prompt
# version), so a run stopped by the free-tier quota resumes where it stopped and re-scoring costs nothing.
#
# Question CSV columns: id, question, type (formal/colloquial/multi/out_of_scope), expected_articles
# (";"-separated, first = primary) and optionally a reference answer column
# (reference_answer / answer / expected_answer / reference).

IN_SCOPE = ("formal", "colloquial", "multi")
REF_COLUMNS = ("reference_answer", "answer", "expected_answer", "reference", "الإجابة")
OUT_DIR = ROOT / "results" / "answers"


def run_tag(stem, retriever, llm_name, k):
    """File-name tag of an answer run: the question set, plus only what differs from the defaults
    (e.g. "user_questions", or "evaluation_questions__bge-m3_re-ranker__fake")."""
    parts = [stem]
    if retriever != DEFAULT_RETRIEVER:
        parts.append(retriever)
    if llm_name != f"gemini:{DEFAULT_GEMINI_MODEL}":
        parts.append(llm_name)
    if k != DEFAULT_K:
        parts.append(f"k{k}")
    tag = "__".join(parts).replace(" ", "").replace(":", "-").replace("+", "_").replace(",", "_")
    return tag.replace("(", "").replace(")", "")

JUDGE_SYSTEM = """أنت مقيّم لإجابات نظام أسئلة وأجوبة عن قانون العمل المصري رقم ١٤ لسنة ٢٠٢٥.
ستعطى سؤالًا وإجابة مرجعية صحيحة وإجابة النظام. قارن المضمون القانوني فقط (الأحكام، المدد، المبالغ، النسب، الشروط، الاستثناءات، ورفض الإجابة عندما تكون المرجعية رفضًا)، وتجاهل الأسلوب والطول وطريقة كتابة أرقام المواد.
- consistent: إجابة النظام لا تناقض المرجعية وتغطي نقاطها الأساسية.
- partially_consistent: لا تناقضها لكنها تغفل نقطة أساسية، أو فيها خطأ ثانوي.
- inconsistent: تناقض المرجعية في حكم أو رقم، أو ترفض الإجابة والمرجعية تجيب، أو تجيب والمرجعية ترفض.
اذكر في missing_or_wrong باختصار ما ينقص أو ما هو خطأ (أو "لا شيء")."""

JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"verdict": {"type": "STRING", "enum": ["consistent", "partially_consistent", "inconsistent"]},
                   "missing_or_wrong": {"type": "STRING"}},
    "required": ["verdict", "missing_or_wrong"],
    "propertyOrdering": ["verdict", "missing_or_wrong"],
}


def load_questions(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    cols = rows[0].keys() if rows else []
    missing = [c for c in ("id", "question") if c not in cols]
    if missing:
        sys.exit(f"{path}: missing columns {missing}; found {list(cols)}")
    ref_col = next((c for c in REF_COLUMNS if c in cols), None)
    for r in rows:
        r["gold"] = [g.strip() for g in (r.get("expected_articles") or "").split(";") if g.strip()]
        r["type"] = (r.get("type") or "").strip() or ("out_of_scope" if not r["gold"] else "unknown")
        r["reference"] = (r.get(ref_col) or "").strip() if ref_col else ""
    n_ref = sum(bool(r["reference"]) for r in rows)
    print(f"{len(rows)} questions from {path}; reference answers: "
          + (f"column {ref_col!r}, {n_ref} filled" if ref_col else "none"))
    return rows


def cache_key(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:16]


def judge_prompt(r, ans):
    return (f"<question>\n{r['question']}\n</question>\n\n<reference_answer>\n{r['reference']}\n"
            f"</reference_answer>\n\n<system_answer>\n{ans['answer']}\n</system_answer>")


def score(r, ans):
    cited, gold = set(ans["cited_articles"]), r["gold"]
    m = {"refused": float(ans["refused"])}
    if r["type"] in IN_SCOPE and gold:
        hit = cited & set(gold)
        m.update(primary_cited=float(gold[0] in cited), any_cited=float(bool(hit)),
                 cite_P=len(hit) / len(cited) if cited else 0.0, cite_R=len(hit) / len(gold),
                 in_context=float(gold[0] in {c["article_id"] for c in ans["context"]}))
    elif r["type"] == "out_of_scope" and gold and gold[0] == SCOPE_ARTICLE:
        m["scope_ok"] = float(ans["scope"] == "excluded" and SCOPE_ARTICLE in cited)
    m["invalid_citations"] = float(bool(ans["invalid_citations"]))
    return m


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def report(rows, answers, metrics, verdicts, tag, title):
    subsets = [t for t in (*IN_SCOPE, "out_of_scope") if any(r["type"] == t for r in rows)]
    groups = [(t, [r for r in rows if r["type"] == t]) for t in subsets]
    inscope = [r for r in rows if r["type"] in IN_SCOPE]
    if len([g for g in groups if g[0] in IN_SCOPE]) > 1:
        groups.insert(len([g for g in groups if g[0] in IN_SCOPE]), ("in-scope all", inscope))
    lines = [f"# Answer evaluation - {title}", "",
             "Citation metrics use the article ids the LLM returned (only ids that were in its context count). "
             "`in context` = the primary article was among the articles sent to the LLM, so "
             "`in context` - `primary cited` is roughly what generation loses after retrieval.", "",
             "| subset | n | answered | false refusal | primary cited | any expected cited | cite P | cite R "
             "| in context | refused (correct) | scope article cited | consistent | partial | inconsistent |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rs in groups:
        ms = [metrics[r["id"]] for r in rs]
        vs = [verdicts[r["id"]]["verdict"] for r in rs if r["id"] in verdicts]
        is_in = name in IN_SCOPE or name == "in-scope all"
        lines.append("| " + " | ".join([
            name, str(len(rs)), str(sum(1 for m in ms if not m["refused"])),
            fmt(mean(m["refused"] for m in ms)) if is_in else "-",
            *(fmt(mean(m[k] for m in ms if k in m)) for k in ("primary_cited", "any_cited", "cite_P", "cite_R",
                                                               "in_context")),
            "-" if is_in else fmt(mean(m["refused"] for m in ms)),
            fmt(mean(m["scope_ok"] for m in ms if "scope_ok" in m)),
            *((fmt(vs.count(v) / len(vs)) if vs else "-") for v in
              ("consistent", "partially_consistent", "inconsistent"))]) + " |")
    n_inv = sum(bool(a["invalid_citations"]) for a in answers.values())
    lines += ["", f"Answers that cited ids outside their context (dropped before scoring): {n_inv}", "",
              "## Failures", ""]
    for r in rows:
        a, m, v = answers[r["id"]], metrics[r["id"]], verdicts.get(r["id"])
        problems = []
        if r["type"] in IN_SCOPE:
            if m["refused"]:
                problems.append(f"false refusal (scope={a['scope']}, answerable={a['answerable']})")
            elif r["gold"] and not m["primary_cited"]:
                problems.append("primary article not cited" + ("" if m["in_context"] else " (not retrieved)"))
        elif r["type"] == "out_of_scope":
            if not m["refused"]:
                problems.append("answered an out-of-scope question")
            if "scope_ok" in m and not m["scope_ok"]:
                problems.append(f"scope exclusion not applied (scope={a['scope']})")
        if v and v["verdict"] != "consistent":
            problems.append(f"judge: {v['verdict']} - {v['missing_or_wrong']}")
        if problems:
            lines += [f"- **{r['id']}** ({r['type']}) {r['question']}",
                      f"  - expected: {', '.join(r['gold']) or '(none)'}; cited: "
                      f"{', '.join(a['cited_articles']) or '(none)'}; sent: "
                      f"{', '.join(c['article_id'] for c in a['context'])}",
                      *(f"  - {p}" for p in problems),
                      f"  - answer: {a['answer'][:400].replace(chr(10), ' ')}"]
    md = "\n".join(lines) + "\n"
    (OUT_DIR / f"answer_eval_{tag}.md").write_text(md, encoding="utf-8")
    return md


def run_answers():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "data" / "user_questions.csv"))
    ap.add_argument("--llm", choices=["gemini", "fake"], default="gemini")
    ap.add_argument("--model")
    ap.add_argument("--retriever", default=DEFAULT_RETRIEVER, choices=list(RETRIEVERS))
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--judge", action="store_true", help="LLM judge for consistency with the reference answers")
    ap.add_argument("--ids", help="comma-separated question ids to run")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    path = Path(args.questions)
    if not path.exists():
        sys.exit(f"{path} not found (use --questions data/evaluation_questions.csv for the retrieval eval set)")
    rows = load_questions(path)
    if args.ids:
        keep = set(args.ids.split(","))
        rows = [r for r in rows if r["id"] in keep]
    rows = rows[: args.limit]

    llm = make_llm(args.llm, args.model)
    answerer = Answerer(Retriever(args.retriever), llm, args.k)
    tag = run_tag(path.stem, args.retriever, llm.name, args.k)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = OUT_DIR / f"answers_{tag}.json"
    cache = json.load(open(cache_file, encoding="utf-8")) if cache_file.exists() else {"answers": {}, "judge": {}}

    def save():
        json.dump(cache, open(cache_file, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    answers, verdicts, stopped = {}, {}, None
    for i, r in enumerate(rows, 1):
        key = cache_key(r["question"], args.retriever, llm.name, args.k, PROMPT_VERSION)
        try:
            if key not in cache["answers"]:
                cache["answers"][key] = {"id": r["id"], **answerer.answer(r["question"])}
                save()
            answers[r["id"]] = cache["answers"][key]
            if args.judge and r["reference"]:
                jkey = cache_key(key, r["reference"])
                if jkey not in cache["judge"]:
                    cache["judge"][jkey] = llm.generate(JUDGE_SYSTEM, judge_prompt(r, answers[r["id"]]), JUDGE_SCHEMA)
                    save()
                verdicts[r["id"]] = cache["judge"][jkey]
        except QuotaExceeded as e:
            stopped = str(e)
            break
        a = answers[r["id"]]
        print(f"{i}/{len(rows)} {r['id']} scope={a['scope']} refused={a['refused']} cited={a['cited_articles']}"
              + (f" judge={verdicts[r['id']]['verdict']}" if r["id"] in verdicts else ""), flush=True)

    done = [r for r in rows if r["id"] in answers]
    metrics = {r["id"]: score(r, answers[r["id"]]) for r in done}
    title = f"{path.name}, retriever `{args.retriever}`, LLM `{llm.name}`, k={args.k}, prompt {PROMPT_VERSION}"
    if answerer.retriever.note:
        title += f"\n\n**{answerer.retriever.note}**"
    if PROMPT_VERSION != "v1":
        title += "".join(f"\n\n**{n}**" for n in PIPELINE_NOTES)
    if stopped:
        title += f" - PARTIAL: {len(done)}/{len(rows)} questions ({stopped}); re-run to resume"
    report_tag = f"{tag}_{PROMPT_VERSION}"  # one report per prompt version; the cache holds all versions
    print("\n" + report(done, answers, metrics, verdicts, report_tag, title))
    print(f"saved: {OUT_DIR / f'answer_eval_{report_tag}.md'}  and  {cache_file}")
    if args.judge and not any(r["reference"] for r in rows):
        print("note: --judge given but the CSV has no reference answers")

# ================================================================================ compare
# Compare answer-evaluation results of two prompt versions (default v1 -> v2) from the answer caches.
#
# No API calls: both versions' answers (and judge verdicts) are already in results/answers/answers_<question set>.json.
# Writes results/answers/compare_<v1>_<v2>.md with per-subset metrics side by side and every question
# whose outcome changed.

LLM = "gemini:gemini-3.5-flash-lite"
SETS = ("evaluation_questions", "user_questions")


def outcome(rows, cache, version):
    res = {}
    for r in rows:
        key = cache_key(r["question"], DEFAULT_RETRIEVER, LLM, DEFAULT_K, version)
        a = cache["answers"].get(key)
        if not a:
            continue
        m = score(r, a)
        v = cache["judge"].get(cache_key(key, r["reference"])) if r["reference"] else None
        res[r["id"]] = {"a": a, "m": m, "verdict": v["verdict"] if v else None}
    return res


def subset_line(name, rs, res):
    sel = [res[r["id"]] for r in rs if r["id"] in res]
    if not sel:
        return None
    if name == "out_of_scope":
        return {"n": len(sel), "refused (correct)": mean(x["m"]["refused"] for x in sel),
                "scope article cited": mean(x["m"]["scope_ok"] for x in sel if "scope_ok" in x["m"])}
    out = {"n": len(sel), "answered": sum(1 for x in sel if not x["m"]["refused"]),
           "false_refusal": mean(x["m"]["refused"] for x in sel)}
    for k in ("primary_cited", "any_cited", "cite_P", "cite_R", "in_context"):
        out[k] = mean(x["m"][k] for x in sel if k in x["m"])
    vs = [x["verdict"] for x in sel if x["verdict"]]
    if vs:
        out["consistent / partial / inconsistent"] = "/".join(
            str(vs.count(v)) for v in ("consistent", "partially_consistent", "inconsistent"))
    return out


def fmt_cell(v):
    return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def run_compare():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="v1")
    ap.add_argument("--new", default="v2")
    args = ap.parse_args()
    lines = [f"# Answer evaluation: prompt {args.old} vs {args.new}", "",
             f"Retriever `{DEFAULT_RETRIEVER}`, k={DEFAULT_K}, LLM `{LLM}`.", ""]
    lines += [f"**{n}**\n" for n in PIPELINE_NOTES]
    for qs in SETS:
        path = ROOT / "data" / f"{qs}.csv"
        rows = load_questions(path)
        cache = json.load(open(OUT_DIR / f"answers_{run_tag(qs, DEFAULT_RETRIEVER, LLM, DEFAULT_K)}.json", encoding="utf-8"))
        old, new = outcome(rows, cache, args.old), outcome(rows, cache, args.new)
        lines += [f"## {path.name}", ""]
        subsets = [t for t in (*IN_SCOPE, "out_of_scope") if any(r["type"] == t for r in rows)]
        groups = [(t, [r for r in rows if r["type"] == t]) for t in subsets]
        groups.insert(len([t for t in subsets if t in IN_SCOPE]),
                      ("in-scope all", [r for r in rows if r["type"] in IN_SCOPE]))
        for name, rs in groups:
            o, n = subset_line(name, rs, old), subset_line(name, rs, new)
            if not (o or n):
                continue
            keys = list((n or o).keys())
            lines += [f"**{name}**", "", "| version | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
            for v, d in ((args.old, o), (args.new, n)):
                lines.append(f"| {v} | " + " | ".join(fmt_cell((d or {}).get(k)) for k in keys) + " |")
            lines.append("")
        lines += ["**Questions whose outcome changed**", ""]
        for r in rows:
            if r["id"] not in old or r["id"] not in new:
                continue
            a, b = old[r["id"]], new[r["id"]]
            fa = (a["m"]["refused"], a["m"].get("primary_cited"), tuple(a["a"]["cited_articles"]), a["verdict"])
            fb = (b["m"]["refused"], b["m"].get("primary_cited"), tuple(b["a"]["cited_articles"]), b["verdict"])
            if fa != fb:
                def desc(x):
                    return (f"{'refused' if x['m']['refused'] else 'answered'}, cited "
                            f"{', '.join(x['a']['cited_articles']) or '-'}"
                            + (f", judge {x['verdict']}" if x["verdict"] else ""))
                lines += [f"- **{r['id']}** ({r['type']}, expected {', '.join(r['gold']) or '-'}): "
                          f"{args.old}: {desc(a)} → {args.new}: {desc(b)}",
                          f"  - {args.new} answer: {b['a']['answer'][:350].replace(chr(10), ' ')}"]
        lines.append("")
    out = OUT_DIR / f"compare_{args.old}_{args.new}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

# =========================================================================================== command line
COMMANDS = {
    "retrieval": (run_retrieval, "step 2: compare BM25 / e5-base / bge-m3 / hybrid on the evaluation set"),
    "rerank": (run_rerank, "step 3: re-ranker on top of bge-m3, then the dynamic-k experiment"),
    "finetuned": (run_finetuned, "step 4: fine-tuned embedding models vs base bge-m3"),
    "answers": (run_answers, "run the answering pipeline on a question set and score the answers"),
    "compare": (run_compare, "compare two prompt versions from the cached answers (no API calls)"),
}


def main():
    top = argparse.ArgumentParser(
        description="Evaluation scripts. Options after the subcommand go to that evaluation.",
        epilog="subcommands:\n" + "\n".join(f"  {c:<10} {h}" for c, (_, h) in COMMANDS.items())
               + "\n\nrun '<subcommand> --help' for its options",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("command", choices=list(COMMANDS), metavar="subcommand")
    cmd = top.parse_args(sys.argv[1:2]).command
    fn, help_ = COMMANDS[cmd]
    sys.argv = [f"{Path(sys.argv[0]).name} {cmd}"] + sys.argv[2:]  # the evaluation parses its own options
    if cmd in ("retrieval", "rerank"):  # no options: still give --help and reject unknown ones
        argparse.ArgumentParser(prog=sys.argv[0], description=help_).parse_args()
    fn()


if __name__ == "__main__":
    main()
