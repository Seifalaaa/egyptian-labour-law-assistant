"""Fine-tuning the embedding model, one subcommand per step:

  train   fine-tune bge-m3 on (colloquial / question, original article) pairs (runs on Colab, see
          colab/finetune_bge_m3_colab.ipynb)
  bundle  build colab/colab_bundle.zip: exactly the files the notebook needs
  import  bring a model trained on Colab back into models/ and check it

Usage:  python scripts/finetune.py train --probe     # time a few training steps, then stop (local CPU check)
        python scripts/finetune.py train --kinds all         # saves models/bge-m3-ft-all
        python scripts/finetune.py train --kinds synthetic   # saves models/bge-m3-ft-synthetic
        python scripts/finetune.py bundle
        python scripts/finetune.py import "C:/Users/<you>/Downloads/bge-m3-ft-all.zip"
        python scripts/finetune.py <subcommand> --help
"""
import argparse
import json
import random
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from rag import (DENSE_MODELS, FINETUNE_RUNS, MODELS_DIR, ROOT, TERM_START, build_chunks, finetuned_model_dir,
                 normalize_light)
from rag import FINETUNE_RUNS as RUNS



# ================================================================================ train
# Step 4: fine-tune the embedding model on (colloquial article, original article) pairs.
#
# Three kinds of (anchor, positive) pairs; positive = the exact original chunk in the search index:
#   col_article      anchor = colloquial rewrite of the article (data/labour_law_colloquial.json)
#   col_question     anchor = synthetic Egyptian-colloquial question (data/synthetic_questions.json)
#   formal_question  anchor = synthetic formal-Arabic question        (data/synthetic_questions.json)
# Article 1 is paired per defined term. The colloquial rewrite and the synthetic questions are training
# data only - never indexed, never shown to users, never sent to the LLM.
# Synthetic questions marked "excluded" (near-duplicates across articles, see "data_prep.py dedupe") are skipped.
# Loss: MultipleNegativesRankingLoss (the other positives in the batch of 16 are the negatives). On a GPU the
# cached variant (GradCache) is used: same loss, same in-batch negatives and same gradients, but the batch is
# encoded in mini-batches of --mini-batch, so bge-m3 with 512-token passages fits on a 15 GB T4.
#
# The recipe is fixed up front (nothing is tuned on the evaluation questions, which are never used here).
# 10% of articles (seeded) are held out as a dev set, only to monitor colloquial->original retrieval
# before/after training.

RECIPE = dict(lr=1e-5, epochs=2, batch_size=16, warmup_ratio=0.1, weight_decay=0.01, max_seq_length=512,
              seed=42, dev_fraction=0.10)

KINDS = RUNS["all"]


def make_pairs(kinds=KINDS):
    """-> list of (article_id, kind, anchor, positive)"""
    chunks = build_chunks()
    by_article = {c["article_id"]: c["text"] for c in chunks if c["article_id"] != "labour-1"}
    term_chunks = [c["text"] for c in chunks if c["article_id"] == "labour-1"]  # term i -> index i-1
    pairs = []
    if "col_article" in kinds:
        col = {a["id"]: a["colloquial_text"] for a in
               json.load(open(ROOT / "data" / "labour_law_colloquial.json", encoding="utf-8"))["articles"]}
        for aid, text in by_article.items():
            pairs.append((aid, "col_article", col[aid], text))
        paras = col["labour-1"].split("\n")
        intro, terms = paras[0], []
        for p in paras[1:]:
            if TERM_START.match(p) or not terms:
                terms.append([p])
            else:
                terms[-1].append(p)
        assert len(terms) == len(term_chunks), (len(terms), len(term_chunks))
        for t, pos in zip(terms, term_chunks):
            pairs.append(("labour-1", "col_article", intro + "\n" + "\n".join(t), pos))
    if {"col_question", "formal_question"} & set(kinds):
        syn = json.load(open(ROOT / "data" / "synthetic_questions.json", encoding="utf-8"))["articles"]
        for aid, rec in syn.items():
            for q in rec["questions"]:
                if q.get("excluded"):
                    continue
                kind = "col_question" if q["style"] == "colloquial" else "formal_question"
                if kind not in kinds:
                    continue
                if aid == "labour-1":
                    if not q.get("term") or not 1 <= q["term"] <= len(term_chunks):
                        continue
                    pos = term_chunks[q["term"] - 1]
                else:
                    pos = by_article[aid]
                pairs.append((aid, kind, q["text"], pos))
    return pairs, chunks


def split(pairs):
    from rag import load_articles
    ids = sorted(a["id"] for a in load_articles())  # all 311 ids -> same held-out set for every pair kind
    rnd = random.Random(RECIPE["seed"])
    dev_ids = set(rnd.sample(ids, round(len(ids) * RECIPE["dev_fraction"])))
    return [p for p in pairs if p[0] not in dev_ids], [p for p in pairs if p[0] in dev_ids], dev_ids


def dev_evaluator(dev, chunks):
    """One retrieval evaluator per pair kind: held-out anchor -> its chunk among the whole index."""
    from sentence_transformers.evaluation import InformationRetrievalEvaluator, SequentialEvaluator
    corpus = {c["chunk_id"]: normalize_light(c["text"]) for c in chunks}
    text2cid = {c["text"]: c["chunk_id"] for c in chunks}
    evs = []
    for kind in KINDS:
        sel = [(a, p) for _, k, a, p in dev if k == kind]
        if not sel:
            continue
        queries = {f"{kind}{i}": normalize_light(a) for i, (a, _) in enumerate(sel)}
        relevant = {f"{kind}{i}": {text2cid[p]} for i, (_, p) in enumerate(sel)}
        evs.append(InformationRetrievalEvaluator(queries, corpus, relevant, name=f"dev_{kind}",
                                                 show_progress_bar=False, accuracy_at_k=[1, 3, 10],
                                                 mrr_at_k=[10], ndcg_at_k=[10], precision_recall_at_k=[1, 10],
                                                 map_at_k=[10]))
    return SequentialEvaluator(evs)


def run_train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="bge-m3", choices=list(DENSE_MODELS))
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--mini-batch", type=int, default=4,
                    help="GPU only: mini-batch size of the cached loss (lower it if CUDA runs out of memory); "
                         "does not change the loss or the batch of 16")
    ap.add_argument("--kinds", default="all", choices=list(RUNS),
                    help="all = the three pair kinds; synthetic = Gemini questions only (no shared authorship "
                         "with the evaluation questions); col_article = colloquial rewrite only")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers
    torch.manual_seed(RECIPE["seed"])

    pairs, chunks = make_pairs(RUNS[args.kinds])
    train, dev, dev_ids = split(pairs)
    hf_id, qp, pp, _ = DENSE_MODELS[args.base]
    from collections import Counter
    print(f"{len(pairs)} pairs: {len(train)} train / {len(dev)} dev ({len(dev_ids)} held-out articles); "
          f"train by kind {dict(Counter(k for _, k, _, _ in train))}")
    gpu = torch.cuda.is_available()
    model = SentenceTransformer(hf_id, device="cuda" if gpu else "cpu")
    model.max_seq_length = RECIPE["max_seq_length"]
    ds = Dataset.from_dict({"anchor": [qp + normalize_light(a) for _, _, a, _ in train],
                            "positive": [pp + normalize_light(p) for _, _, _, p in train]})
    out_dir = finetuned_model_dir(args.kinds, args.base)
    trainer_dir = out_dir.parent / f".trainer-{out_dir.name}"  # scratch space, kept out of the model folder
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(trainer_dir), num_train_epochs=RECIPE["epochs"],
        per_device_train_batch_size=RECIPE["batch_size"], learning_rate=RECIPE["lr"],
        warmup_steps=RECIPE["warmup_ratio"], weight_decay=RECIPE["weight_decay"], seed=RECIPE["seed"],
        logging_steps=1, save_strategy="no", report_to=[], use_cpu=not gpu, fp16=gpu,
        dataloader_num_workers=0, batch_sampler=BatchSamplers.NO_DUPLICATES,
        max_steps=3 if args.probe else -1)
    loss = (CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.mini_batch) if gpu
            else MultipleNegativesRankingLoss(model))
    print(f"device: {'cuda (' + torch.cuda.get_device_name(0) + ')' if gpu else 'cpu'}; loss: {type(loss).__name__}; "
          f"{len(train)} training pairs, batch {RECIPE['batch_size']}, {RECIPE['epochs']} epochs", flush=True)
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds, loss=loss)
    if args.probe:
        t = time.time()
        trainer.train()
        per_step = (time.time() - t) / 3
        steps = -(-len(train) // RECIPE["batch_size"]) * RECIPE["epochs"]
        print(f"PROBE: {per_step:.0f}s per step -> {steps} steps = ~{steps * per_step / 60:.0f} min training "
              f"(+ dev evaluation and re-encoding the index)")
        return

    ev = dev_evaluator(dev, chunks)
    before = ev(model)
    t = time.time()
    trainer.train()
    train_min = (time.time() - t) / 60
    after = ev(model)
    model.save(str(out_dir))
    import shutil
    shutil.rmtree(trainer_dir, ignore_errors=True)
    keys = [k for k in before if k.endswith(("accuracy@1", "accuracy@3", "accuracy@10", "mrr@10"))
            and "sequential" not in k]
    report = {"base": hf_id, "kinds": list(RUNS[args.kinds]), "recipe": RECIPE, "device": "cuda" if gpu else "cpu",
              "train_pairs": dict(Counter(k for _, k, _, _ in train)),
              "dev_pairs": dict(Counter(k for _, k, _, _ in dev)),
              "dev_articles": sorted(dev_ids), "train_minutes": round(train_min, 1),
              "loss_log": [{"step": h["step"], "loss": round(float(h["loss"]), 4)}
                           for h in trainer.state.log_history if "loss" in h],
              "dev_before": {k: round(before[k], 3) for k in keys},
              "dev_after": {k: round(after[k], 3) for k in keys}}
    json.dump(report, open(out_dir / "training_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("train_minutes", "dev_before", "dev_after")}, indent=1))
    print(loss_summary(report["loss_log"]))


def loss_summary(loss_log, batch_size=RECIPE["batch_size"]):
    """First-steps loss, for the hard-negatives decision. ln(batch) is the loss of a model that cannot tell
    the right passage from the other 15 in the batch; a loss near 0 from the first steps means the batch
    negatives are too easy to teach much (then: add hard negatives)."""
    import math
    first = [h["loss"] for h in loss_log[:10]]
    last = [h["loss"] for h in loss_log[-10:]]
    m5 = sum(first[:5]) / max(1, len(first[:5]))
    verdict = ("NEAR ZERO from the start -> in-batch negatives are too easy; consider hard negatives"
               if m5 < 0.3 else "clearly above zero at the start -> the plain recipe has something to learn")
    return (f"loss, first 10 steps: {first}\n"
            f"loss, mean of steps 1-5: {m5:.3f} (reference: ln({batch_size}) = {math.log(batch_size):.2f} = no better "
            f"than chance; 0 = always right)\n"
            f"loss, last 10 steps: {last}\n"
            f"verdict: {verdict}")


# ================================================================================ bundle
# Build colab/colab_bundle.zip: exactly the files the Colab notebook needs to fine-tune bge-m3.
#
# Contents: the two training scripts and the three training-data files. Deliberately NOT included:
# .env (the Gemini key), the evaluation questions and data/user_questions.csv (held-out test data).

# source in the project -> path inside the zip (the same layout)
FILES = {"scripts/rag.py": "scripts/rag.py", "scripts/finetune.py": "scripts/finetune.py",
         **{f"data/{n}": f"data/{n}" for n in ("labour_law_articles.json", "labour_law_colloquial.json",
                                               "synthetic_questions.json")}}
OUT = ROOT / "colab" / "colab_bundle.zip"


def run_bundle():
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in FILES.items():
            z.write(ROOT / src, arc)
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    assert names == list(FILES.values()) and not any(n.endswith((".env", "questions.csv")) for n in names)
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB): {names}")

# ================================================================================ import
# Bring a model trained on Colab back into models/ and check it.
# - Extracts the zip into models/<name>/ (works whether or not the zip has a top-level folder, and
#   refuses names other than the fine-tuning runs, e.g. bge-m3-ft-all / bge-m3-ft-synthetic).
# - Checks the files, loads the model with sentence-transformers, encodes one sentence, and prints the
#   training report: dev retrieval before/after and the first-steps loss.

VALID = {finetuned_model_dir(r).name: r for r in FINETUNE_RUNS}


def run_import(zip_path):
    zip_path = Path(zip_path)
    name = zip_path.stem.split(" (")[0]  # "bge-m3-ft-all (1).zip" from a repeated download -> bge-m3-ft-all
    if name not in VALID:
        sys.exit(f"{zip_path.name}: expected one of {sorted(f + '.zip' for f in VALID)}")
    dest = MODELS_DIR / name
    with tempfile.TemporaryDirectory(dir=MODELS_DIR.parent if MODELS_DIR.parent.exists() else None) as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        configs = list(Path(tmp).rglob("config_sentence_transformers.json"))
        if len(configs) != 1:
            sys.exit(f"{zip_path.name}: expected one sentence-transformers model inside, found {len(configs)}")
        src = configs[0].parent
        if dest.exists():
            shutil.rmtree(dest)
        MODELS_DIR.mkdir(exist_ok=True)
        shutil.move(str(src), str(dest))

    files = sorted(p.name for p in dest.iterdir())
    weights = [f for f in files if f.endswith((".safetensors", ".bin"))]
    print(f"extracted to {dest}\n  files: {files}")
    assert weights, "no model weights found"
    assert "training_report.json" in files, "training_report.json missing"

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(dest), device="cpu")
    emb = model.encode(["كام يوم إجازة سنوية من حقي؟"], normalize_embeddings=True)
    print(f"  loads OK; embedding dimension {emb.shape[1]}")

    rep = json.load(open(dest / "training_report.json", encoding="utf-8"))
    print(f"  base {rep['base']}, kinds {rep['kinds']}, device {rep['device']}, {rep['train_minutes']} min, "
          f"train pairs {rep['train_pairs']}")
    print("  dev (held-out articles) before -> after:")
    for k, v in rep["dev_before"].items():
        print(f"    {k}: {v} -> {rep['dev_after'][k]}")
    print(loss_summary(rep["loss_log"]))


# =========================================================================================== command line
COMMANDS = {
    "train": (run_train, "fine-tune bge-m3 (normally on Colab)"),
    "bundle": (run_bundle, "build colab/colab_bundle.zip for the notebook"),
    "import": (run_import, "bring a model trained on Colab (a .zip) back into models/"),
}


def main():
    top = argparse.ArgumentParser(
        description="Fine-tuning the embedding model. Options after the subcommand go to that step.",
        epilog="subcommands:\n" + "\n".join(f"  {c:<9} {h}" for c, (_, h) in COMMANDS.items())
               + "\n\nrun '<subcommand> --help' for its options",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("command", choices=list(COMMANDS), metavar="subcommand")
    cmd = top.parse_args(sys.argv[1:2]).command
    fn, help_ = COMMANDS[cmd]
    sys.argv = [f"{Path(sys.argv[0]).name} {cmd}"] + sys.argv[2:]  # the subcommand parses its own options
    if cmd == "train":
        fn()
    elif cmd == "import":
        sub = argparse.ArgumentParser(prog=sys.argv[0], description=help_)
        sub.add_argument("zip", help='the downloaded model zip, e.g. "C:/Users/<you>/Downloads/bge-m3-ft-all.zip"')
        fn(sub.parse_args().zip)
    else:
        argparse.ArgumentParser(prog=sys.argv[0], description=help_).parse_args()
        fn()


if __name__ == "__main__":
    main()
