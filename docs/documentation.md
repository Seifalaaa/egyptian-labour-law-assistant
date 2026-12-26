# Documentation: Egyptian Labour Law Assistant (RAG)

This document explains how the system was built, the experiments behind each design choice, and how to reproduce
them. Setup and quick-start instructions are in the [README](../README.md).

**Contents**

1. [Goal and requirements](#1-goal-and-requirements)
2. [Data](#2-data)
3. [Search index and retrieval experiments](#3-search-index-and-retrieval-experiments)
4. [Re-ranker and dynamic k](#4-re-ranker-and-dynamic-k)
5. [Fine-tuning the embedding model](#5-fine-tuning-the-embedding-model)
6. [Answering](#6-answering)
7. [The web app](#7-the-web-app)
8. [Evaluation metrics](#8-evaluation-metrics)
9. [Reproducing the results](#9-reproducing-the-results)
10. [Limitations](#10-limitations)
11. [Code map](#11-code-map)

---

## 1. Goal and requirements

Build a retrieval-augmented generation (RAG) system that answers questions about Egypt's Labour Law No. 14 of 2025.

- Questions arrive in **formal Arabic** or in **Egyptian colloquial Arabic**. Colloquial wording rarely matches
  the legal wording of the law («يمشوني» vs «إنهاء عقد العمل»).
- Answers must come **only from the law's text** and **cite article numbers**.
- When the law does not answer the question, or does not apply to the person asking, the system must **say so**
  instead of guessing.

## 2. Data

All data files are in `data/`.

| File | Content |
|---|---|
| `labour_law_14_2025.pdf` | The law as published in the Official Gazette (issue 18 continued, 3 May 2025), 110 pages |
| `labour_law_articles.json` | The 311 extracted articles: 13 issuance articles + 298 labour-law articles |
| `evaluation_questions.csv` | 40 evaluation questions with their expected articles |
| `user_questions.csv` | 20 held-out questions written by the team, with reference answers |
| `labour_law_colloquial.json` | A colloquial Egyptian rewrite of every article (training data only) |
| `synthetic_questions.json` | 1,244 questions written by Gemini, 4 per article (training data only) |

### 2.1 Extracting the articles from the PDF

`python scripts/data_prep.py extract data/labour_law_14_2025.pdf data/labour_law_articles.json`

The PDF has a poor text layer: text spans are out of order, spaces are misplaced, digits come out reversed,
brackets are mirrored, some diacritics are stored as private-use characters, and letters use presentation forms.
A plain text extraction is unusable, so the extraction rebuilds every line from individual glyphs and their
positions.

**Stage 1: PDF to lines**
1. Group glyphs into lines by baseline.
2. Order glyphs right to left by their right edge. For Arabic letters, visual right-to-left order is the logical
   order.
3. Drop the PDF's own space glyphs and re-insert spaces from real horizontal gaps.
4. Reverse digit runs, which are drawn left to right inside right-to-left text, and swap mirrored brackets.
5. NFKC-normalise presentation forms, map the private-use diacritics (identified by rendering them), and remove
   tatweel. Running headers and footers are cut by their vertical position.

**Stage 2: lines to articles**
- Article headings are recognised in both parts: «(المادة الأولى)» … in words for the issuance law, and
  «مادة (١):» … «مادة (٢٩٨):» for the labour law.
- The hierarchy is tracked as book > chapter > section > subsection (الكتاب > الباب > الفصل > الفرع), and each
  article stores the titles of its levels.
- Paragraph breaks are detected from indentation, short lines and list markers.
- A validation step checks that articles 1–13 and 1–298 are all present, in order, with no duplicates and no
  leftover presentation-form characters. The final file passes with no problems.

Each article record holds `id` (e.g. `labour-157`, `issuance-1`), `article_number`, `article_label`, the
`book` / `chapter` / `section` / `subsection` titles, a readable `hierarchy` string, the `text` (paragraphs
separated by newlines, Arabic-Indic digits as printed) and its PDF and gazette page numbers.

### 2.2 Question sets

**Evaluation questions** (`evaluation_questions.csv`, 40 questions):

| Type | Count | Description |
|---|---|---|
| formal | 15 | Formal Arabic, one main article |
| colloquial | 15 | Egyptian colloquial, one main article |
| multi | 5 | Need two or more articles |
| out_of_scope | 5 | Not covered: other laws, or people the law excludes |

`expected_articles` lists the correct articles, separated by `;`. The **first one is the primary article**,
used for P-Hit@1 and MRR.

**Held-out questions** (`user_questions.csv`, 20 questions: 10 formal, 10 colloquial). The team wrote these with
reference answers. They were **never used to choose or tune anything**, so they are the fairer test.

### 2.3 Training data

- **Colloquial rewrite** (`labour_law_colloquial.json`): every article retold in everyday Egyptian Arabic.
- **Synthetic questions** (`synthetic_questions.json`): Gemini wrote 2 formal and 2 colloquial questions per article,
  1,244 in total (`python scripts/data_prep.py generate`). Gemini saw only one article's original text per
  request. It never saw the evaluation questions, the held-out questions or the colloquial rewrite, and the prompt
  forbids mentioning article numbers.
- **Checks** (`python scripts/data_prep.py check`, report in `results/synthetic_check.md`): coverage, how much
  wording is copied from the article, near-duplicates, and closeness to the evaluation questions.
- **Near-duplicates** (`python scripts/data_prep.py dedupe`): 11 pairs of questions written for *different*
  articles were almost identical (cosine ≥ 0.95), mostly the shared clauses of penalty articles. Both questions of
  each pair (14 questions) are marked `excluded` and are not used for training.

These files are training data only. They are never indexed, never shown to users and never sent to the LLM.

## 3. Search index and retrieval experiments

### 3.1 Chunks

- **One chunk per article**, with its location prefixed: `book title > chapter title > section title | مادة (N)`
  and then the article text. The law has no per-article titles, so the section titles carry the topic.
- **Article 1 (definitions)** is split into **one chunk per defined term** (38 chunks), because a single
  embedding of all definitions matches none of them well.
- **Penalty articles** (280–298) mostly say "whoever violates articles X, Y…". Each one also gets the titles of the
  sections of the articles it cites, so it can be found by topic.
- In total there are 348 chunks. Retrievers rank chunks, but every retriever returns a ranking of **articles**:
  an article's score is the best score of any of its chunks.

### 3.2 Normalisation

Normalisation is applied only to the index and to queries. The JSON keeps the text exactly as printed.

- **For embedding models (light):** remove diacritics and tatweel, unify digits, collapse spaces.
- **For BM25 (strong):** additionally unify letter variants (أ إ آ → ا, ى → ي, ة → ه …), remove punctuation, drop
  formal and colloquial stopwords, apply a light stemmer, and keep the phrase «عن بعد» (remote work) as one token.

### 3.3 Methods compared

`python scripts/evaluate.py retrieval` → `results/retrieval_results.md`

| Method | Description |
|---|---|
| BM25 | Keyword search (rank-bm25) on the strongly normalised text |
| multilingual-e5-base | Dense embeddings, with the "query: " / "passage: " prefixes |
| bge-m3 | Dense embeddings (BAAI/bge-m3) |
| Hybrid | Reciprocal rank fusion of BM25 and the better dense model (k = 60, the usual default) |

Dense search uses FAISS inner product over normalised embeddings. The embeddings are cached in `index/`.

**Results on the 35 in-scope evaluation questions (final index):**

| Method | Hit@1 | Hit@3 | Hit@10 | MRR | Colloquial Hit@3 |
|---|---|---|---|---|---|
| BM25 | 0.40 | 0.60 | 0.71 | 0.41 | 0.20 |
| multilingual-e5-base | 0.46 | 0.60 | 0.80 | 0.45 | 0.33 |
| bge-m3 | 0.49 | 0.71 | 0.80 | 0.51 | 0.53 |
| Hybrid (BM25 + bge-m3) | 0.51 | 0.69 | 0.89 | 0.53 | 0.40 |

- bge-m3 was the best single method.
- BM25 is good on formal questions (Hit@3 0.93) but fails on colloquial ones (0.20), because the words differ.
- Colloquial questions are the main weakness of every method.

**Two evaluation-informed index fixes.** Both were found by inspecting failures on the evaluation set. The full
before/after numbers are in `results/retrieval_results.md`.
1. «عن بعد» is kept as one BM25 token. As two words, both were dropped as stopwords.
2. Penalty articles carry the section titles of the articles they cite (section 3.1).

## 4. Re-ranker and dynamic k

`python scripts/evaluate.py rerank` → `results/rerank_results.md`

**Re-ranker.** The 20 best bge-m3 articles are re-scored by the cross-encoder `BAAI/bge-reranker-v2-m3`, using
each article's best-matching chunk.

| Method | Hit@1 | Hit@3 | Hit@10 | MRR | Colloquial Hit@3 |
|---|---|---|---|---|---|
| bge-m3 | 0.49 | 0.71 | 0.80 | 0.51 | 0.53 |
| bge-m3 + re-ranker | 0.57 | 0.74 | 0.91 | 0.57 | 0.53 |

- The re-ranker helps formal questions (Hit@1 0.60 → 0.80) but not colloquial ones.
- Its scores for colloquial questions are near zero (median 0.008, against 0.968 for formal ones), even when it
  ranks the right article first.

**Dynamic k.** The idea: instead of a fixed number of articles, keep every article whose re-ranker score is above a
threshold (at least 1, at most 10). The threshold was tuned for F1 and checked with leave-one-out cross-validation.

- Dynamic k reached F1 0.43, against 0.40 for top-1 and 0.38 for top-3, with about 1.5 articles per question.
- Because colloquial scores are near zero, one threshold only works for formal questions. A "return nothing"
  signal for out-of-scope questions is not reliable either.

**Outcome:** neither the re-ranker nor dynamic k was adopted for the final system. Section 5 shows the re-ranker
also hurts the fine-tuned model.

## 5. Fine-tuning the embedding model

`python scripts/finetune.py train --kinds all` (run on a free Colab T4 GPU with
[colab/finetune_bge_m3_colab.ipynb](../colab/finetune_bge_m3_colab.ipynb))
→ evaluated with `python scripts/evaluate.py finetuned` → `results/finetune_results_*.md`

**Goal:** teach bge-m3 that colloquial wording and formal legal wording mean the same thing.

**Training pairs** (anchor → the article's exact chunk in the index):

| Kind | Anchor | Train pairs |
|---|---|---|
| `col_article` | the colloquial rewrite of the article | 280 |
| `col_question` | a synthetic colloquial question | 554 |
| `formal_question` | a synthetic formal question | 552 |

**Recipe** (fixed up front, nothing tuned on the evaluation questions):
- MultipleNegativesRankingLoss, where the other articles in a batch of 16 serve as negatives. On the GPU, the
  cached variant (GradCache, mini-batch 4) gives the same loss in less memory.
- 2 epochs, learning rate 1e-5, warm-up 10%, weight decay 0.01, max length 512, seed 42.
- **31 articles (10%, seeded) are held out of every kind of pair**, as a dev set.
- Training took 4.7 minutes on a T4. The loss of the first steps averaged about 0.8, well above "near zero", so
  the plain in-batch negatives were enough and hard negatives were not needed.

**Dev set (held-out articles), Hit@3:**
- Colloquial questions: 0.645 → 0.823 (MRR 0.627 → 0.758).
- Formal questions: 0.742 → 0.855 (MRR 0.676 → 0.807).

**Evaluation questions (35 in scope):**

| Model | Hit@1 | Hit@3 | Hit@10 | MRR | Colloquial Hit@3 | Formal MRR |
|---|---|---|---|---|---|---|
| bge-m3 (base) | 0.49 | 0.71 | 0.80 | 0.51 | 0.53 | 0.68 |
| bge-m3 + re-ranker | 0.57 | 0.74 | 0.91 | 0.57 | 0.53 | 0.80 |
| **bge-m3 fine-tuned** | **0.60** | **0.89** | **0.94** | **0.59** | **0.87** | 0.79 |
| bge-m3 fine-tuned + re-ranker | 0.63 | 0.77 | 0.89 | 0.61 | 0.60 | 0.80 |
| bge-m3 fine-tuned, synthetic questions only | 0.63 | 0.83 | 0.91 | 0.58 | 0.73 | 0.77 |

**Held-out questions (20):**

| Model | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| bge-m3 (base) | 0.85 | 0.90 | 0.89 |
| bge-m3 + re-ranker | 1.00 | 1.00 | 0.97 |
| **bge-m3 fine-tuned** | 0.90 | **1.00** | 0.95 |

**Findings:**
- Fine-tuning improved colloquial retrieval sharply (Hit@3 0.53 → 0.87). One question moved from rank 80 to rank 2.
- Formal questions did not get worse.
- The 5 multi-article questions lost rank for their primary article (MRR 0.40 → 0.25). The correct articles are
  still retrieved, but not first.
- Adding the re-ranker on top of the fine-tuned model **hurts** colloquial questions (Hit@3 0.87 → 0.60), for the
  reason given in section 4.
- The held-out set shows a ceiling effect: most methods already find the right article.

**Data caveat.** The colloquial rewrite was generated by the same AI assistant that wrote the evaluation questions, so
their wording may overlap. Colloquial questions share 47% of their content words with their articles' colloquial
rewrite, against 27% with the original text. As a control, a second model was trained on **Gemini's synthetic
questions only**, which share no author with the evaluation questions. It reaches a similar Hit@3 (0.83). That
model is not included in the repository; retrain it with `--kinds synthetic` to reproduce its row.

**Decision:** the app uses **bge-m3 fine-tuned on all pairs, without the re-ranker, top 5**. This is
evaluation-informed, since it was chosen after comparing models on the evaluation set.

## 6. Answering

Code: `Retriever`, `Answerer`, `SYSTEM`, `SCHEMA` in `scripts/rag.py`.

### 6.1 Context sent to the LLM

1. **The 5 retrieved articles** (role `retrieved`).
2. **Article 1 of the issuance law, always** (role `scope`). It excludes state employees and domestic workers from
   the law. Retrieval never surfaces it for questions like "I work at a ministry…", so it is always added.
3. **Articles cited by a retrieved penalty article** (role `cited`). A penalty article alone says only "whoever
   violates article X", so the article it refers to is sent too.

Each article is sent with its label, its place in the law and its full text.

### 6.2 The prompt

The system prompt (Arabic) makes Gemini follow four steps in order:
1. **Scope first.**
   - `excluded`: the person asking is a state employee or a domestic worker. Cite issuance article 1.
   - `unrelated`: the question is not about employment, or its core is governed by another law (pension amounts,
     social insurance, rent, traffic, consumer protection). This holds even when a labour article mentions that
     law.
   - `covered`: otherwise. A private employer is assumed when none is named.
2. **Answer from the given articles only.**
   - No outside knowledge, and no guessed numbers or periods.
   - A partial answer is preferred over a refusal when an article addresses the topic, while saying what the
     articles do not cover.
3. **Cite.** Name the article after every rule, and list the ids actually relied on.
4. **Style.** Simple formal Arabic, even for colloquial questions, short, and no personal legal advice.

The output is constrained by a **JSON schema**: `scope`, `scope_reason`, `answerable`, `answer`, `cited_articles`.

### 6.3 Checks after the answer

- A question counts as **refused** when `scope` is not `covered` or `answerable` is false.
- **Citations are filtered.** Any id the model returns that was not in its context is removed and reported as an
  invalid citation, so the UI can only show articles that were really sent.

### 6.4 Prompt versions

`python scripts/evaluate.py answers` runs the answering pipeline on a question set and scores it.
`python scripts/evaluate.py compare` compares versions from the cached answers, without API calls.
The reports are in `results/answers/`; the summary is `results/answers/FINAL_answering_v3.md`.

| Version | Change | Motivated by |
|---|---|---|
| v1 | Baseline prompt | – |
| v2 | Penalty articles bring the articles they cite. A partial answer is preferred over a refusal. | False refusals (q13, q20, q28, q35) |
| **v3** | A question governed by another law is refused, even when a labour article mentions that law | q36 (pension) was answered in v2 |

All three changes are evaluation-informed. **v3 is frozen as the final version**, with no further
question-by-question tuning.

**Results (`gemini-3.5-flash-lite`, temperature 0):**

40 evaluation questions:

| Prompt | In-scope answered | False refusals | Main article cited | Any expected article cited | Out-of-scope refused |
|---|---|---|---|---|---|
| v1 | 30/35 | 0.14 | 0.74 | 0.86 | 5/5 |
| v2 | 35/35 | 0.00 | 0.80 | 0.94 | 4/5 |
| **v3** | **35/35** | **0.00** | **0.80** | **0.91** | **5/5** |

20 held-out questions (an LLM judge compares each answer with the team's reference answer):

| Prompt | Answered | Main article cited | Consistent / partial / inconsistent |
|---|---|---|---|
| v1 | 20/20 | 1.00 | 19 / 1 / 0 |
| **v3** | **20/20** | **0.95** | **18 / 1 / 1** |

**Run-to-run variability.**
- Retrieval is deterministic, but Gemini's answers are not fully deterministic, even at temperature 0.
- Example, u06: with the same 5 articles, v1 cited the notice-period article and v3 cited only the resignation
  article. The v3 change is unrelated to that question.
- The judge is also an LLM, and its verdicts vary: u04's answer was nearly word for word the same in every version,
  yet it was judged consistent once and partial twice.
- So a difference of one or two questions between runs (19 vs 18 consistent) is within this noise.

## 7. The web app

`python -m streamlit run app.py`, code in `app.py` (pipeline) and `ui.py` (look).

- **Preloading.** The search model and index load once per server process (`st.cache_resource`), behind a one-time
  «جاري تحميل النموذج...» screen. The ~25 s wait happens before the first question, not during it.
- **Gemini in app mode.** The answer is streamed. On an overload or quota error there is one quick retry, then the
  fallback model `gemini-3.1-flash-lite`, so a user waits seconds, not minutes. The evaluation instead retries the
  same model with long back-off, so every evaluated answer comes from the evaluated model.
- **"Case file" design.** Every question opens a numbered file with three tabs: question, opinion, attachments.
  - The answer is split into numbered points. A point that cites an article is linked to its attachment card
    («مرفق ١»…).
  - The attachments show each cited article, with its full text on demand. Other retrieved articles appear as
    «مواد ذات صلة».
  - A stamp shows the outcome: «مُسنَد بنص القانون» with the article numbers when the answer rests on cited
    articles, or a grey «خارج نطاق القانون» when the question is excluded, unrelated, or not answered by the sent
    articles.
- **Right-to-left Arabic throughout**, with bundled Noto Kufi / Noto Naskh fonts, and a one-column layout on mobile.
- **Developer options.** The retrieval model can be switched with the `RAG_RETRIEVER` environment variable. An
  offline fake LLM, for testing without API calls, is shown only when `RAG_DEV=1`.

<p align="center">
  <img src="images/app_out_of_scope.png" width="440" alt="An out-of-scope question with the grey stamp">
  &nbsp;
  <img src="images/app_mobile.png" width="220" alt="The app on a phone">
</p>

## 8. Evaluation metrics

**Retrieval** (article level; out-of-scope questions excluded):
- **Hit@k:** at least one correct article is in the top k.
- **Recall@k:** correct articles in the top k / min(k, number of correct articles).
- **P-Hit@1:** the top article is the primary article.
- **MRR:** mean of 1 / rank of the primary article.
- **Pool@20:** the primary article is in the top 20, which is what a re-ranker can reach.

Results are reported separately for formal, colloquial and multi questions, because the averages hide the
colloquial weakness.

**Answers:**
- **In scope:**
  - false refusal rate,
  - main (primary) article cited,
  - any expected article cited,
  - citation precision and recall,
  - **in context** (the primary article was among the articles sent), which separates retrieval misses from
    generation misses.
- **Out of scope:**
  - refused correctly,
  - for q37, the excluded-person question, scope `excluded` with issuance article 1 cited.
- **Consistency** (held-out questions only): an LLM judge labels each answer consistent / partially consistent /
  inconsistent with the reference answer. The judge is from the same model family as the answerer, so it may be
  lenient. Its verdicts were spot-checked by hand.

Answers and judge verdicts are cached in `results/answers/*.json`. Re-scoring costs nothing, and a run stopped by
the free-tier quota resumes where it stopped.

## 9. Reproducing the results

| Step | Command | Output |
|---|---|---|
| Extract the articles | `python scripts/data_prep.py extract data/labour_law_14_2025.pdf data/labour_law_articles.json` | `data/labour_law_articles.json` |
| Generate synthetic questions | `python scripts/data_prep.py generate --model <gemini-model>` | `data/synthetic_questions.json` |
| Check / de-duplicate them | `python scripts/data_prep.py check` · `python scripts/data_prep.py dedupe` | `results/synthetic_check.md` |
| Compare retrieval methods | `python scripts/evaluate.py retrieval` | `results/retrieval_results.md` |
| Re-ranker and dynamic k | `python scripts/evaluate.py rerank` | `results/rerank_results.md` |
| Fine-tune (Colab) | `python scripts/finetune.py bundle`, then the notebook, then `python scripts/finetune.py import <zip>` | `models/bge-m3-ft-all/` |
| Evaluate fine-tuning | `python scripts/evaluate.py finetuned` (add `--questions data/user_questions.csv` for the held-out set) | `results/finetune_results_*.md` |
| Evaluate answers | `python scripts/evaluate.py answers --llm gemini --questions <csv> [--judge]` | `results/answers/answer_eval_*.md` |
| Compare prompt versions | `python scripts/evaluate.py compare --old v2 --new v3` | `results/answers/compare_v2_v3.md` |

- Steps that call Gemini (`generate`, `answers`) need `GEMINI_API_KEY` in `.env` and use the free-tier quota.
- `extract` reproduces `data/labour_law_articles.json` byte for byte.
- `compare` reproduces the comparison reports from the cached answers.

## 10. Limitations

- **Small test sets.** There are 35 in-scope evaluation questions (only 5 multi-article) and 20 held-out
  questions. A difference of one question moves a metric by 0.03–0.05.
- **Evaluation-informed choices.** The retriever, the two index fixes and the prompt changes were chosen after
  looking at failures on the 40 evaluation questions, so their numbers on that set are optimistic. The held-out
  questions were never used for any decision.
- **Possible wording overlap.** The colloquial rewrite and the evaluation questions share an author (section 5).
  The synthetic-only model is the control.
- **LLM variability.** Answers and judge verdicts vary between runs (section 6.4).
- **Multi-article questions.** Fine-tuning lowered the rank of the primary article for these questions.
- **One law only.** Questions governed by other laws (social insurance, pensions…) are refused, not answered.
- **Free-tier dependency.** Answering needs the Gemini API. When it is overloaded, the app falls back to another
  model.
- **Not legal advice.** The system restates the law's text; it does not replace a lawyer.

## 11. Code map

| File | Main parts |
|---|---|
| `scripts/rag.py` | **Search index:** normalisation, BM25 tokens, `build_chunks`, `BM25Retriever`, `DenseEncoder` / `DenseRetriever` (FAISS, cached embeddings), `HybridRRF`, `Reranker`. **LLM:** `GeminiLLM` (structured JSON, streaming, retries, fallback), `FakeLLM`, `make_llm`. **Answering:** `RETRIEVERS`, `Retriever`, `SYSTEM` prompt, `SCHEMA`, `Answerer`, and a command line to ask one question. |
| `scripts/data_prep.py` | `extract` (PDF → lines → articles, with validation), `generate` (Gemini questions with retries and a model fallback chain), `check`, `dedupe` |
| `scripts/finetune.py` | `train` (pairs, held-out split, training, dev evaluation, training report), `bundle` (zip for Colab), `import` (unpack and check a trained model) |
| `scripts/evaluate.py` | `retrieval`, `rerank`, `finetuned`, `answers`, `compare`, which write the reports in `results/` |
| `app.py` | Loads the pipeline once, runs a question, maps the result to the UI |
| `ui.py` | The "case file" design: CSS, fonts, answer points, citation links, attachment cards, stamps, mobile layout |
