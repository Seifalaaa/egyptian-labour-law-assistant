# Fine-tuned embedding models vs base bge-m3: user_questions.csv

20 in-scope questions, never used for training or for generating training data (out-of-scope questions excluded). Pool@20 = primary article in the top 20 (the re-ranker's reach). "+ re-ranker" = the model's top 20 re-scored by bge-reranker-v2-m3.

**About this set:** 20 questions written by the team (10 formal, 10 colloquial), a held-out test set: nothing was tuned on it, and it shares no author with the colloquial rewrite or the synthetic questions. 14 of its 17 gold articles also appear in the 40 evaluation questions.

Held-out articles (excluded from every kind of training pair): 31; evaluation questions whose primary article is held out: ['u03'].

## Decision (2026-12-16, evaluation-informed)

The answering step uses **bge-m3-ft-all without the re-ranker, top 5**. Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.

## formal

| method | subset | n | Hit@1 | Hit@3 | Hit@10 | R@3 | R@10 | P-Hit@1 | MRR | Pool@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | formal | 10 | 0.90 | 0.90 | 1.00 | 0.85 | 0.95 | 0.90 | 0.93 | 1.00 |
| bge-m3 + re-ranker | formal | 10 | 1.00 | 1.00 | 1.00 | 0.95 | 0.95 | 1.00 | 1.00 | 1.00 |
| bge-m3-ft-all | formal | 10 | 0.90 | 1.00 | 1.00 | 0.95 | 1.00 | 0.90 | 0.95 | 1.00 |
| bge-m3-ft-all + re-ranker | formal | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bge-m3-ft-synthetic | formal | 10 | 0.80 | 1.00 | 1.00 | 0.95 | 1.00 | 0.80 | 0.88 | 1.00 |
| bge-m3-ft-synthetic + re-ranker | formal | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## colloquial

| method | subset | n | Hit@1 | Hit@3 | Hit@10 | R@3 | R@10 | P-Hit@1 | MRR | Pool@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | colloquial | 10 | 0.80 | 0.90 | 0.90 | 0.75 | 0.85 | 0.80 | 0.86 | 1.00 |
| bge-m3 + re-ranker | colloquial | 10 | 1.00 | 1.00 | 1.00 | 0.90 | 0.90 | 0.90 | 0.95 | 1.00 |
| bge-m3-ft-all | colloquial | 10 | 0.90 | 1.00 | 1.00 | 0.85 | 0.95 | 0.90 | 0.95 | 1.00 |
| bge-m3-ft-all + re-ranker | colloquial | 10 | 1.00 | 1.00 | 1.00 | 0.90 | 0.95 | 0.90 | 0.95 | 1.00 |
| bge-m3-ft-synthetic | colloquial | 10 | 0.80 | 1.00 | 1.00 | 0.85 | 0.95 | 0.80 | 0.88 | 1.00 |
| bge-m3-ft-synthetic + re-ranker | colloquial | 10 | 1.00 | 1.00 | 1.00 | 0.90 | 1.00 | 0.90 | 0.95 | 1.00 |

## all

| method | subset | n | Hit@1 | Hit@3 | Hit@10 | R@3 | R@10 | P-Hit@1 | MRR | Pool@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | all | 20 | 0.85 | 0.90 | 0.95 | 0.80 | 0.90 | 0.85 | 0.89 | 1.00 |
| bge-m3 + re-ranker | all | 20 | 1.00 | 1.00 | 1.00 | 0.93 | 0.93 | 0.95 | 0.97 | 1.00 |
| bge-m3-ft-all | all | 20 | 0.90 | 1.00 | 1.00 | 0.90 | 0.97 | 0.90 | 0.95 | 1.00 |
| bge-m3-ft-all + re-ranker | all | 20 | 1.00 | 1.00 | 1.00 | 0.95 | 0.97 | 0.95 | 0.97 | 1.00 |
| bge-m3-ft-synthetic | all | 20 | 0.80 | 1.00 | 1.00 | 0.90 | 0.97 | 0.80 | 0.88 | 1.00 |
| bge-m3-ft-synthetic + re-ranker | all | 20 | 1.00 | 1.00 | 1.00 | 0.95 | 1.00 | 0.95 | 0.97 | 1.00 |

## primary trained

| method | subset | n | Hit@1 | Hit@3 | Hit@10 | R@3 | R@10 | P-Hit@1 | MRR | Pool@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | primary trained | 19 | 0.84 | 0.89 | 0.95 | 0.79 | 0.89 | 0.84 | 0.89 | 1.00 |
| bge-m3 + re-ranker | primary trained | 19 | 1.00 | 1.00 | 1.00 | 0.92 | 0.92 | 0.95 | 0.97 | 1.00 |
| bge-m3-ft-all | primary trained | 19 | 0.89 | 1.00 | 1.00 | 0.89 | 0.97 | 0.89 | 0.95 | 1.00 |
| bge-m3-ft-all + re-ranker | primary trained | 19 | 1.00 | 1.00 | 1.00 | 0.95 | 0.97 | 0.95 | 0.97 | 1.00 |
| bge-m3-ft-synthetic | primary trained | 19 | 0.79 | 1.00 | 1.00 | 0.89 | 0.97 | 0.79 | 0.88 | 1.00 |
| bge-m3-ft-synthetic + re-ranker | primary trained | 19 | 1.00 | 1.00 | 1.00 | 0.95 | 1.00 | 0.95 | 0.97 | 1.00 |

## primary held out

| method | subset | n | Hit@1 | Hit@3 | Hit@10 | R@3 | R@10 | P-Hit@1 | MRR | Pool@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | primary held out | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bge-m3 + re-ranker | primary held out | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bge-m3-ft-all | primary held out | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bge-m3-ft-all + re-ranker | primary held out | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bge-m3-ft-synthetic | primary held out | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bge-m3-ft-synthetic + re-ranker | primary held out | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Primary-article rank per question

overlap = share of the question's content words found in the gold articles' colloquial rewrite (vs original text).

| q | type | held out | overlap col / orig | bge-m3 | bge-m3 + re-ranker | bge-m3-ft-all | bge-m3-ft-all + re-ranker | bge-m3-ft-synthetic | bge-m3-ft-synthetic + re-ranker |
|---|---|---|---|---|---|---|---|---|---|
| u01 | colloquial |  | 0.50 / 0.50 | 1 | 1 | 1 | 1 | 1 | 1 |
| u02 | colloquial |  | 0.75 / 0.75 | 1 | 1 | 1 | 1 | 1 | 1 |
| u03 | colloquial | yes | 0.57 / 0.43 | 1 | 1 | 1 | 1 | 1 | 1 |
| u04 | colloquial |  | 0.33 / 0.33 | 2 | 1 | 2 | 1 | 2 | 1 |
| u05 | colloquial |  | 0.43 / 0.14 | 1 | 1 | 1 | 1 | 1 | 1 |
| u06 | colloquial |  | 0.38 / 0.00 | 12 | 1 | 1 | 1 | 3 | 1 |
| u07 | colloquial |  | 0.25 / 0.25 | 1 | 1 | 1 | 1 | 1 | 1 |
| u08 | colloquial |  | 0.45 / 0.18 | 1 | 1 | 1 | 1 | 1 | 1 |
| u09 | colloquial |  | 0.57 / 0.57 | 1 | 2 | 1 | 2 | 1 | 2 |
| u10 | colloquial |  | 0.14 / 0.29 | 1 | 1 | 1 | 1 | 1 | 1 |
| u11 | formal |  | 0.38 / 0.56 | 1 | 1 | 1 | 1 | 1 | 1 |
| u12 | formal |  | 0.14 / 0.43 | 1 | 1 | 2 | 1 | 2 | 1 |
| u13 | formal |  | 0.62 / 0.75 | 4 | 1 | 1 | 1 | 3 | 1 |
| u14 | formal |  | 0.62 / 0.75 | 1 | 1 | 1 | 1 | 1 | 1 |
| u15 | formal |  | 0.40 / 0.60 | 1 | 1 | 1 | 1 | 1 | 1 |
| u16 | formal |  | 0.33 / 0.83 | 1 | 1 | 1 | 1 | 1 | 1 |
| u17 | formal |  | 0.60 / 0.60 | 1 | 1 | 1 | 1 | 1 | 1 |
| u18 | formal |  | 0.44 / 0.44 | 1 | 1 | 1 | 1 | 1 | 1 |
| u19 | formal |  | 0.50 / 0.38 | 1 | 1 | 1 | 1 | 1 | 1 |
| u20 | formal |  | 0.55 / 0.73 | 1 | 1 | 1 | 1 | 1 | 1 |