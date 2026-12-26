# Step 3 - re-ranker and dynamic k

Pool: bge-m3 top-20 on the final index. Re-ranker: `BAAI/bge-reranker-v2-m3` (sigmoid score in [0, 1]); each article is represented by its best-matching chunk. The primary article is in the pool for 30/35 in-scope questions, which caps P-Hit@1 at 0.86.

## Rank metrics (in-scope questions)

| method | subset | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | R@1 | R@3 | R@5 | R@10 | P-Hit@1 | MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | formal | 15 | 0.60 | 0.87 | 0.87 | 0.93 | 0.60 | 0.77 | 0.79 | 0.85 | 0.53 | 0.68 |
| bge-m3 | colloquial | 15 | 0.33 | 0.53 | 0.53 | 0.67 | 0.33 | 0.39 | 0.39 | 0.53 | 0.27 | 0.38 |
| bge-m3 | multi | 5 | 0.60 | 0.80 | 0.80 | 0.80 | 0.60 | 0.60 | 0.51 | 0.57 | 0.20 | 0.40 |
| bge-m3 | all | 35 | 0.49 | 0.71 | 0.71 | 0.80 | 0.49 | 0.58 | 0.58 | 0.67 | 0.37 | 0.51 |
| bge-m3 + re-ranker | formal | 15 | 0.80 | 0.93 | 1.00 | 1.00 | 0.80 | 0.76 | 0.83 | 0.87 | 0.67 | 0.80 |
| bge-m3 + re-ranker | colloquial | 15 | 0.27 | 0.53 | 0.67 | 0.87 | 0.27 | 0.40 | 0.48 | 0.64 | 0.27 | 0.37 |
| bge-m3 + re-ranker | multi | 5 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.60 | 0.47 | 0.60 | 0.40 | 0.50 |
| bge-m3 + re-ranker | all | 35 | 0.57 | 0.74 | 0.83 | 0.91 | 0.57 | 0.58 | 0.63 | 0.73 | 0.46 | 0.57 |

## Dynamic k vs fixed top-k (in-scope questions)

Dynamic: keep articles with re-ranker score > t, at least 1, at most 10. P, R, F1 are per-question then averaged; k = mean number of articles returned. Leave-one-out thresholds ranged 0.779-0.797.

| method | subset | n | P | R | F1 | k |
|---|---|---|---|---|---|---|
| dynamic, t=0.797 tuned in-sample (optimistic) | formal | 15 | 0.76 | 0.72 | 0.69 | 1.73 |
| dynamic, t=0.797 tuned in-sample (optimistic) | colloquial | 15 | 0.27 | 0.19 | 0.21 | 1.00 |
| dynamic, t=0.797 tuned in-sample (optimistic) | multi | 5 | 0.75 | 0.28 | 0.36 | 1.80 |
| dynamic, t=0.797 tuned in-sample (optimistic) | all | 35 | 0.55 | 0.43 | 0.44 | 1.43 |
| dynamic, leave-one-out threshold (honest) | formal | 15 | 0.72 | 0.72 | 0.67 | 1.80 |
| dynamic, leave-one-out threshold (honest) | colloquial | 15 | 0.27 | 0.19 | 0.21 | 1.00 |
| dynamic, leave-one-out threshold (honest) | multi | 5 | 0.75 | 0.28 | 0.36 | 1.80 |
| dynamic, leave-one-out threshold (honest) | all | 35 | 0.53 | 0.43 | 0.43 | 1.46 |
| fixed top-1, re-ranked | formal | 15 | 0.80 | 0.58 | 0.63 | 1.00 |
| fixed top-1, re-ranked | colloquial | 15 | 0.27 | 0.19 | 0.21 | 1.00 |
| fixed top-1, re-ranked | multi | 5 | 0.80 | 0.15 | 0.25 | 1.00 |
| fixed top-1, re-ranked | all | 35 | 0.57 | 0.35 | 0.40 | 1.00 |
| fixed top-3, re-ranked | formal | 15 | 0.36 | 0.72 | 0.44 | 3.00 |
| fixed top-3, re-ranked | colloquial | 15 | 0.27 | 0.40 | 0.31 | 3.00 |
| fixed top-3, re-ranked | multi | 5 | 0.60 | 0.35 | 0.44 | 3.00 |
| fixed top-3, re-ranked | all | 35 | 0.35 | 0.53 | 0.38 | 3.00 |
| fixed top-5, re-ranked | formal | 15 | 0.28 | 0.81 | 0.37 | 5.00 |
| fixed top-5, re-ranked | colloquial | 15 | 0.20 | 0.48 | 0.27 | 5.00 |
| fixed top-5, re-ranked | multi | 5 | 0.44 | 0.42 | 0.42 | 5.00 |
| fixed top-5, re-ranked | all | 35 | 0.27 | 0.61 | 0.34 | 5.00 |
| fixed top-10, re-ranked | formal | 15 | 0.18 | 0.87 | 0.27 | 10.00 |
| fixed top-10, re-ranked | colloquial | 15 | 0.14 | 0.64 | 0.23 | 10.00 |
| fixed top-10, re-ranked | multi | 5 | 0.32 | 0.60 | 0.41 | 10.00 |
| fixed top-10, re-ranked | all | 35 | 0.18 | 0.73 | 0.27 | 10.00 |
| fixed top-1, bge-m3 only | formal | 15 | 0.60 | 0.48 | 0.52 | 1.00 |
| fixed top-1, bge-m3 only | colloquial | 15 | 0.33 | 0.22 | 0.26 | 1.00 |
| fixed top-1, bge-m3 only | multi | 5 | 0.60 | 0.12 | 0.19 | 1.00 |
| fixed top-1, bge-m3 only | all | 35 | 0.49 | 0.32 | 0.36 | 1.00 |
| fixed top-3, bge-m3 only | formal | 15 | 0.36 | 0.74 | 0.45 | 3.00 |
| fixed top-3, bge-m3 only | colloquial | 15 | 0.24 | 0.39 | 0.29 | 3.00 |
| fixed top-3, bge-m3 only | multi | 5 | 0.60 | 0.35 | 0.44 | 3.00 |
| fixed top-3, bge-m3 only | all | 35 | 0.34 | 0.53 | 0.38 | 3.00 |
| fixed top-5, bge-m3 only | formal | 15 | 0.25 | 0.77 | 0.35 | 5.00 |
| fixed top-5, bge-m3 only | colloquial | 15 | 0.15 | 0.39 | 0.21 | 5.00 |
| fixed top-5, bge-m3 only | multi | 5 | 0.48 | 0.45 | 0.46 | 5.00 |
| fixed top-5, bge-m3 only | all | 35 | 0.24 | 0.56 | 0.30 | 5.00 |

## Threshold curve (all 35 in-scope; min 1 / max 10)

Last two columns: the 'allow 0' variant (no minimum) - how many in-scope questions would wrongly get no article, and how many of the 4 out-of-scope questions with no answer correctly get none.

| t | P | R | F1 | k | in-scope empty (allow 0) | out-of-scope empty (allow 0) |
|---|---|---|---|---|---|---|
| 0.01 | 0.25 | 0.55 | 0.28 | 5.60 | 9.00 | 3.00 |
| 0.05 | 0.30 | 0.51 | 0.29 | 4.31 | 14.00 | 3.00 |
| 0.1 | 0.34 | 0.51 | 0.33 | 3.60 | 17.00 | 3.00 |
| 0.2 | 0.40 | 0.50 | 0.37 | 2.83 | 17.00 | 4.00 |
| 0.3 | 0.43 | 0.50 | 0.39 | 2.63 | 18.00 | 4.00 |
| 0.5 | 0.44 | 0.45 | 0.39 | 2.00 | 18.00 | 4.00 |
| 0.7 | 0.48 | 0.43 | 0.40 | 1.69 | 20.00 | 4.00 |
| 0.797 | 0.53 | 0.43 | 0.43 | 1.46 | 20.00 | 4.00 |
| 0.9 | 0.54 | 0.40 | 0.41 | 1.20 | 22.00 | 4.00 |

## Out-of-scope questions

In-scope top-1 re-ranker scores: min 0.000, median 0.218, max 0.999.

- **q36** معاش الشيخوخة بيتحسب إزاي؟ - top-1 labour-172 score 0.154; returned with t=0.797: 1 article(s)
- **q37** أنا موظف في وزارة، إجازتي العارضة كام يوم؟ - top-1 labour-128 score 0.758; returned with t=0.797: 1 article(s); gold issuance-1 at re-ranked position not in pool
- **q38** صاحب الشقة عايز يزود الإيجار، ينفع؟ - top-1 labour-113 score 0.000; returned with t=0.797: 1 article(s)
- **q39** إزاي أطلع رخصة سواقة؟ - top-1 labour-34 score 0.000; returned with t=0.797: 1 article(s)
- **q40** اشتريت جهاز طلع بايظ، أرجعه إزاي؟ - top-1 labour-151 score 0.000; returned with t=0.797: 1 article(s)

## Per question (in-scope): primary-article rank bge-m3 -> re-ranked, articles kept by dynamic k

- q01 (formal): 1 -> 1; kept ['labour-124', 'labour-125'] (gold ['labour-124'])
- q02 (formal): 1 -> 1; kept ['labour-117'] (gold ['labour-117'])
- q03 (formal): 3 -> 2; kept ['labour-88'] (gold ['labour-89', 'labour-88'])
- q04 (formal): 1 -> 1; kept ['labour-90'] (gold ['labour-90'])
- q05 (formal): 1 -> 1; kept ['labour-54'] (gold ['labour-54'])
- q06 (formal): 1 -> 1; kept ['labour-62'] (gold ['labour-62'])
- q07 (formal): 1 -> 1; kept ['labour-121'] (gold ['labour-121'])
- q08 (formal): 1 -> 1; kept ['labour-148', 'labour-145'] (gold ['labour-148', 'labour-174'])
- q09 (formal): 3 -> 1; kept ['labour-156', 'labour-164'] (gold ['labour-156'])
- q10 (formal): 2 -> 2; kept ['labour-148', 'labour-143'] (gold ['labour-143', 'labour-140'])
- q11 (formal): 2 -> 2; kept ['labour-124', 'labour-129'] (gold ['labour-129'])
- q12 (formal): 3 -> 5; kept ['labour-248', 'labour-253', 'labour-268', 'labour-249', 'labour-246', 'labour-247', 'labour-250'] (gold ['labour-246', 'labour-247', 'labour-248', 'labour-249', 'labour-250', 'labour-251', 'labour-252', 'labour-253', 'labour-267'])
- q13 (formal): 9 -> 4; kept ['labour-289'] (gold ['labour-287', 'labour-108', 'labour-104'])
- q14 (formal): 1 -> 1; kept ['labour-231'] (gold ['labour-231', 'labour-232', 'labour-233', 'labour-234'])
- q15 (formal): 11 -> 1; kept ['labour-96'] (gold ['labour-96', 'labour-97', 'labour-99'])
- q16 (colloquial): 80 -> 80; kept ['labour-41'] (gold ['labour-157', 'labour-148', 'labour-165'])
- q17 (colloquial): 1 -> 1; kept ['labour-124'] (gold ['labour-124'])
- q18 (colloquial): 1 -> 2; kept ['labour-287'] (gold ['labour-121', 'labour-117'])
- q19 (colloquial): 1 -> 1; kept ['labour-143'] (gold ['labour-143', 'labour-139', 'labour-141'])
- q20 (colloquial): 1 -> 1; kept ['labour-167'] (gold ['labour-167'])
- q21 (colloquial): 153 -> 153; kept ['labour-54'] (gold ['labour-165', 'labour-55'])
- q22 (colloquial): 6 -> 5; kept ['labour-164'] (gold ['labour-89', 'labour-88', 'labour-288'])
- q23 (colloquial): 2 -> 1; kept ['labour-270'] (gold ['labour-270', 'labour-131'])
- q24 (colloquial): 2 -> 3; kept ['labour-57'] (gold ['labour-62', 'labour-64', 'labour-65'])
- q25 (colloquial): 13 -> 11; kept ['labour-151'] (gold ['labour-149', 'labour-108', 'labour-177'])
- q26 (colloquial): 25 -> 25; kept ['labour-232'] (gold ['labour-156', 'labour-167'])
- q27 (colloquial): 12 -> 13; kept ['labour-291'] (gold ['labour-97', 'labour-96', 'labour-99'])
- q28 (colloquial): 9 -> 10; kept ['labour-124'] (gold ['labour-121', 'labour-120'])
- q29 (colloquial): 47 -> 47; kept ['labour-110'] (gold ['labour-91', 'labour-241'])
- q30 (colloquial): 9 -> 8; kept ['labour-245'] (gold ['labour-40', 'labour-41', 'labour-291'])
- q31 (multi): 30 -> 30; kept ['labour-94'] (gold ['labour-165', 'labour-164', 'labour-108', 'labour-125', 'labour-175', 'labour-150'])
- q32 (multi): 3 -> 1; kept ['labour-54'] (gold ['labour-54', 'labour-55', 'labour-56', 'labour-57', 'labour-58', 'labour-60'])
- q33 (multi): 2 -> 3; kept ['labour-65', 'labour-64', 'labour-62', 'labour-66'] (gold ['labour-62', 'labour-65', 'labour-64', 'labour-61'])
- q34 (multi): 1 -> 1; kept ['labour-141', 'labour-138'] (gold ['labour-141', 'labour-142', 'labour-138', 'labour-145', 'labour-146', 'labour-148'])
- q35 (multi): 7 -> 8; kept ['labour-1'] (gold ['labour-87', 'labour-88', 'labour-154', 'labour-155', 'labour-96', 'labour-1'])