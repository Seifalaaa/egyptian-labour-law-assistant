# Answer evaluation - user_questions.csv, retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, LLM `gemini:gemini-3.5-flash-lite`, k=5, prompt v1

**Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.**

Citation metrics use the article ids the LLM returned (only ids that were in its context count). `in context` = the primary article was among the articles sent to the LLM, so `in context` - `primary cited` is roughly what generation loses after retrieval.

| subset | n | answered | false refusal | primary cited | any expected cited | cite P | cite R | in context | refused (correct) | scope article cited | consistent | partial | inconsistent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| formal | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | - | - | 0.90 | 0.10 | 0.00 |
| colloquial | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.90 | 0.85 | 1.00 | - | - | 1.00 | 0.00 | 0.00 |
| in-scope all | 20 | 20 | 0.00 | 1.00 | 1.00 | 0.93 | 0.93 | 1.00 | - | - | 0.95 | 0.05 | 0.00 |

Answers that cited ids outside their context (dropped before scoring): 0

## Failures

- **u14** (formal) هل يجوز تحديد سن التقاعد للعامل بأقل من ستين عامًا؟
  - expected: labour-171; cited: labour-171; sent: issuance-1, labour-171, labour-172, labour-28, labour-61, labour-273
  - judge: partially_consistent - أغفلت إجابة النظام جواز إنهاء العقد عند بلوغ سن الستين ما لم يكن محدد المدة ويمتد لما بعدها.
  - answer: لا يجوز تحديد سن للتقاعد تقل عن ستين سنة، وذلك وفقًا لما تنص عليه المادة (١٧١) من قانون العمل.
