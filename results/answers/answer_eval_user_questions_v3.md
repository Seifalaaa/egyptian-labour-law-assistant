# Answer evaluation - user_questions.csv, retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, LLM `gemini:gemini-3.5-flash-lite`, k=5, prompt v3

**Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.**

**Evaluation-informed (prompt v2): when a retrieved article is a penalty article (chapter العقوبات), the articles it cites are added to the context (role="cited"; at most 4 per penalty article and 8 in total, the ones the retriever ranks closest to the question). Motivated by q13: article 287 was sent but only names articles 104 and 108, so the LLM could not link the penalty to the minimum wage.**

**Evaluation-informed (prompt v2): the prompt prefers a partial answer over a refusal when a sent article is relevant; out-of-scope refusals (scope excluded / unrelated) stay strict. Motivated by the v1 false refusals (q13, q20, q28, q35).**

**Evaluation-informed (prompt v3): a question whose core is governed by another law (e.g. how a pension is calculated, social-insurance contributions, rent, traffic, consumer protection) is scope "unrelated" and refused, even when a sent labour-law article mentions or refers to that law. Motivated by q36, which v2 answered from articles 171/172 instead of refusing.**

Citation metrics use the article ids the LLM returned (only ids that were in its context count). `in context` = the primary article was among the articles sent to the LLM, so `in context` - `primary cited` is roughly what generation loses after retrieval.

| subset | n | answered | false refusal | primary cited | any expected cited | cite P | cite R | in context | refused (correct) | scope article cited | consistent | partial | inconsistent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| formal | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | - | - | 1.00 | 0.00 | 0.00 |
| colloquial | 10 | 10 | 0.00 | 0.90 | 1.00 | 0.90 | 0.90 | 1.00 | - | - | 0.80 | 0.10 | 0.10 |
| in-scope all | 20 | 20 | 0.00 | 0.95 | 1.00 | 0.91 | 0.95 | 1.00 | - | - | 0.90 | 0.05 | 0.05 |

Answers that cited ids outside their context (dropped before scoring): 0

## Failures

- **u04** (colloquial) لو واحدة حامل وبتشتغل، هل الشركة ممكن تجبرها تشتغل ساعات إضافية؟
  - expected: labour-54; cited: labour-54; sent: issuance-1, labour-56, labour-54, labour-59, labour-121, labour-65
  - judge: partially_consistent - أغفلت إجابة النظام النقطة الخاصة بتخفيض ساعات العمل اليومية ساعة على الأقل اعتبارًا من الشهر السادس.
  - answer: لا يجوز لصاحب العمل إلزام العاملة الحامل بساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع، بحسب ما نصت عليه المادة (٥٤) من قانون العمل.
- **u06** (colloquial) لو أنا عايز أسيب شغلي، لازم أبلغ الشركة قبلها بمدة؟
  - expected: labour-156, labour-167; cited: labour-167; sent: issuance-1, labour-156, labour-232, labour-260, labour-173, labour-167
  - primary article not cited
  - judge: inconsistent - إجابة النظام تتحدث عن الاستقالة ومدة 10 أيام، بينما الإجابة المرجعية تتحدث عن مهلة الإخطار قبل الإنهاء في العقد غير محدد المدة وهي ثلاثة أشهر.
  - answer: نعم، إذا أردت تقديم استقالتك، فيجب أن تقدمها كتابة لصاحب العمل بشرط أن تكون موقعة منك أو من وكيلك الخاص ومعتمدة من الجهة الإدارية المختصة، ووفقاً لما ورد في المادة (١٦٧) من قانون العمل، عليك أن تستمر في العمل إلى أن تبت جهة عملك في الاستقالة خلال عشرة أيام من تاريخ تقديمها، وإلا تعتبر مقبولة بفوات هذه المدة. ولا تنتهي خدمتك إلا بالقرار الصادر بقبول الاستقالة أو بفوات مدة العشرة أيام. ولم تذكر المو
