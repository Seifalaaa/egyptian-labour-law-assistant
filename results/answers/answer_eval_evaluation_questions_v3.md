# Answer evaluation - evaluation_questions.csv, retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, LLM `gemini:gemini-3.5-flash-lite`, k=5, prompt v3

**Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.**

**Evaluation-informed (prompt v2): when a retrieved article is a penalty article (chapter العقوبات), the articles it cites are added to the context (role="cited"; at most 4 per penalty article and 8 in total, the ones the retriever ranks closest to the question). Motivated by q13: article 287 was sent but only names articles 104 and 108, so the LLM could not link the penalty to the minimum wage.**

**Evaluation-informed (prompt v2): the prompt prefers a partial answer over a refusal when a sent article is relevant; out-of-scope refusals (scope excluded / unrelated) stay strict. Motivated by the v1 false refusals (q13, q20, q28, q35).**

**Evaluation-informed (prompt v3): a question whose core is governed by another law (e.g. how a pension is calculated, social-insurance contributions, rent, traffic, consumer protection) is scope "unrelated" and refused, even when a sent labour-law article mentions or refers to that law. Motivated by q36, which v2 answered from articles 171/172 instead of refusing.**

Citation metrics use the article ids the LLM returned (only ids that were in its context count). `in context` = the primary article was among the articles sent to the LLM, so `in context` - `primary cited` is roughly what generation loses after retrieval.

| subset | n | answered | false refusal | primary cited | any expected cited | cite P | cite R | in context | refused (correct) | scope article cited | consistent | partial | inconsistent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| formal | 15 | 15 | 0.00 | 1.00 | 1.00 | 0.94 | 0.81 | 1.00 | - | - | - | - | - |
| colloquial | 15 | 15 | 0.00 | 0.73 | 0.93 | 0.85 | 0.56 | 0.73 | - | - | - | - | - |
| multi | 5 | 5 | 0.00 | 0.40 | 0.60 | 0.52 | 0.35 | 0.40 | - | - | - | - | - |
| in-scope all | 35 | 35 | 0.00 | 0.80 | 0.91 | 0.84 | 0.63 | 0.80 | - | - | - | - | - |
| out_of_scope | 5 | 0 | - | - | - | - | - | - | 1.00 | 1.00 | - | - | - |

Answers that cited ids outside their context (dropped before scoring): 0

## Failures

- **q21** (colloquial) مراتي حامل، الشغل يقدر يرفدها عشان كده؟
  - expected: labour-165, labour-55; cited: labour-54; sent: issuance-1, labour-56, labour-54, labour-58, labour-53, labour-96
  - primary article not cited (not retrieved)
  - answer: وفقًا للمادة (٥٤) من قانون العمل، تخفض ساعات العمل اليومية للمرأة الحامل ساعة على الأقل اعتبارًا من الشهر السادس من الحمل، ولا يجوز لصاحب العمل إلزامها بساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع. ومع ذلك، لا تذكر المواد المتاحة بشكل صريح ما إذا كان يجوز فصل العاملة بسبب الحمل أم لا.
- **q25** (colloquial) الشركة مأخرة مرتبي شهرين، أشتكي فين؟
  - expected: labour-149, labour-108, labour-177; cited: labour-108; sent: issuance-1, labour-108, labour-214, issuance-8, labour-111, labour-141
  - primary article not cited (not retrieved)
  - answer: وفقًا للمواد المتاحة من قانون العمل، يحظر احتجاز أجر العامل أو جزء منه دون سند قانوني، ويجب على صاحب العمل أداء الأجور والمبالغ المستحقة للعامل طبقًا للمواعيد المقررة (المادة (١٠٨) من قانون العمل). ومع ذلك، لا توضح المواد المتاحة الجهة المحددة التي يجب تقديم الشكوى إليها.
- **q28** (colloquial) ينفع يجبروني أشتغل يوم أجازتي الأسبوعية؟
  - expected: labour-121, labour-120; cited: labour-120; sent: issuance-1, labour-129, labour-120, labour-125, labour-65, labour-124
  - primary article not cited (not retrieved)
  - answer: تنص المادة (١٢٠) من قانون العمل على أنه يجب تنظيم العمل بالمنشأة بحيث يحصل كل عامل على راحة أسبوعية لا تقل عن أربع وعشرين ساعة كاملة بعد ستة أيام عمل متصلة على الأكثر، وتكون هذه الراحة مدفوعة الأجر في جميع الأحوال. واستثناءً من ذلك، يجوز في الأماكن البعيدة عن العمران وفي الأعمال التي تتطلب طبيعة العمل أو ظروف التشغيل فيها استمرار العمل، تجميع الراحات الأسبوعية المستحقة للعامل عن مدة لا تجاوز ثماني
- **q29** (colloquial) الشركة نقلتني لشغلانة تانية خالص من غير ما تاخد رأيي، ده ينفع؟
  - expected: labour-91, labour-241; cited: labour-241; sent: issuance-1, labour-98, labour-206, labour-241, labour-96, labour-224
  - primary article not cited (not retrieved)
  - answer: لا تتناول المواد المتاحة مسألة النقل لشغلانة أخرى كقاعدة عامة، ولكن توضح المادة (٢٤١) من قانون العمل أنه في الحالات التي يحق فيها لصاحب العمل إنهاء عقد العمل لأسباب اقتصادية، يجوز له بدلاً من ذلك تعديل شروط العقد بصفة مؤقتة ويكلف العامل بعمل غير متفق عليه ولو كان يختلف عن عمله الأصلي، ويكون للعامل في هذه الحالة الحق في إنهاء عقد العمل دون إخطار ويعتبر إنهاءً مبرراً مع استحقاقه لمكافأة تعادل أجر شه
- **q31** (multi) إيه كل حقوقي لو الشركة رفدتني؟
  - expected: labour-165, labour-164, labour-108, labour-125, labour-175, labour-150; cited: labour-6; sent: issuance-1, labour-94, labour-43, labour-6, labour-35, labour-45
  - primary article not cited (not retrieved)
  - answer: المواد المتاحة من قانون العمل لا تتناول تفاصيل حقوق العامل كاملة عند الفصل، ولكنها تنص على أنه يقع باطلاً كل شرط أو اتفاق يخالف أحكام القانون إذا تضمن انتقاصًا من حقوق العامل أو إبراءً منها خلال سريان عقد العمل أو خلال ثلاثة أشهر من انتهائه، وفقًا لما ورد في المادة (٦) من قانون العمل.
- **q33** (multi) ما الأحكام المنظمة لتشغيل الأطفال من حيث السن وساعات العمل والأعمال الممنوعة؟
  - expected: labour-62, labour-65, labour-64, labour-61; cited: issuance-1, labour-61, labour-64, labour-65, labour-68; sent: issuance-1, labour-64, labour-68, labour-65, labour-66, labour-61
  - primary article not cited (not retrieved)
  - answer: نصت المواد المتعلقة بتشغيل الأطفال على الآتي: يعتبر طفلاً في تطبيق أحكام قانون العمل كل من لم يبلغ ثماني عشرة سنة (المادة (٦١) من قانون العمل). ويُحظر تشغيل أو تدريب الأطفال في الأعمال والمهن والصناعات التي تعرض صحتهم البدنية أو النفسية أو سلامتهم أو أخلاقهم للخطر أو تعوقهم عن التعليم، أو أي عمل غير مشروع أو صور أسوأ أشكال عمل الأطفال (المادة (٦٤) من قانون العمل). كما يُحظر تشغيل الطفل أكثر من ست 
- **q35** (multi) ما أنواع عقود العمل التي ينظمها القانون وشروط كل نوع؟
  - expected: labour-87, labour-88, labour-154, labour-155, labour-96, labour-1; cited: labour-86, labour-99; sent: issuance-1, labour-1, labour-100, labour-3, labour-86, labour-99
  - primary article not cited (not retrieved)
  - answer: توضح المواد المتاحة أن أحكام فصل عقد العمل الفردي تسري على العقد الذي يتعهد بمقتضاه عامل بأن يعمل لدى صاحب عمل تحت إدارته أو إشرافه لقاء أجر طبقًا لما ورد في المادة (٨٦) من قانون العمل، كما نصت المادة (٩٩) من قانون العمل على وجوب أن تكون علاقة العمل في أنماط العمل الجديدة واضحة ومحددة في عقد عمل مكتوب ورقيًا أو إلكترونيًا مع إجازة إثبات علاقة العمل بكافة طرق الإثبات. ولا تذكر المواد المتاحة تفاصيل
