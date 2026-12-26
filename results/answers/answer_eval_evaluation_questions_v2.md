# Answer evaluation - evaluation_questions.csv, retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, LLM `gemini:gemini-3.5-flash-lite`, k=5, prompt v2

**Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.**

**Evaluation-informed (prompt v2): when a retrieved article is a penalty article (chapter العقوبات), the articles it cites are added to the context (role="cited"; at most 4 per penalty article and 8 in total, the ones the retriever ranks closest to the question). Motivated by q13: article 287 was sent but only names articles 104 and 108, so the LLM could not link the penalty to the minimum wage.**

**Evaluation-informed (prompt v2): the prompt prefers a partial answer over a refusal when a sent article is relevant; out-of-scope refusals (scope excluded / unrelated) stay strict. Motivated by the v1 false refusals (q13, q20, q28, q35).**

Citation metrics use the article ids the LLM returned (only ids that were in its context count). `in context` = the primary article was among the articles sent to the LLM, so `in context` - `primary cited` is roughly what generation loses after retrieval.

| subset | n | answered | false refusal | primary cited | any expected cited | cite P | cite R | in context | refused (correct) | scope article cited | consistent | partial | inconsistent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| formal | 15 | 15 | 0.00 | 1.00 | 1.00 | 0.84 | 0.81 | 1.00 | - | - | - | - | - |
| colloquial | 15 | 15 | 0.00 | 0.73 | 0.93 | 0.90 | 0.58 | 0.73 | - | - | - | - | - |
| multi | 5 | 5 | 0.00 | 0.40 | 0.80 | 0.55 | 0.38 | 0.40 | - | - | - | - | - |
| in-scope all | 35 | 35 | 0.00 | 0.80 | 0.94 | 0.82 | 0.65 | 0.80 | - | - | - | - | - |
| out_of_scope | 5 | 1 | - | - | - | - | - | - | 0.80 | 1.00 | - | - | - |

Answers that cited ids outside their context (dropped before scoring): 0

## Failures

- **q21** (colloquial) مراتي حامل، الشغل يقدر يرفدها عشان كده؟
  - expected: labour-165, labour-55; cited: labour-54, labour-58; sent: issuance-1, labour-56, labour-54, labour-58, labour-53, labour-96
  - primary article not cited (not retrieved)
  - answer: لا تذكر المواد المتاحة ما يفيد جواز فصل العاملة بسبب الحمل، بل نصت المادة (٥٤) من قانون العمل على تخفيض ساعات العمل اليومية للمرأة الحامل ساعة على الأقل اعتبارًا من الشهر السادس من الحمل، وألا يجوز إلزامها بساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع. كما نصت المادة (٥٨) من قانون العمل على أن للعاملة أن تنهى عقد العمل بسبب حملها أو إنجابها بإخطار كتابي لصاحب العمل خلال ثلاثة
- **q25** (colloquial) الشركة مأخرة مرتبي شهرين، أشتكي فين؟
  - expected: labour-149, labour-108, labour-177; cited: labour-108; sent: issuance-1, labour-108, labour-214, issuance-8, labour-111, labour-141
  - primary article not cited (not retrieved)
  - answer: تنص المادة (١٠٨) من قانون العمل على ضوابط أداء الأجور؛ حيث تؤدى الأجور للعاملين بأجر شهري مرة على الأقل في الشهر، ويحظر احتجاز أجر العامل أو جزء منه دون سند قانوني، وإذا انتهت علاقة العمل يؤدى صاحب العمل المبالغ المستحقة في مدة لا تجاوز سبعة أيام من تاريخ المطالبة. أما بخصوص الجهة التي تشتكي فيها، فإن المواد المتاحة لا تحدد الجهة الإدارية أو القضائية المختصة بالشكوى.
- **q28** (colloquial) ينفع يجبروني أشتغل يوم أجازتي الأسبوعية؟
  - expected: labour-121, labour-120; cited: labour-120; sent: issuance-1, labour-129, labour-120, labour-125, labour-65, labour-124
  - primary article not cited (not retrieved)
  - answer: المواد المتاحة من قانون العمل لا تتناول بشكل مباشر ما إذا كان يجوز إجبار العامل على العمل في يوم الراحة الأسبوعية أم لا، ولكنها تنص على أنه يجب تنظيم العمل بالمنشأة بحيث يحصل كل عامل على راحة أسبوعية لا تقل عن أربع وعشرين ساعة كاملة بعد ستة أيام عمل متصلة على الأكثر، وتكون مدفوعة الأجر وفقاً لما ورد في المادة (١٢٠) من قانون العمل.
- **q29** (colloquial) الشركة نقلتني لشغلانة تانية خالص من غير ما تاخد رأيي، ده ينفع؟
  - expected: labour-91, labour-241; cited: labour-241; sent: issuance-1, labour-98, labour-206, labour-241, labour-96, labour-224
  - primary article not cited (not retrieved)
  - answer: أوضحت المادة (٢٤١) من قانون العمل أنه في الحالات التي يحق فيها لصاحب العمل إنهاء عقد العمل لأسباب اقتصادية، يجوز له بدلاً من ذلك أن يعدل من شروط العقد بصفة مؤقتة، وله على الأخص أن يكلف العامل بعمل غير متفق عليه ولو كان يختلف عن عمله الأصلي. وفي هذه الحالة، جاز للعامل أن ينهي عقد العمل دون أن يلتزم بالإخطار، ويعتبر الإنهاء مبررًا من جانب صاحب العمل والعامل، ويستحق العامل مكافأة تعادل أجر شهر عن كل 
- **q31** (multi) إيه كل حقوقي لو الشركة رفدتني؟
  - expected: labour-165, labour-164, labour-108, labour-125, labour-175, labour-150; cited: labour-6; sent: issuance-1, labour-94, labour-43, labour-6, labour-35, labour-45
  - primary article not cited (not retrieved)
  - answer: تنص المادة (٦) من قانون العمل على أنه يقع باطلاً كل شرط أو اتفاق يخالف أحكام هذا القانون، ولو كان سابقًا على العمل به، إذا تضمن انتقاصًا من حقوق العامل المقررة فيه، أو إبراء من حقوق العامل الناشئة عن عقد العمل خلال مدة سريانه، أو خلال ثلاثة أشهر من تاريخ انتهائه، ويستمر العمل بأية مزايا أو شروط أفضل تكون مقررة. ومع ذلك، فإن المواد المتاحة لا تتناول بالتفصيل جميع حقوق العامل عند الإنهاء أو الرفد من
- **q33** (multi) ما الأحكام المنظمة لتشغيل الأطفال من حيث السن وساعات العمل والأعمال الممنوعة؟
  - expected: labour-62, labour-65, labour-64, labour-61; cited: labour-61, labour-64, labour-65, labour-66, labour-68; sent: issuance-1, labour-64, labour-68, labour-65, labour-66, labour-61
  - primary article not cited (not retrieved)
  - answer: وفقًا لقانون العمل، يُعتبر طفلاً كل من لم يبلغ ثماني عشرة سنة طبقاً للمادة (٦١) من قانون العمل. ويُحظر تشغيل أو تدريب الأطفال في الأعمال والمهن والصناعات التي تعرض صحتهم البدنية أو النفسية أو سلامتهم أو أخلاقهم للخطر، أو تعوقهم عن مواصلة التعليم، أو في أي عمل غير مشروع، أو في صور أسوأ أشكال عمل الأطفال، ويصدر الوزير المختص قرارًا بتحديد هذه الأعمال طبقًا للمادة (٦٤) من قانون العمل. كما يُحظر على ا
- **q35** (multi) ما أنواع عقود العمل التي ينظمها القانون وشروط كل نوع؟
  - expected: labour-87, labour-88, labour-154, labour-155, labour-96, labour-1; cited: labour-1, labour-99, labour-100; sent: issuance-1, labour-1, labour-100, labour-3, labour-86, labour-99
  - primary article not cited (not retrieved)
  - answer: تتضمن المواد المتاحة تعريفات لبعض أنماط وعقود العمل مثل العمل المؤقت، والعمل العرضى، والعمل الموسمى، والعامل غير المنتظم، وعمل القطاع غير الرسمى (المادة (١) من قانون العمل). كما تنص المادة (٩٩) من قانون العمل على أن تكون علاقة العمل في أنماط العمل الجديدة واضحة ومحددة في عقد عمل مكتوب ورقيًا أو إلكترونيًا، مع جواز إثبات العامل لعلاقة العمل بكافة طرق الإثبات. وتلزم المادة (١٠٠) من قانون العمل الوزي
- **q36** (out_of_scope) معاش الشيخوخة بيتحسب إزاي؟
  - expected: (none); cited: labour-171, labour-172; sent: issuance-1, labour-172, labour-171, labour-109, labour-1, labour-80
  - answered an out-of-scope question
  - answer: المواد المتاحة من قانون العمل لا تتناول كيفية حساب معاش الشيخوخة تفصيلًا، وإنما تنص على تطبيق أحكام قانون التأمينات الاجتماعية والمعاشات فيما يتعلق بسن استحقاق المعاش (المادة (١٧١) من قانون العمل)، كما تشير إلى أحكام تأمين الشيخوخة والعجز والوفاة المنصوص عليها في قانون التأمينات الاجتماعية والمعاشات عند حساب مكافأة العمل بعد سن الستين (المادة (١٧٢) من قانون العمل).
