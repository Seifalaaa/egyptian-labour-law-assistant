# Answer evaluation - evaluation_questions.csv, retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, LLM `gemini:gemini-3.5-flash-lite`, k=5, prompt v1

**Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.**

Citation metrics use the article ids the LLM returned (only ids that were in its context count). `in context` = the primary article was among the articles sent to the LLM, so `in context` - `primary cited` is roughly what generation loses after retrieval.

| subset | n | answered | false refusal | primary cited | any expected cited | cite P | cite R | in context | refused (correct) | scope article cited | consistent | partial | inconsistent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| formal | 15 | 14 | 0.07 | 0.93 | 0.93 | 0.90 | 0.73 | 1.00 | - | - | - | - | - |
| colloquial | 15 | 13 | 0.13 | 0.67 | 0.87 | 0.82 | 0.49 | 0.73 | - | - | - | - | - |
| multi | 5 | 3 | 0.40 | 0.40 | 0.60 | 0.60 | 0.35 | 0.40 | - | - | - | - | - |
| in-scope all | 35 | 30 | 0.14 | 0.74 | 0.86 | 0.82 | 0.57 | 0.80 | - | - | - | - | - |
| out_of_scope | 5 | 0 | - | - | - | - | - | - | 1.00 | 1.00 | - | - | - |

Answers that cited ids outside their context (dropped before scoring): 0

## Failures

- **q13** (formal) ما عقوبة صاحب العمل الذي لا يلتزم بالحد الأدنى للأجور؟
  - expected: labour-287, labour-108, labour-104; cited: (none); sent: issuance-1, labour-297, labour-139, labour-294, labour-287, labour-292
  - false refusal (scope=covered, answerable=False)
  - answer: المواد المتاحة من قانون العمل لا تتناول هذه المسألة.
- **q20** (colloquial) خلوني أمضي على ورقة استقالة أول ما اتعينت، كده يقدروا يمشوني بيها في أي وقت؟
  - expected: labour-167; cited: (none); sent: issuance-1, labour-167, labour-158, labour-175, labour-156, labour-160
  - false refusal (scope=covered, answerable=False)
  - answer: المواد المتاحة من قانون العمل لا تتناول هذه المسألة المتعلقة بالتوقيع على استقالة مسبقة عند تعيين العامل.
- **q21** (colloquial) مراتي حامل، الشغل يقدر يرفدها عشان كده؟
  - expected: labour-165, labour-55; cited: labour-54; sent: issuance-1, labour-56, labour-54, labour-58, labour-53, labour-96
  - primary article not cited (not retrieved)
  - answer: وفقًا للمادة (٥٤) من قانون العمل، تخفض ساعات العمل اليومية للمرأة الحامل ساعة على الأقل اعتبارًا من الشهر السادس من الحمل، ولا يجوز لصاحب العمل إلزامها بساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع. ولا توجد في المواد المتاحة نصوص تجيز لصاحب العمل فصل العاملة بسبب الحمل.
- **q25** (colloquial) الشركة مأخرة مرتبي شهرين، أشتكي فين؟
  - expected: labour-149, labour-108, labour-177; cited: labour-108; sent: issuance-1, labour-108, labour-214, issuance-8, labour-111, labour-141
  - primary article not cited (not retrieved)
  - answer: تؤدى الأجور وغيرها من المبالغ المستحقة للعامل في أحد أيام العمل وفي مكانه بالعملة المتداولة قانونًا، أو في حساب العامل البنكي، ويحظر احتجاز أجر العامل أو جزء منه دون سند قانوني (المادة (١٠٨) من قانون العمل). أما بخصوص المكان الذي يجب الشكوى إليه أو الجهة المختصة بالنزاع، فإن المواد المتاحة من قانون العمل لا تتناول تفاصيل الجهة التي يُلجأ إليها في حال تأخر الأجر، مع العلم أن القانون قد تنظمه جهات أ
- **q28** (colloquial) ينفع يجبروني أشتغل يوم أجازتي الأسبوعية؟
  - expected: labour-121, labour-120; cited: labour-120; sent: issuance-1, labour-129, labour-120, labour-125, labour-65, labour-124
  - false refusal (scope=covered, answerable=False)
  - answer: المواد المتاحة من قانون العمل لا تتناول هذه المسألة، حيث تنص المادة (١٢٠) من قانون العمل على وجوب حصول العامل على راحة أسبوعية لا تقل عن أربع وعشرين ساعة كاملة بعد ستة أيام عمل متصلة على الأكثر وتكون مدفوعة الأجر، ولكن المواد المتاحة لا توضح ما إذا كان يجوز إجبار العامل على العمل في يوم الراحة الأسبوعية من عدمه.
- **q29** (colloquial) الشركة نقلتني لشغلانة تانية خالص من غير ما تاخد رأيي، ده ينفع؟
  - expected: labour-91, labour-241; cited: issuance-1, labour-241; sent: issuance-1, labour-98, labour-206, labour-241, labour-96, labour-224
  - primary article not cited (not retrieved)
  - answer: لا يجوز لصاحب العمل تعديل شروط عقد العمل أو تكليف العامل بعمل غير متفق عليه ويختلف عن عمله الأصلي إلا في حالة وجود أسباب اقتصادية تمكنه من إنهاء عقد العمل، حيث يجوز له بدلاً من الإنهاء تعديل شروط العقد بصفة مؤقتة وتكليف العامل بعمل غير متفق عليه وفقًا لما نصت عليه المادة (٢٤١) من قانون العمل.
- **q31** (multi) إيه كل حقوقي لو الشركة رفدتني؟
  - expected: labour-165, labour-164, labour-108, labour-125, labour-175, labour-150; cited: (none); sent: issuance-1, labour-94, labour-43, labour-6, labour-35, labour-45
  - false refusal (scope=covered, answerable=False)
  - answer: المواد المتاحة من قانون العمل لا تتناول تفاصيل الحقوق عند الفصل من العمل أو إنهاء العقد، وقد تنظمها مواد أخرى غير متوفرة في النصوص المتاحة.
- **q33** (multi) ما الأحكام المنظمة لتشغيل الأطفال من حيث السن وساعات العمل والأعمال الممنوعة؟
  - expected: labour-62, labour-65, labour-64, labour-61; cited: labour-61, labour-64, labour-65; sent: issuance-1, labour-64, labour-68, labour-65, labour-66, labour-61
  - primary article not cited (not retrieved)
  - answer: يعتبر طفلاً في تطبيق أحكام قانون العمل كل من لم يبلغ ثماني عشرة سنة وفقاً للمادة (٦١) من قانون العمل. ويُحظر تشغيل أو تدريب الأطفال في الأعمال والمهن والصناعات التي تعرض صحتهم البدنية أو النفسية أو سلامتهم أو أخلاقهم للخطر، أو تعوقهم عن مواصلة التعليم، أو في أي عمل غير مشروع، أو في صور أسوأ أشكال عمل الأطفال، كما يصدر الوزير المختص بالتنسيق مع المجلس القومى للطفولة والأمومة قرارًا بتحديد هذه الأعم
- **q35** (multi) ما أنواع عقود العمل التي ينظمها القانون وشروط كل نوع؟
  - expected: labour-87, labour-88, labour-154, labour-155, labour-96, labour-1; cited: labour-86, labour-99, labour-100; sent: issuance-1, labour-1, labour-100, labour-3, labour-86, labour-99
  - false refusal (scope=covered, answerable=False)
  - answer: المواد المتاحة من قانون العمل لا تتناول تفاصيل أنواع عقود العمل وشروط كل نوع بشكل كامل، حيث وردت إشارات عامة لعقد العمل الفردي وأنماط العمل الجديدة في المواد (٨٦) و(٩٩) و(١٠٠)، ولكنها لا توضح أنواع العقود بالكامل والشروط التفصيلية لكل نوع منها.
