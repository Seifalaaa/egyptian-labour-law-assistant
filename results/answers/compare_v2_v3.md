# Answer evaluation: prompt v2 vs v3

Retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, k=5, LLM `gemini:gemini-3.5-flash-lite`.

**Evaluation-informed (prompt v2): when a retrieved article is a penalty article (chapter العقوبات), the articles it cites are added to the context (role="cited"; at most 4 per penalty article and 8 in total, the ones the retriever ranks closest to the question). Motivated by q13: article 287 was sent but only names articles 104 and 108, so the LLM could not link the penalty to the minimum wage.**

**Evaluation-informed (prompt v2): the prompt prefers a partial answer over a refusal when a sent article is relevant; out-of-scope refusals (scope excluded / unrelated) stay strict. Motivated by the v1 false refusals (q13, q20, q28, q35).**

**Evaluation-informed (prompt v3): a question whose core is governed by another law (e.g. how a pension is calculated, social-insurance contributions, rent, traffic, consumer protection) is scope "unrelated" and refused, even when a sent labour-law article mentions or refers to that law. Motivated by q36, which v2 answered from articles 171/172 instead of refusing.**

## evaluation_questions.csv

**formal**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v2 | 15 | 15 | 0.00 | 1.00 | 1.00 | 0.84 | 0.81 | 1.00 |
| v3 | 15 | 15 | 0.00 | 1.00 | 1.00 | 0.94 | 0.81 | 1.00 |

**colloquial**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v2 | 15 | 15 | 0.00 | 0.73 | 0.93 | 0.90 | 0.58 | 0.73 |
| v3 | 15 | 15 | 0.00 | 0.73 | 0.93 | 0.85 | 0.56 | 0.73 |

**multi**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v2 | 5 | 5 | 0.00 | 0.40 | 0.80 | 0.55 | 0.38 | 0.40 |
| v3 | 5 | 5 | 0.00 | 0.40 | 0.60 | 0.52 | 0.35 | 0.40 |

**in-scope all**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v2 | 35 | 35 | 0.00 | 0.80 | 0.94 | 0.82 | 0.65 | 0.80 |
| v3 | 35 | 35 | 0.00 | 0.80 | 0.91 | 0.84 | 0.63 | 0.80 |

**out_of_scope**

| version | n | refused (correct) | scope article cited |
|---|---|---|---|
| v2 | 5 | 0.80 | 1.00 |
| v3 | 5 | 1.00 | 1.00 |

**Questions whose outcome changed**

- **q06** (formal, expected labour-62): v2: answered, cited labour-61, labour-62 → v3: answered, cited labour-62
  - v3 answer: يُحظر تشغيل الأطفال قبل بلوغهم خمس عشرة سنة، ومع ذلك يجوز تدريبهم متى بلغت سنهم أربع عشرة سنة بما لا يعوقهم عن مواصلة التعليم، وذلك طبقاً لما ورد في المادة (٦٢) من قانون العمل.
- **q10** (formal, expected labour-143, labour-140): v2: answered, cited labour-139, labour-143 → v3: answered, cited labour-143
  - v3 answer: وفقًا لقانون العمل، لا يجوز لصاحب العمل أن يوقع جزاء الخصم على العامل عن المخالفة الواحدة بما يزيد على خمسة أيام من الأجر الأساسي، كما لا يجوز أن يقتطع من هذا الأجر وفاء للجزاءات التى يوقعها أكثر من أجر خمسة أيام فى الشهر الواحد (المادة (١٤٣) من قانون العمل). ولا تتناول المواد المتاحة تفاصيل أخرى بشأن حالات الخصم الاستثنائية.
- **q13** (formal, expected labour-287, labour-108, labour-104): v2: answered, cited issuance-1, labour-104, labour-287 → v3: answered, cited labour-104, labour-287
  - v3 answer: تلتزم المنشآت الخاضعة لأحكام قانون العمل بتنفيذ قرارات المجلس القومى للأجور وفقاً للمادة (١٠٤) من قانون العمل، ويُعاقب صاحب العمل الذي يخالف أحكام هذه المادة بغرامة لا تقل عن ألف جنيه ولا تزيد على عشرين ألف جنيه، وتتعدد الغرامة بتعدد العمال الذين وقعت في شأنهم الجريمة، وتضاعف الغرامة في حالة العود وفقاً للمادة (٢٨٧) من قانون العمل.
- **q14** (formal, expected labour-231, labour-232, labour-233, labour-234): v2: answered, cited labour-231, labour-233, labour-234, labour-235 → v3: answered, cited labour-231, labour-233, labour-234
  - v3 answer: للعمال حق الإضراب عن العمل للمطالبة بما يرونه محققًا لمصالحهم المهنية والاقتصادية والاجتماعية، وذلك وفقاً لما تقرره المادة (٢٣١) من قانون العمل. ويكون هذا الحق مقيداً بعدة شروط وضوابط نصت عليها المواد المرفقة، وهي: ١) استنفاد طرق التسوية الودية للمنازعات المنصوص عليها في القانون، وفقاً للمادة (٢٣١) من قانون العمل. ٢) أن يتم إعلان الإضراب وتنظيمه من
- **q20** (colloquial, expected labour-167): v2: answered, cited labour-167 → v3: answered, cited issuance-1, labour-167
  - v3 answer: وفقًا لقانون العمل، تنص المادة (١٦٧) من قانون العمل على أن يقدم العامل استقالته كتابة بشرط أن تكون موقعة من العامل أو من وكيله الخاص، ومعتمدة من الجهة الإدارية المختصة، ولا تنتهى خدمة العامل إلا بالقرار الصادر بقبول الاستقالة، ويكون للعامل الحق في الاستمرار أو العدول عنها خلال المدد المحددة. ولا تتناول النصوص المتاحة حالة التوقيع على استقالة مسبقة 
- **q21** (colloquial, expected labour-165, labour-55): v2: answered, cited labour-54, labour-58 → v3: answered, cited labour-54
  - v3 answer: وفقًا للمادة (٥٤) من قانون العمل، تخفض ساعات العمل اليومية للمرأة الحامل ساعة على الأقل اعتبارًا من الشهر السادس من الحمل، ولا يجوز لصاحب العمل إلزامها بساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع. ومع ذلك، لا تذكر المواد المتاحة بشكل صريح ما إذا كان يجوز فصل العاملة بسبب الحمل أم لا.
- **q22** (colloquial, expected labour-89, labour-88, labour-288): v2: answered, cited labour-89, labour-88 → v3: answered, cited labour-89
  - v3 answer: يلتزم صاحب العمل بتحرير عقد العمل كتابة باللغة العربية من أربع نسخ، ويحتفظ صاحب العمل بنسخة، وتسلم نسخة للعامل، وتودع الثالثة بمكتب التأمين الاجتماعي المختص، والنسخة الرابعة بالجهة الإدارية المختصة بحسب المادة (٨٩) من قانون العمل. وإذا لم يوجد عقد مكتوب، فيكون لك الحق في إثبات علاقة العمل، ومدتها، وجميع الحقوق المترتبة عليها بطرق الإثبات كافة، كما 
- **q24** (colloquial, expected labour-62, labour-64, labour-65): v2: answered, cited labour-62, labour-64, labour-65 → v3: answered, cited labour-62, labour-64, labour-65, labour-66
  - v3 answer: وفقًا لقانون العمل، يُحظر تشغيل الأطفال قبل بلوغهم خمس عشرة سنة، ومع ذلك يجوز تدريبهم متى بلغت سنهم أربع عشرة سنة بما لا يعوقهم عن مواصلة التعليم، وذلك طبقًا لما تنص عليه المادة (٦٢) من قانون العمل. كما تفرض المادة (٦٦) من قانون العمل التزامات على صاحب العمل الذي يقوم بتشغيل أو تدريب طفل مثل إبلاغ الجهة الإدارية بأسماء الأطفال وتوفير سكن منفصل، وتو
- **q26** (colloquial, expected labour-156, labour-167): v2: answered, cited labour-156, labour-167 → v3: answered, cited issuance-1, labour-156, labour-30, labour-167
  - v3 answer: إذا كان عقد العمل غير محدد المدة، جاز لأي من طرفيه إنهاؤه بشرط أن يخطر الطرف الآخر كتابة قبل الإنهاء بثلاثة أشهر وفقًا لما نصت عليه المادة (١٥٦) من قانون العمل. أما إذا كنت متدرجًا، فيشترط أن يخطر الطرف الراغب في إنهاء اتفاق التدرج الطرف الآخر بذلك قبل الإنهاء بثلاثة أيام على الأقل طبقا للمادة (٣٠) من قانون العمل. كما تتناول المواد تقديم الاستقالة 
- **q30** (colloquial, expected labour-40, labour-41, labour-291): v2: answered, cited labour-40, labour-52 → v3: answered, cited labour-40
  - v3 answer: تتم مزاولة عمليات إلحاق المصريين للعمل بالداخل أو الخارج عن طريق الوزارة المختصة أو عبر وكالات التشغيل الخاصة التي تتخذ شكل الشركة المساهمة، أو التوصية بالأسهم، أو ذات المسئولية المحدودة أو الشخص الواحد والمرخص لها بذلك من الوزارة المختصة، وذلك وفقًا لما تنص عليه المادة (٤٠) من قانون العمل. ولا تذكر المواد المتاحة تفاصيل أخرى حول شروط ترخيص المكاتب
- **q32** (multi, expected labour-54, labour-55, labour-56, labour-57, labour-58, labour-60): v2: answered, cited issuance-1, labour-54, labour-56, labour-57, labour-58 → v3: answered, cited labour-54, labour-58, labour-56, labour-57
  - v3 answer: وفقًا لمواد قانون العمل المتاحة، فإن حقوق المرأة العاملة تشمل ما يلي: 1- تخفيض ساعات العمل اليومية للمرأة الحامل ساعة على الأقل اعتبارًا من الشهر السادس من الحمل، وعدم جواز إجبارها على ساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع (المادة (٥٤) من قانون العمل). 2- الحق في إجازة وضع لمدة أربعة أشهر مدفوعة الأجر (مع خصم ما يلتزم ص
- **q33** (multi, expected labour-62, labour-65, labour-64, labour-61): v2: answered, cited labour-61, labour-64, labour-65, labour-66, labour-68 → v3: answered, cited issuance-1, labour-61, labour-64, labour-65, labour-68
  - v3 answer: نصت المواد المتعلقة بتشغيل الأطفال على الآتي: يعتبر طفلاً في تطبيق أحكام قانون العمل كل من لم يبلغ ثماني عشرة سنة (المادة (٦١) من قانون العمل). ويُحظر تشغيل أو تدريب الأطفال في الأعمال والمهن والصناعات التي تعرض صحتهم البدنية أو النفسية أو سلامتهم أو أخلاقهم للخطر أو تعوقهم عن التعليم، أو أي عمل غير مشروع أو صور أسوأ أشكال عمل الأطفال (المادة (٦٤) 
- **q35** (multi, expected labour-87, labour-88, labour-154, labour-155, labour-96, labour-1): v2: answered, cited labour-1, labour-99, labour-100 → v3: answered, cited labour-86, labour-99
  - v3 answer: توضح المواد المتاحة أن أحكام فصل عقد العمل الفردي تسري على العقد الذي يتعهد بمقتضاه عامل بأن يعمل لدى صاحب عمل تحت إدارته أو إشرافه لقاء أجر طبقًا لما ورد في المادة (٨٦) من قانون العمل، كما نصت المادة (٩٩) من قانون العمل على وجوب أن تكون علاقة العمل في أنماط العمل الجديدة واضحة ومحددة في عقد عمل مكتوب ورقيًا أو إلكترونيًا مع إجازة إثبات علاقة العمل
- **q36** (out_of_scope, expected -): v2: answered, cited labour-171, labour-172 → v3: refused, cited -
  - v3 answer: قانون العمل لا يتناول هذه المسألة حيث يحكمها قانون آخر.
- **q38** (out_of_scope, expected -): v2: refused, cited issuance-1 → v3: refused, cited -
  - v3 answer: قانون العمل لا يتناول هذه المسألة، وإنما يحكمها قانون الإيجار.

## user_questions.csv

**formal**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context | consistent / partial / inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 2 | 2 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2/0/0 |
| v3 | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | 10/0/0 |

**colloquial**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context | consistent / partial / inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.90 | 0.90 | 1.00 | 9/1/0 |
| v3 | 10 | 10 | 0.00 | 0.90 | 1.00 | 0.90 | 0.90 | 1.00 | 8/1/1 |

**in-scope all**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context | consistent / partial / inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 12 | 12 | 0.00 | 1.00 | 1.00 | 0.92 | 0.92 | 1.00 | 11/1/0 |
| v3 | 20 | 20 | 0.00 | 0.95 | 1.00 | 0.91 | 0.95 | 1.00 | 18/1/1 |

**Questions whose outcome changed**

- **u01** (colloquial, expected labour-117): v2: answered, cited labour-117, labour-121, judge consistent → v3: answered, cited issuance-1, labour-117, labour-121, judge consistent
  - v3 answer: وفقًا للمادة (١١٧) من قانون العمل، لا يجوز تشغيل العامل تشغيلًا فعليًا أكثر من ثماني ساعات في اليوم، أو ثمان وأربعين ساعة في الأسبوع، ولا تدخل في ذلك الفترات المخصصة لتناول الطعام والراحة. ومع ذلك، يجوز لصاحب العمل عدم التقيد بهذا الحد إذا كان التشغيل بقصد مواجهة ضرورات عمل غير عادية أو ظروف استثنائية بشرط إبلاغ الجهة الإدارية المختصة خلال سبعة أيا
- **u02** (colloquial, expected labour-125, labour-124): v2: answered, cited issuance-1, labour-125, judge consistent → v3: answered, cited issuance-1, labour-124, labour-125, judge consistent
  - v3 answer: يحدد صاحب العمل مواعيد الإجازة السنوية حسب مقتضيات العمل وظروفه، ولا يجوز قطعها إلا لأسباب قوية تقتضيها مصلحة العمل وفقًا لما نصت عليه المادة (١٢٥) من قانون العمل. كما يلتزم صاحب العمل بمنح العامل إجازة سنوية بأجر حسب المدد المحددة قانونًا (المادة (١٢٤) من قانون العمل)، ولا يجوز للعامل النزول عن إجازته، ويثبت سقوط حق العامل في المقابل النقدي للإجاز
- **u06** (colloquial, expected labour-156, labour-167): v2: answered, cited labour-156, labour-167, judge consistent → v3: answered, cited labour-167, judge inconsistent
  - v3 answer: نعم، إذا أردت تقديم استقالتك، فيجب أن تقدمها كتابة لصاحب العمل بشرط أن تكون موقعة منك أو من وكيلك الخاص ومعتمدة من الجهة الإدارية المختصة، ووفقاً لما ورد في المادة (١٦٧) من قانون العمل، عليك أن تستمر في العمل إلى أن تبت جهة عملك في الاستقالة خلال عشرة أيام من تاريخ تقديمها، وإلا تعتبر مقبولة بفوات هذه المدة. ولا تنتهي خدمتك إلا بالقرار الصادر بقبول
