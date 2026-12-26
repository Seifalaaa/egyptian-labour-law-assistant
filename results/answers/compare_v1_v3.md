# Answer evaluation: prompt v1 vs v3

Retriever `bge-m3 fine-tuned (all pairs), no re-ranker`, k=5, LLM `gemini:gemini-3.5-flash-lite`.

**Evaluation-informed (prompt v2): when a retrieved article is a penalty article (chapter العقوبات), the articles it cites are added to the context (role="cited"; at most 4 per penalty article and 8 in total, the ones the retriever ranks closest to the question). Motivated by q13: article 287 was sent but only names articles 104 and 108, so the LLM could not link the penalty to the minimum wage.**

**Evaluation-informed (prompt v2): the prompt prefers a partial answer over a refusal when a sent article is relevant; out-of-scope refusals (scope excluded / unrelated) stay strict. Motivated by the v1 false refusals (q13, q20, q28, q35).**

**Evaluation-informed (prompt v3): a question whose core is governed by another law (e.g. how a pension is calculated, social-insurance contributions, rent, traffic, consumer protection) is scope "unrelated" and refused, even when a sent labour-law article mentions or refers to that law. Motivated by q36, which v2 answered from articles 171/172 instead of refusing.**

## evaluation_questions.csv

**formal**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v1 | 15 | 14 | 0.07 | 0.93 | 0.93 | 0.90 | 0.73 | 1.00 |
| v3 | 15 | 15 | 0.00 | 1.00 | 1.00 | 0.94 | 0.81 | 1.00 |

**colloquial**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v1 | 15 | 13 | 0.13 | 0.67 | 0.87 | 0.82 | 0.49 | 0.73 |
| v3 | 15 | 15 | 0.00 | 0.73 | 0.93 | 0.85 | 0.56 | 0.73 |

**multi**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v1 | 5 | 3 | 0.40 | 0.40 | 0.60 | 0.60 | 0.35 | 0.40 |
| v3 | 5 | 5 | 0.00 | 0.40 | 0.60 | 0.52 | 0.35 | 0.40 |

**in-scope all**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context |
|---|---|---|---|---|---|---|---|---|
| v1 | 35 | 30 | 0.14 | 0.74 | 0.86 | 0.82 | 0.57 | 0.80 |
| v3 | 35 | 35 | 0.00 | 0.80 | 0.91 | 0.84 | 0.63 | 0.80 |

**out_of_scope**

| version | n | refused (correct) | scope article cited |
|---|---|---|---|
| v1 | 5 | 1.00 | 1.00 |
| v3 | 5 | 1.00 | 1.00 |

**Questions whose outcome changed**

- **q03** (formal, expected labour-89, labour-88): v1: answered, cited labour-88, labour-89 → v3: answered, cited labour-88, labour-89, labour-99
  - v3 answer: وفقًا للمادة (٨٩) من قانون العمل، يلتزم صاحب العمل بتحرير عقد العمل كتابة باللغة العربية من أربع نسخ. ومع ذلك، إذا لم يوجد عقد مكتوب، فيكون لكل من العامل وصاحب العمل الحق في إثبات علاقة العمل، ومدتها، وجميع الحقوق المترتبة عليها بطرق الإثبات كافة، وذلك طبقًا لما نصت عليه المادة (٨٩) والمادة (٩٩) من قانون العمل. كما تعتبر المادة (٨٨) أن عقد العمل يُ
- **q12** (formal, expected labour-246, labour-247, labour-248, labour-249, labour-250, labour-251, labour-252, labour-253, labour-267): v1: answered, cited labour-246, labour-252, labour-267 → v3: answered, cited labour-252, labour-246, labour-267
  - v3 answer: تلتزم المنشأة وفروعها بتوفير وسائل السلامة والصحة المهنية وتأمين بيئة العمل بما يكفل الوقاية من كل خطر ينشأ عن العمل داخل الأماكن الضيقة والمغلقة طبقاً للمادة (٢٥٢) من قانون العمل. كما تلتزم المنشأة وفروعها بتوفير وسائل السلامة والصحة المهنية وتأمين بيئة العمل في أماكن العمل وفقاً لمعايير التعرض والحدود العتبية بما يكفل الوقاية من المخاطر الفيزيائي
- **q13** (formal, expected labour-287, labour-108, labour-104): v1: refused, cited - → v3: answered, cited labour-104, labour-287
  - v3 answer: تلتزم المنشآت الخاضعة لأحكام قانون العمل بتنفيذ قرارات المجلس القومى للأجور وفقاً للمادة (١٠٤) من قانون العمل، ويُعاقب صاحب العمل الذي يخالف أحكام هذه المادة بغرامة لا تقل عن ألف جنيه ولا تزيد على عشرين ألف جنيه، وتتعدد الغرامة بتعدد العمال الذين وقعت في شأنهم الجريمة، وتضاعف الغرامة في حالة العود وفقاً للمادة (٢٨٧) من قانون العمل.
- **q14** (formal, expected labour-231, labour-232, labour-233, labour-234): v1: answered, cited labour-231 → v3: answered, cited labour-231, labour-233, labour-234
  - v3 answer: للعمال حق الإضراب عن العمل للمطالبة بما يرونه محققًا لمصالحهم المهنية والاقتصادية والاجتماعية، وذلك وفقاً لما تقرره المادة (٢٣١) من قانون العمل. ويكون هذا الحق مقيداً بعدة شروط وضوابط نصت عليها المواد المرفقة، وهي: ١) استنفاد طرق التسوية الودية للمنازعات المنصوص عليها في القانون، وفقاً للمادة (٢٣١) من قانون العمل. ٢) أن يتم إعلان الإضراب وتنظيمه من
- **q15** (formal, expected labour-96, labour-97, labour-99): v1: answered, cited labour-96, labour-59 → v3: answered, cited labour-59, labour-96
  - v3 answer: يعتبر العمل عن بعد نمطًا جديدًا من أنماط العمل، ويقصد به أداء العمل فى مكان يختلف عن المقر التقليدى للمنشأة، ويتم تنفيذه من خلال الوسائل التكنولوجية، وذلك وفقًا لما نصت عليه المادة (٩٦) من قانون العمل. كما نصت المادة (٥٩) من قانون العمل على أنه يجب على صاحب العمل فى حالة تشغيله عاملة أو أكثر أن يعلق فى أماكن العمل أو تجمع العمال نسخة من نظام تشغيل 
- **q20** (colloquial, expected labour-167): v1: refused, cited - → v3: answered, cited issuance-1, labour-167
  - v3 answer: وفقًا لقانون العمل، تنص المادة (١٦٧) من قانون العمل على أن يقدم العامل استقالته كتابة بشرط أن تكون موقعة من العامل أو من وكيله الخاص، ومعتمدة من الجهة الإدارية المختصة، ولا تنتهى خدمة العامل إلا بالقرار الصادر بقبول الاستقالة، ويكون للعامل الحق في الاستمرار أو العدول عنها خلال المدد المحددة. ولا تتناول النصوص المتاحة حالة التوقيع على استقالة مسبقة 
- **q26** (colloquial, expected labour-156, labour-167): v1: answered, cited labour-156, labour-167 → v3: answered, cited issuance-1, labour-156, labour-30, labour-167
  - v3 answer: إذا كان عقد العمل غير محدد المدة، جاز لأي من طرفيه إنهاؤه بشرط أن يخطر الطرف الآخر كتابة قبل الإنهاء بثلاثة أشهر وفقًا لما نصت عليه المادة (١٥٦) من قانون العمل. أما إذا كنت متدرجًا، فيشترط أن يخطر الطرف الراغب في إنهاء اتفاق التدرج الطرف الآخر بذلك قبل الإنهاء بثلاثة أيام على الأقل طبقا للمادة (٣٠) من قانون العمل. كما تتناول المواد تقديم الاستقالة 
- **q28** (colloquial, expected labour-121, labour-120): v1: refused, cited labour-120 → v3: answered, cited labour-120
  - v3 answer: تنص المادة (١٢٠) من قانون العمل على أنه يجب تنظيم العمل بالمنشأة بحيث يحصل كل عامل على راحة أسبوعية لا تقل عن أربع وعشرين ساعة كاملة بعد ستة أيام عمل متصلة على الأكثر، وتكون هذه الراحة مدفوعة الأجر في جميع الأحوال. واستثناءً من ذلك، يجوز في الأماكن البعيدة عن العمران وفي الأعمال التي تتطلب طبيعة العمل أو ظروف التشغيل فيها استمرار العمل، تجميع الراح
- **q29** (colloquial, expected labour-91, labour-241): v1: answered, cited issuance-1, labour-241 → v3: answered, cited labour-241
  - v3 answer: لا تتناول المواد المتاحة مسألة النقل لشغلانة أخرى كقاعدة عامة، ولكن توضح المادة (٢٤١) من قانون العمل أنه في الحالات التي يحق فيها لصاحب العمل إنهاء عقد العمل لأسباب اقتصادية، يجوز له بدلاً من ذلك تعديل شروط العقد بصفة مؤقتة ويكلف العامل بعمل غير متفق عليه ولو كان يختلف عن عمله الأصلي، ويكون للعامل في هذه الحالة الحق في إنهاء عقد العمل دون إخطار ويع
- **q31** (multi, expected labour-165, labour-164, labour-108, labour-125, labour-175, labour-150): v1: refused, cited - → v3: answered, cited labour-6
  - v3 answer: المواد المتاحة من قانون العمل لا تتناول تفاصيل حقوق العامل كاملة عند الفصل، ولكنها تنص على أنه يقع باطلاً كل شرط أو اتفاق يخالف أحكام القانون إذا تضمن انتقاصًا من حقوق العامل أو إبراءً منها خلال سريان عقد العمل أو خلال ثلاثة أشهر من انتهائه، وفقًا لما ورد في المادة (٦) من قانون العمل.
- **q33** (multi, expected labour-62, labour-65, labour-64, labour-61): v1: answered, cited labour-61, labour-64, labour-65 → v3: answered, cited issuance-1, labour-61, labour-64, labour-65, labour-68
  - v3 answer: نصت المواد المتعلقة بتشغيل الأطفال على الآتي: يعتبر طفلاً في تطبيق أحكام قانون العمل كل من لم يبلغ ثماني عشرة سنة (المادة (٦١) من قانون العمل). ويُحظر تشغيل أو تدريب الأطفال في الأعمال والمهن والصناعات التي تعرض صحتهم البدنية أو النفسية أو سلامتهم أو أخلاقهم للخطر أو تعوقهم عن التعليم، أو أي عمل غير مشروع أو صور أسوأ أشكال عمل الأطفال (المادة (٦٤) 
- **q35** (multi, expected labour-87, labour-88, labour-154, labour-155, labour-96, labour-1): v1: refused, cited labour-86, labour-99, labour-100 → v3: answered, cited labour-86, labour-99
  - v3 answer: توضح المواد المتاحة أن أحكام فصل عقد العمل الفردي تسري على العقد الذي يتعهد بمقتضاه عامل بأن يعمل لدى صاحب عمل تحت إدارته أو إشرافه لقاء أجر طبقًا لما ورد في المادة (٨٦) من قانون العمل، كما نصت المادة (٩٩) من قانون العمل على وجوب أن تكون علاقة العمل في أنماط العمل الجديدة واضحة ومحددة في عقد عمل مكتوب ورقيًا أو إلكترونيًا مع إجازة إثبات علاقة العمل

## user_questions.csv

**formal**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context | consistent / partial / inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 9/1/0 |
| v3 | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 | 10/0/0 |

**colloquial**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context | consistent / partial / inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 10 | 10 | 0.00 | 1.00 | 1.00 | 0.90 | 0.85 | 1.00 | 10/0/0 |
| v3 | 10 | 10 | 0.00 | 0.90 | 1.00 | 0.90 | 0.90 | 1.00 | 8/1/1 |

**in-scope all**

| version | n | answered | false_refusal | primary_cited | any_cited | cite_P | cite_R | in_context | consistent / partial / inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 20 | 20 | 0.00 | 1.00 | 1.00 | 0.93 | 0.93 | 1.00 | 19/1/0 |
| v3 | 20 | 20 | 0.00 | 0.95 | 1.00 | 0.91 | 0.95 | 1.00 | 18/1/1 |

**Questions whose outcome changed**

- **u01** (colloquial, expected labour-117): v1: answered, cited labour-117, labour-121, judge consistent → v3: answered, cited issuance-1, labour-117, labour-121, judge consistent
  - v3 answer: وفقًا للمادة (١١٧) من قانون العمل، لا يجوز تشغيل العامل تشغيلًا فعليًا أكثر من ثماني ساعات في اليوم، أو ثمان وأربعين ساعة في الأسبوع، ولا تدخل في ذلك الفترات المخصصة لتناول الطعام والراحة. ومع ذلك، يجوز لصاحب العمل عدم التقيد بهذا الحد إذا كان التشغيل بقصد مواجهة ضرورات عمل غير عادية أو ظروف استثنائية بشرط إبلاغ الجهة الإدارية المختصة خلال سبعة أيا
- **u02** (colloquial, expected labour-125, labour-124): v1: answered, cited labour-125, judge consistent → v3: answered, cited issuance-1, labour-124, labour-125, judge consistent
  - v3 answer: يحدد صاحب العمل مواعيد الإجازة السنوية حسب مقتضيات العمل وظروفه، ولا يجوز قطعها إلا لأسباب قوية تقتضيها مصلحة العمل وفقًا لما نصت عليه المادة (١٢٥) من قانون العمل. كما يلتزم صاحب العمل بمنح العامل إجازة سنوية بأجر حسب المدد المحددة قانونًا (المادة (١٢٤) من قانون العمل)، ولا يجوز للعامل النزول عن إجازته، ويثبت سقوط حق العامل في المقابل النقدي للإجاز
- **u04** (colloquial, expected labour-54): v1: answered, cited issuance-1, labour-54, judge consistent → v3: answered, cited labour-54, judge partially_consistent
  - v3 answer: لا يجوز لصاحب العمل إلزام العاملة الحامل بساعات عمل إضافية طوال مدة الحمل وحتى نهاية ستة أشهر من تاريخ الوضع، بحسب ما نصت عليه المادة (٥٤) من قانون العمل.
- **u06** (colloquial, expected labour-156, labour-167): v1: answered, cited labour-156, judge consistent → v3: answered, cited labour-167, judge inconsistent
  - v3 answer: نعم، إذا أردت تقديم استقالتك، فيجب أن تقدمها كتابة لصاحب العمل بشرط أن تكون موقعة منك أو من وكيلك الخاص ومعتمدة من الجهة الإدارية المختصة، ووفقاً لما ورد في المادة (١٦٧) من قانون العمل، عليك أن تستمر في العمل إلى أن تبت جهة عملك في الاستقالة خلال عشرة أيام من تاريخ تقديمها، وإلا تعتبر مقبولة بفوات هذه المدة. ولا تنتهي خدمتك إلا بالقرار الصادر بقبول
- **u14** (formal, expected labour-171): v1: answered, cited labour-171, judge partially_consistent → v3: answered, cited labour-171, judge consistent
  - v3 answer: لا يجوز تحديد سن للتقاعد تقل عن ستين سنة، وفقاً لما تنص عليه المادة (١٧١) من قانون العمل. ومع ذلك، تجدر الإشارة إلى أن المواد المتاحة لا تتناول تفاصيل استثناءات سن التقاعد إن وجدت.
- **u15** (formal, expected labour-88, labour-89): v1: answered, cited labour-88, labour-89, judge consistent → v3: answered, cited labour-88, labour-89, labour-99, judge consistent
  - v3 answer: إذا لم يوجد عقد مكتوب أو لم ينص العقد على مدته، أو إذا كان العقد مبرمًا لمدة محددة واستمر الطرفان في تنفيذه بعد انتهاء المدة دون اتفاق مكتوب بينهما، يُعتبر عقد العمل غير محدد المدة منذ إبرامه وفقاً للمادة (٨٨) من قانون العمل. ويكون لكل من العامل وصاحب العمل الحق في إثبات علاقة العمل ومدتها وجميع الحقوق المترتبة عليها بكافة طرق الإثبات وفقاً للمادتي
