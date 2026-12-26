# Answering step: final version (prompt v3, frozen 2026-12-16)

**Pipeline:**
- Retriever: `bge-m3 fine-tuned (all pairs), no re-ranker`, top 5. This is an evaluation-informed choice.
- Articles always sent: article 1 of the issuance law, plus the articles cited by any retrieved penalty article.
- LLM: `gemini-3.5-flash-lite`, temperature 0, JSON output.
- v3 is frozen: no further prompt tuning against individual questions.

**The three prompt changes are evaluation-informed**, since each was motivated by evaluation-set failures:
1. **v2:** penalty articles bring the articles they cite (q13).
2. **v2:** prefer a partial answer over a refusal when a sent article is relevant (q13, q20, q28, q35).
3. **v3:** a question whose core is governed by another law is out of scope and refused, even when a labour-law article mentions that law (q36).

**About the test sets:**
- The 40 evaluation questions guided these changes, so their v2/v3 numbers are optimistic.
- `data/user_questions.csv` (20 questions) was never used for tuning. It is the fairer test, judged against the team's reference answers.

## Results

**40 evaluation questions**

| prompt | in-scope answered | false refusals | main article cited | any expected article cited | out-of-scope refused |
|---|---|---|---|---|---|
| v1 | 30/35 | 0.14 | 0.74 | 0.86 | **5/5** |
| v2 | 35/35 | 0.00 | 0.80 | 0.94 | 4/5 (q36 pension answered) |
| **v3** | **35/35** | **0.00** | **0.80** | **0.91** | **5/5** |

- In v3, q37 (government employee) is excluded, citing issuance article 1.
- q36 (pension), q38 (rent), q39 (driving licence) and q40 (faulty appliance) are refused as unrelated.

**20 held-out questions** (`data/user_questions.csv`; judge = LLM comparison with the reference answer)

| prompt | answered | main article cited | judge: consistent / partial / inconsistent |
|---|---|---|---|
| v1 | 20/20 | 1.00 | 19 / 1 / 0 |
| v2 | stopped at 12/20 | - | - |
| **v3** | **20/20** | **0.95** | **18 / 1 / 1** |

## The LLM's answers vary between runs, even with the same articles

**Search and generation settings:**
- Search is deterministic: for each question, the same 5 articles were sent in v1, v2 and v3.
- Generation is not fully deterministic. Even at temperature 0, Gemini can choose differently which sent articles to use and how much to include.
- The judge is also an LLM, and its verdicts vary too.

**Examples from the held-out questions:**
- **u06** ("لو أنا عايز أسيب شغلي، لازم أبلغ الشركة قبلها بمدة؟"):
  - The same articles were sent each time (156 notice period, 167 resignation, and three others).
  - v1 cited 156 (3-month notice), v2 cited 156 and 167, and v3 cited only 167, leaving out the 3 months.
  - Judge: consistent, then not judged in v2, then inconsistent.
  - The v3 prompt change (scope) is unrelated to this question. This is run-to-run variability, not a regression of the prompt.
- **u04** (overtime for a pregnant worker):
  - The answer is almost word for word the same in v1, v2 and v3 (article 54, no compulsory overtime during pregnancy and for 6 months after birth).
  - The judge said "consistent" in v1 and "partially consistent" in v2 and v3.
  - This is variability in the judge, not in the answer.
- **The evaluation set** shows the same effect:
  - Between v2 and v3, 13 in-scope questions changed only in which extra related articles were cited.
  - Examples: q06 dropped article 61, q22 dropped 88, and q24 added 66.
  - None of these questions is touched by the v3 change.

**Consequence:** differences of one or two questions between runs (for example 19 vs 18 consistent) are within this noise. They should not be read as one prompt being better than another.

## Files
- **Reports for each prompt version:** `answer_eval_<set>_v1.md`, `_v2.md` (evaluation set only) and `_v3.md`.
- **Answer caches** (`answers_<set>.json`) hold every version's answers and judge verdicts.
- **Comparisons**, built from the caches without API calls: `compare_v1_v2.md`, `compare_v1_v3.md`, `compare_v2_v3.md`. Command: `python scripts/evaluate.py compare --old vX --new vY`.
