# Egyptian Labour Law Assistant (RAG)

A question-answering system for **Egypt's Labour Law No. 14 of 2025** (قانون العمل رقم ١٤ لسنة ٢٠٢٥).
Ask in formal Arabic or in Egyptian colloquial Arabic. The system finds the relevant articles of the law and
answers **only from them**, citing article numbers. It says so when the law does not cover the question or the
person asking.

<p align="center">
  <img src="docs/images/app_answered.png" width="620" alt="An answered question: numbered points with citations, the cited articles as attachments, and a stamp listing the articles relied on">
</p>

## Features

- **Formal and colloquial questions.** A `bge-m3` embedding model fine-tuned on colloquial rewrites and
  synthetic questions finds the right article for questions like «ينفع يمشوني من غير سبب؟».
- **Grounded, cited answers.** Gemini answers only from the retrieved articles. Every claim names its article,
  and the system drops any citation that was not in the articles it sent.
- **Knows its limits.** Questions about people the law excludes (state employees, domestic workers) and questions
  governed by other laws (pensions, rent, traffic…) are refused, with the reason.
- **"Case file" web app.** The Streamlit UI is right-to-left and works on mobile. It shows the answer as numbered
  points, the cited articles in full, and a stamp showing whether the answer rests on the law.
- **Measured at every step.** Retrieval methods, the re-ranker, fine-tuning and the answers were each evaluated on
  40 evaluation questions and 20 held-out questions (see [Results](#results)).

## How it works

```mermaid
flowchart LR
    Q["Question<br/>(formal or colloquial)"] --> E["Fine-tuned bge-m3<br/>encoder"]
    E --> F["FAISS search<br/>311 articles / 348 chunks"]
    F --> K["Top-5 articles"]
    K --> C["Context builder<br/>+ scope article (issuance 1)<br/>+ articles cited by penalty articles"]
    C --> G["Gemini<br/>JSON: scope, answerable,<br/>answer, cited ids"]
    G --> V["Citation check<br/>(only ids that were sent)"]
    V --> U["Streamlit<br/>case-file UI"]
```

1. **Data.** The official gazette PDF is turned into 311 structured articles: 13 issuance articles and 298
   labour-law articles, each with its book, chapter and section titles.
2. **Retrieval.** Each article is one chunk, prefixed with its section titles. Article 1, the definitions, is
   split into one chunk per defined term. The fine-tuned `bge-m3` model embeds the chunks, and FAISS returns
   the 5 closest articles.
3. **Context.** Article 1 of the issuance law, which says who the law does *not* apply to, is always added.
   A retrieved penalty article also brings the articles it refers to.
4. **Answer.** Gemini (`gemini-3.5-flash-lite`, temperature 0) has to decide the scope first
   (covered / excluded / unrelated), then answer from the given articles only, then list the ids it relied on.
5. **UI.** The answer is shown as a case file: question, opinion, attachments.

The full design, the experiments and every decision are in **[docs/documentation.md](docs/documentation.md)**.

## Results

**Retrieval: is a correct article among the results?** The 35 in-scope evaluation questions are 15 formal,
15 colloquial and 5 that need several articles.

| Method | Hit@1 | Hit@3 | Hit@10 | MRR | Colloquial Hit@3 |
|---|---|---|---|---|---|
| BM25 | 0.40 | 0.60 | 0.71 | 0.41 | 0.20 |
| multilingual-e5-base | 0.46 | 0.60 | 0.80 | 0.45 | 0.33 |
| bge-m3 | 0.49 | 0.71 | 0.80 | 0.51 | 0.53 |
| Hybrid (BM25 + bge-m3) | 0.51 | 0.69 | 0.89 | 0.53 | 0.40 |
| bge-m3 + re-ranker | 0.57 | 0.74 | 0.91 | 0.57 | 0.53 |
| **bge-m3 fine-tuned (used)** | **0.60** | **0.89** | **0.94** | **0.59** | **0.87** |

On the **20 held-out questions** (never used for any decision), fine-tuning raised Hit@3 from 0.90 to **1.00**
and MRR from 0.89 to 0.95.

**Answers (final prompt v3)**

| Question set | Answered (in scope) | Main article cited | Out-of-scope refused | Judge: consistent / partial / inconsistent |
|---|---|---|---|---|
| 40 evaluation questions | 35/35 | 0.80 | 5/5 | – |
| 20 held-out questions | 20/20 | 0.95 | – | 18 / 1 / 1 |

Several choices were made after looking at failures on the 40 evaluation questions: the retriever, two index
fixes and the prompt changes. Their numbers on that set are therefore optimistic. The 20 held-out questions are
the fairer test. Details and caveats are in the [documentation](docs/documentation.md#10-limitations).

## Project structure

```
app.py                 Streamlit app (runs the pipeline, maps its output to the UI)
ui.py                  "Case file" look: layout, CSS, rendering
scripts/
  rag.py               search index + Gemini client + answering pipeline (all the app uses)
  data_prep.py         extract | generate | check | dedupe
  finetune.py          train | bundle | import
  evaluate.py          retrieval | rerank | finetuned | answers | compare
data/                  the law (PDF + extracted JSON), question sets, training data
results/               evaluation reports (.md), tables (.csv), per-question data (.json)
colab/                 notebook for fine-tuning on a free Colab GPU
docs/                  documentation and screenshots
assets/fonts/          Arabic fonts used by the UI
design/                the UI design reference
models/                the fine-tuned model (downloaded separately, see below)
index/                 embedding caches (created automatically)
```

## Setup

Tested with Python 3.14 on Windows 11. The app runs on CPU.

```bash
git clone https://github.com/Seifalaaa/egyptian-labour-law-assistant.git
cd egyptian-labour-law-assistant
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**1. Gemini API key.** Copy `.env.example` to `.env` and put your key in it. A free key from
[Google AI Studio](https://aistudio.google.com/apikey) is enough.

```
GEMINI_API_KEY=your-gemini-api-key
```

**2. The fine-tuned model (2.2 GB).** It is too large for GitHub. Download `bge-m3-ft-all.zip` from
**[Google Drive](https://drive.google.com/file/d/1-bipFsQVkJep2GzkeIIaNfvyoFCc3mkZ/view)**, keep the file name, and import it:

```bash
python scripts/finetune.py import "path/to/bge-m3-ft-all.zip"
```

This unpacks it into `models/bge-m3-ft-all/` and checks that it loads. Without it, the app still runs, using base
`bge-m3` + re-ranker (downloaded automatically), which is weaker on colloquial questions. You can also train it
yourself in about 5 minutes with [the Colab notebook](colab/finetune_bge_m3_colab.ipynb).

**3. Run the app.**

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501`. The first start loads the model and the index (about 25 s, once per server).

## Command-line tools

Each script has subcommands; add `--help` after any of them for its options.

```bash
python scripts/rag.py "إجازتي السنوية كام يوم؟"        # ask one question from the terminal

python scripts/data_prep.py extract data/labour_law_14_2025.pdf data/labour_law_articles.json
python scripts/data_prep.py generate --model <gemini-model>   # synthetic training questions (Gemini)
python scripts/data_prep.py check                             # checks on the synthetic questions
python scripts/data_prep.py dedupe                            # exclude near-duplicate questions

python scripts/finetune.py train --kinds all                  # fine-tune bge-m3 (GPU; see colab/)
python scripts/finetune.py bundle                             # zip what the Colab notebook needs
python scripts/finetune.py import <model.zip>                 # bring a trained model back

python scripts/evaluate.py retrieval                          # BM25 / e5 / bge-m3 / hybrid
python scripts/evaluate.py rerank                             # re-ranker and dynamic k
python scripts/evaluate.py finetuned                          # fine-tuned vs base model
python scripts/evaluate.py answers --llm gemini --judge       # answer quality (uses Gemini)
python scripts/evaluate.py compare --old v2 --new v3          # compare prompt versions (no API calls)
```

## Team

| Name | Student ID |
|---|---|
| Karim Ashraf Helmy Abdelkhalek | 412400910 |
| Farouk Ahmed Farouk El-Zebeiby | 412300313 |
| Mohamed Walid Elsayed Abdelhamid | 412300382 |
| Adham Mahmoud Abdelazim Mohamed | 412300168 |
| Farouz Amir Farouz Abdalla | 41210072 |
| Seif Alaa Eldin Elsayed | 412300250 |
| Fares Tarek Sobhy | 412300311 |

## Acknowledgements

- Law text: Labour Law No. 14 of 2025, Official Gazette issue 18 (continued), 3 May 2025.
- Models: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3),
  [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3),
  [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base), Google Gemini.
- Libraries: sentence-transformers, FAISS, rank-bm25, PyMuPDF, Streamlit.
