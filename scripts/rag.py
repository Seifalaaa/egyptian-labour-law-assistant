"""Everything the app uses, in three parts:

  search index  chunking, Arabic normalisation, BM25, dense (FAISS), hybrid, re-ranker
  LLM           Gemini (and an offline fake) behind one generate() interface
  answering     retrieve articles, send them with the question to the LLM, return a cited answer

Usage:  python scripts/rag.py "إجازتي السنوية كام يوم؟" --llm fake
        python scripts/rag.py "..." --llm gemini [--model gemini-3.5-flash] [--retriever "bge-m3 + re-ranker"]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests



# ================================================================================ search index
# Search index for the labour-law RAG: chunking, Arabic normalisation, BM25, dense (FAISS), hybrid.
#
# Normalisation is applied only to what goes into the index and to queries;
# data/labour_law_articles.json keeps the text exactly as printed.
#
# Retrieval works on chunks (one per article, except article 1 which is split into one
# chunk per defined term), but every retriever returns a ranking of *articles*:
# an article's score is the best score of any of its chunks.

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "data").is_dir())  # project folder
ARTICLES_JSON = ROOT / "data" / "labour_law_articles.json"
CACHE_DIR = ROOT / "index"

# --------------------------------------------------------------------------- normalisation
DIACRITICS = re.compile(r"[ً-ْٰـ]")  # harakat, tanween, shadda, sukun, dagger alef, tatweel
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
PUNCT = re.compile(r"[^\w\s]|_")


def normalize_light(text: str) -> str:
    """For embedding models: only strip diacritics/tatweel and unify digits (models saw natural text)."""
    text = DIACRITICS.sub("", text).translate(DIGITS)
    return re.sub(r"\s+", " ", text).strip()


def normalize_strong(text: str) -> str:
    """For BM25: also unify letter variants that are spelled inconsistently (gazette 'فى' vs user 'في')."""
    text = normalize_light(text)
    text = re.sub("[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


# Function words (formal + Egyptian colloquial), already in normalize_strong form.
STOPWORDS = set("""
في من علي الي الى عن ان او و ما لا لم لن هذا هذه ذلك تلك التي الذي الذين اللذين هو هي هم انا انت
احنا انتو كان كانت يكون تكون قد كل اي مع بين بعد قبل عند حتي اذا لو ثم كما ولا او ام بل
اللي ده دي دول ايه اية ازاي فين امتي مين ليه ليا ليك ليها عشان علشان كده كدا بقي بقالي
ينفع يقدر يقدروا هل ماذا كيف متي اين لماذا وما
""".split())

PREFIXES = ("وال", "فال", "بال", "كال", "لل", "ال")
PRON_SUFFIXES = ("هما", "كما", "تها", "تهم", "تنا", "ها", "هم", "هن", "كم", "كن", "نا", "ني", "ك", "ه", "ي")
NOUN_SUFFIXES = ("ات", "ون", "ين", "ان", "يه", "ه")


def light_stem(w: str) -> str:
    """Light10-style stemmer plus a rule for colloquial possessives (اجازتي -> اجاز, like الاجازه -> اجاز)."""
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            w = w[len(p):]
            break
    else:
        if w.startswith("و") and len(w) >= 4:
            w = w[1:]
    for s in PRON_SUFFIXES:  # possessive / object pronoun
        if w.endswith(s) and len(w) - len(s) >= 3:
            w = w[: -len(s)]
            if w.endswith("ت") and len(w) >= 4:  # taa marbuta before a suffix: اجازت(ي) -> اجاز(ه)
                w = w[:-1]
            break
    for s in NOUN_SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            w = w[: -len(s)]
            break
    return w


# Multi-word legal terms made only of stopwords; joined into one token before stopword removal.
# [evaluation-informed fix, step 2: "عن بعد" (remote work) was being deleted as two stopwords]
PHRASES = {"عن بعد": "عن_بعد"}


def bm25_tokens(text: str, stem: bool = True, phrase_fix: bool = True) -> list[str]:
    text = normalize_strong(text)
    if phrase_fix:
        for ph, tok in PHRASES.items():
            text = re.sub(rf"(?<!\S){ph}(?!\S)", tok, text)
    toks = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return [light_stem(t) for t in toks] if stem else toks


# --------------------------------------------------------------------------- chunking
TERM_START = re.compile(r"^[٠-٩]+\s*-")


def load_articles():
    return json.load(open(ARTICLES_JSON, encoding="utf-8"))["articles"]


def context_header(a: dict) -> str:
    """Titles of the book/chapter/section the article sits in (no labels like 'الكتاب الأول')."""
    titles = [a[k]["title"] for k in ("book", "chapter", "section", "subsection") if a.get(k)]
    if a["part"] == "issuance_law":
        titles = ["مواد إصدار قانون العمل"]
    return " - ".join(titles)


AR2EN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
EN2AR = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
CITATION_GROUP = re.compile(r"(?:المواد|المادتين|المادة)\s*\(([^)]*)\)|المادة\s+([٠-٩]+)\b")


def cited_articles(text: str) -> list[str]:
    """Article ids cited by a penalty article. Each list item's *leading* number is the article
    ("٨٢/البندين ١ و٢" -> 82; the band numbers are not articles)."""
    ids = []
    if "المادة السابعة من مواد إصدار" in text:
        ids.append("issuance-7")
    for group, single in CITATION_GROUP.findall(text):
        for item in (group.split("،") if group else [single]):
            m = re.match(r"\s*([٠-٩]+)", item)
            if m:
                ids.append(f"labour-{int(m.group(1).translate(AR2EN))}")
    return list(dict.fromkeys(ids))


def penalty_refs_text(a: dict, by_id: dict) -> str:
    """[evaluation-informed, step 2] Penalty articles only cite article numbers, so they never match
    the topic of a question. The law has no per-article titles, so we append the title of the
    chapter/section each cited article belongs to, grouped: "الأجور (المواد ١٠٤، ١٠٨)"."""
    groups = {}
    for cid in cited_articles(a["text"]):
        c = by_id[cid]
        title = context_header(c).split(" - ")[-1]
        groups.setdefault(title, []).append(str(c["article_number"]).translate(EN2AR))
    if not groups:
        return ""
    return "موضوعات المواد المعاقب على مخالفتها: " + "؛ ".join(
        f"{t} ({'المادة' if len(n) == 1 else 'المواد'} {'، '.join(n)})" for t, n in groups.items())


def is_penalty_article(a: dict) -> bool:
    return a["part"] == "labour_law" and (a.get("chapter") or {}).get("title") == "العقوبات"


def build_chunks(articles=None, with_header: bool = True, penalty_refs: bool = True) -> list[dict]:
    articles = articles or load_articles()
    by_id = {a["id"]: a for a in articles}
    chunks = []
    for a in articles:
        head = f"{context_header(a)} | {a['article_label']}" if with_header else a["article_label"]
        if a["id"] != "labour-1":
            text = f"{head}\n{a['text']}"
            if penalty_refs and is_penalty_article(a):
                refs = penalty_refs_text(a, by_id)
                text += f"\n{refs}" if refs else ""
            chunks.append({"chunk_id": a["id"], "article_id": a["id"], "text": text, "original_text": a["text"]})
            continue
        # article 1: one chunk per defined term; the sub-items of a term stay with it
        paras = a["text"].split("\n")
        intro, terms = paras[0], []
        for p in paras[1:]:
            if TERM_START.match(p) or not terms:
                terms.append([p])
            else:
                terms[-1].append(p)
        for i, t in enumerate(terms, 1):
            chunks.append({"chunk_id": f"labour-1#{i}", "article_id": a["id"],
                           "text": f"{head} (تعريفات)\n{intro}\n" + "\n".join(t),
                           "original_text": f"{intro}\n" + "\n".join(t)})
    return chunks


def articles_ranking(chunk_ids_scores, chunks) -> list[tuple[str, float]]:
    """Collapse a chunk-level ranking to an article-level one (max score per article)."""
    best = {}
    for idx, s in chunk_ids_scores:
        aid = chunks[idx]["article_id"]
        if aid not in best or s > best[aid]:
            best[aid] = s
    return sorted(best.items(), key=lambda kv: -kv[1])


# --------------------------------------------------------------------------- retrievers
class BM25Retriever:
    def __init__(self, chunks, stem=True, phrase_fix=True, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.chunks, self.stem, self.phrase_fix = chunks, stem, phrase_fix
        self.bm25 = BM25Okapi([bm25_tokens(c["text"], stem, phrase_fix) for c in chunks], k1=k1, b=b)

    def rank(self, query: str) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(bm25_tokens(query, self.stem, self.phrase_fix))
        return articles_ranking(enumerate(scores.tolist()), self.chunks)


DENSE_MODELS = {
    # name: (hf id, query prefix, passage prefix, max_seq_length)
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: ", 512),
    "bge-m3": ("BAAI/bge-m3", "", "", 2048),
}


MODELS_DIR = ROOT / "models"
FINETUNE_RUNS = {  # run name -> training pair kinds (see finetune.py train)
    "all": ("col_article", "col_question", "formal_question"),
    "synthetic": ("col_question", "formal_question"),
    "col_article": ("col_article",),
}


def finetuned_model_dir(run="all", base="bge-m3"):
    """The one place that names fine-tuned model folders: "finetune.py train" saves here and
    the answering part below loads from here, e.g. models/bge-m3-ft-all, models/bge-m3-ft-synthetic."""
    if run not in FINETUNE_RUNS:
        raise ValueError(f"unknown fine-tuning run {run!r}; choose from {list(FINETUNE_RUNS)}")
    return MODELS_DIR / f"{base}-ft-{run}"


def resolve_dense_model(name):
    """-> (model id or local path, query prefix, passage prefix, max_seq_length, cache tag).
    `name` is a key of DENSE_MODELS or a folder in models/ written by "finetune.py train"
    (its prefixes are those of its base model)."""
    if name in DENSE_MODELS:
        return (*DENSE_MODELS[name], name)
    path = MODELS_DIR / name
    if not (path / "config.json").exists():
        raise ValueError(f"unknown embedding model {name!r}: not in DENSE_MODELS and no {path}")
    report = path / "training_report.json"
    base = json.load(open(report, encoding="utf-8"))["base"] if report.exists() else "BAAI/bge-m3"
    _, qp, pp, max_len = next(v for v in DENSE_MODELS.values() if v[0] == base)
    weights = max(path.glob("*.safetensors"), key=lambda f: f.stat().st_mtime)
    tag = f"{name}-{int(weights.stat().st_mtime)}"  # a retrained model never reuses old embeddings
    return str(path), qp, pp, max_len, tag


def available_dense_models():
    local = sorted(p.name for p in MODELS_DIR.glob("*") if (p / "config.json").exists()) if MODELS_DIR.exists() else []
    return list(DENSE_MODELS) + local


class DenseEncoder:
    """A sentence-embedding model plus a per-text embedding cache (index/<model>.cache.npz),
    keyed by a hash of the exact passage text, so edited chunks are always re-encoded."""

    def __init__(self, name, batch_size=8):
        from sentence_transformers import SentenceTransformer
        hf_id, self.qp, self.pp, max_len, tag = resolve_dense_model(name)
        self.name, self.batch_size = name, batch_size
        self.model = SentenceTransformer(hf_id, device="cpu")
        self.model.max_seq_length = max_len
        CACHE_DIR.mkdir(exist_ok=True)
        self.cache_file = CACHE_DIR / f"{tag}.cache.npz"
        self.cache = dict(np.load(self.cache_file)) if self.cache_file.exists() else {}

    def n_tokens(self, text):
        return len(self.model.tokenizer(self.pp + normalize_light(text), truncation=False)["input_ids"])

    def encode_passages(self, texts):
        import hashlib
        keys = [hashlib.sha1((self.pp + normalize_light(t)).encode("utf-8")).hexdigest() for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
        if missing:
            emb = self.model.encode([self.pp + normalize_light(t) for _, t in missing], batch_size=self.batch_size,
                                    normalize_embeddings=True, show_progress_bar=len(missing) > 20,
                                    convert_to_numpy=True)
            self.cache.update({k: e for (k, _), e in zip(missing, emb)})
            np.savez(self.cache_file, **self.cache)
        return np.stack([self.cache[k] for k in keys]).astype(np.float32), len(missing)

    def encode_query(self, query):
        return self.model.encode([self.qp + normalize_light(query)], normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)


class DenseRetriever:
    """FAISS inner-product index over L2-normalised embeddings (inner product = cosine)."""

    def __init__(self, encoder: DenseEncoder, chunks):
        import faiss
        self.encoder, self.chunks = encoder, chunks
        emb, self.n_encoded = encoder.encode_passages([c["text"] for c in chunks])
        self.max_len = encoder.model.max_seq_length
        self.n_truncated = sum(encoder.n_tokens(c["text"]) > self.max_len for c in chunks)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def chunk_scores(self, query: str):
        scores, idx = self.index.search(self.encoder.encode_query(query), self.index.ntotal)
        return list(zip(idx[0].tolist(), scores[0].tolist()))

    def rank(self, query: str) -> list[tuple[str, float]]:
        return articles_ranking(self.chunk_scores(query), self.chunks)

    def best_chunk_per_article(self, query: str) -> dict:
        """article_id -> text of its best-matching chunk (used to feed the re-ranker)."""
        best = {}
        for idx, _ in self.chunk_scores(query):  # already sorted best-first
            best.setdefault(self.chunks[idx]["article_id"], self.chunks[idx]["text"])
        return best


class HybridRRF:
    """Reciprocal Rank Fusion of several article rankings: score = sum 1/(k + rank). Parameter-free
    apart from k=60 (the usual default), so nothing is tuned on the evaluation set."""

    def __init__(self, retrievers, k=60):
        self.retrievers, self.k = retrievers, k

    def rank(self, query: str) -> list[tuple[str, float]]:
        fused = {}
        for r in self.retrievers:
            for rank, (aid, _) in enumerate(r.rank(query), 1):
                fused[aid] = fused.get(aid, 0.0) + 1.0 / (self.k + rank)
        return sorted(fused.items(), key=lambda kv: -kv[1])


# --------------------------------------------------------------------------- re-ranker
RERANKER = "BAAI/bge-reranker-v2-m3"
RERANK_CACHE = CACHE_DIR / "rerank_cache.json"


class Reranker:
    """Cross-encoder re-ranker (sigmoid score in [0, 1]) with a score cache keyed by model + query + passage."""

    def __init__(self, model=RERANKER, max_length=1024, cache=True):
        from sentence_transformers import CrossEncoder
        self.name = model
        self.model = CrossEncoder(model, max_length=max_length, device="cpu")
        self.use_cache = cache
        self.cache = json.load(open(RERANK_CACHE, encoding="utf-8")) if cache and RERANK_CACHE.exists() else {}

    def score(self, query, passages):
        import hashlib
        keys = [hashlib.sha1(f"{self.name}|{query}|{p}".encode("utf-8")).hexdigest() for p in passages]
        todo = [(k, p) for k, p in zip(keys, passages) if k not in self.cache]
        if todo:
            scores = self.model.predict([(normalize_light(query), normalize_light(p)) for _, p in todo],
                                        batch_size=4, show_progress_bar=False)
            self.cache.update({k: float(s) for (k, _), s in zip(todo, scores)})
            if self.use_cache:
                json.dump(self.cache, open(RERANK_CACHE, "w", encoding="utf-8"))
        return [self.cache[k] for k in keys]


# ================================================================================ LLM
# LLM back-ends for the answering step.
#
# GeminiLLM  - Gemini REST API (free tier), JSON output constrained by a response schema.
# FakeLLM    - offline stand-in with the same interface, for testing the pipeline, the evaluation and
#              the UI without spending API quota. Its answers are placeholders, not real answers.
#
# Both expose:  generate(system: str, prompt: str, schema: dict) -> dict
# GeminiLLM also has generate_stream(system, prompt, schema, on_text): same result, and on_text(answer_so_far)
# is called while the "answer" field is still arriving.
#
# Two retry styles:
# - evaluation (default): up to 6 attempts on one model with long backoff, so every answer comes from the
#   model being evaluated;
# - app (make_llm(..., app=True)): one quick retry, then the next flash-lite model in FALLBACK_MODELS, so a
#   user waits seconds, not minutes. The model that actually answered is in .last_name.

API = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"  # the evaluated model; gemini-3.5-flash allows only 20 free requests a day
FALLBACK_MODELS = ["gemini-3.1-flash-lite"]     # app only: tried when the default is overloaded or out of quota
RETRYABLE = (429, 500, 502, 503, 504)
# app only: seconds to connect, and the longest silence allowed while waiting for the next piece of the
# streamed answer (normally < 2 s); a stalled attempt is dropped after this, then retry / fallback
APP_CONNECT_TIMEOUT, APP_READ_TIMEOUT = 10, 20


class StreamError(RuntimeError):
    """The stream started (HTTP 200) but Gemini sent an error object before the answer was complete."""


class Overloaded(RuntimeError):
    """Every model in the app's chain was overloaded or failed (try again in a minute)."""


def partial_json_string(text, field):
    """The (possibly unfinished) value of a string field in partial JSON text, unescaped."""
    m = re.search(rf'"{field}"\s*:\s*"', text)
    if not m:
        return ""
    s, out, i = text[m.end():], [], 0
    esc = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}
    while i < len(s):
        ch = s[i]
        if ch == '"':
            break
        if ch == "\\":
            if i + 1 >= len(s):
                break
            n = s[i + 1]
            if n == "u":
                if i + 6 > len(s):
                    break
                out.append(chr(int(s[i + 2:i + 6], 16)))
                i += 6
                continue
            out.append(esc.get(n, n))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


class QuotaExceeded(RuntimeError):
    """The daily free-tier quota is used up (retrying today will not help)."""


def read_env(name, default=None):
    """Value from the project's .env file, else the environment, else default."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get(name, default)


class GeminiLLM:
    def __init__(self, model=None, temperature=0.0, min_interval=6.5, retries=6, app=False):
        self.model = model or read_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.key = read_env("GEMINI_API_KEY") or read_env("GOOGLE_API_KEY")
        if not self.key:
            raise RuntimeError("No GEMINI_API_KEY: copy .env.example to .env in the project folder and add your key")
        self.temperature, self.min_interval, self.retries = temperature, min_interval, retries
        self.app = app
        self.chain = [self.model] + [m for m in FALLBACK_MODELS if m != self.model] if app else [self.model]
        self.name = self.last_name = f"gemini:{self.model}"
        self._last = 0.0

    def _body(self, system, prompt, schema):
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": self.temperature, "responseMimeType": "application/json",
                                     "responseSchema": schema}}

    def generate_stream(self, system, prompt, schema, on_text=None, field="answer"):
        """App path: stream the response; one quick retry per model, then the next model in the chain."""
        body, errors = self._body(system, prompt, schema), []
        for model in self.chain:
            for attempt in range(2):  # first try + one quick retry
                time.sleep(max(0.0, self.min_interval - (time.time() - self._last)))
                self._last = time.time()
                try:
                    r = requests.post(f"{API}/models/{model}:streamGenerateContent", params={"alt": "sse"},
                                      json=body, stream=True, timeout=(APP_CONNECT_TIMEOUT, APP_READ_TIMEOUT),
                                      headers={"x-goog-api-key": self.key})
                except requests.RequestException as e:
                    errors.append(f"{model}: {type(e).__name__}")
                    time.sleep(1)
                    continue
                if r.status_code != 200:
                    errors.append(f"{model}: HTTP {r.status_code}")
                    if r.status_code == 429 and "PerDay" in r.text:
                        break  # daily quota: go straight to the next model
                    if r.status_code in RETRYABLE:
                        time.sleep(2)
                        continue
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                text, shown, tail = "", "", b""
                try:
                    for line in r.iter_lines(decode_unicode=False):
                        if not line.startswith(b"data:"):
                            tail += line + b"\n"  # Gemini can send an error object mid-stream after HTTP 200
                            continue
                        chunk = json.loads(line[5:].decode("utf-8"))
                        for cand in chunk.get("candidates", [])[:1]:
                            text += "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
                        cur = partial_json_string(text, field)
                        if on_text and cur != shown:
                            shown = cur
                            on_text(cur)
                    if b'"error"' in tail:
                        m = re.search(rb'"code":\s*(\d+)', tail)
                        raise StreamError(f"error {m.group(1).decode() if m else '?'} mid-stream")
                    result = json.loads(text)
                except (requests.RequestException, json.JSONDecodeError, StreamError) as e:
                    # broke off mid-answer (e.g. a 503 sent inside the stream): clear the partial text and
                    # treat it like any overload - one quick retry, then the fallback model
                    errors.append(f"{model}: {e if isinstance(e, StreamError) else type(e).__name__}")
                    if shown and on_text:
                        on_text("")
                    time.sleep(2)
                    continue
                self.last_name = f"gemini:{model}"
                return result
        raise Overloaded("; ".join(errors))

    def generate(self, system, prompt, schema):
        if self.app:
            return self.generate_stream(system, prompt, schema)
        body = self._body(system, prompt, schema)
        for attempt in range(self.retries):
            time.sleep(max(0.0, self.min_interval - (time.time() - self._last)))  # free-tier RPM
            self._last = time.time()
            r = requests.post(f"{API}/models/{self.model}:generateContent", json=body, timeout=180,
                              headers={"x-goog-api-key": self.key})
            if r.status_code == 200:
                cand = r.json()["candidates"][0]
                text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
                if not text:
                    raise RuntimeError(f"empty response (finishReason={cand.get('finishReason')})")
                return json.loads(text)
            if r.status_code == 429 and "PerDay" in r.text:
                raise QuotaExceeded(f"daily free-tier quota reached for {self.model}")
            if r.status_code in (429, 500, 503):
                m = re.search(r'"retryDelay":\s*"(\d+)s"', r.text)
                wait = int(m.group(1)) + 2 if m else 30 * (attempt + 1)
                print(f"  HTTP {r.status_code}, waiting {wait}s (attempt {attempt + 1})", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        raise RuntimeError("too many retries")


class FakeLLM:
    """Deterministic offline stand-in. It does not understand the question:
    - answer schema: excluded if the question mentions a government job or domestic work, unrelated if it
      matches a few non-labour keywords, otherwise "answers" by citing the first retrieved article;
    - judge schema: "consistent" when the answer shares enough words with the reference.
    Only for exercising the code paths (parsing, citation checks, metrics, UI)."""

    name = "fake"
    EXCLUDED = re.compile(r"موظف|وزار|حكوم|الدولة|خدمة منزلية|شغالة|خادمة|مربية")
    UNRELATED = re.compile(r"إيجار|ايجار|رخصة سواقة|مرور|جهاز|معاش")

    def generate(self, system, prompt, schema):
        props = schema.get("properties", {})
        if "verdict" in props:
            return self._judge(prompt)
        question = re.search(r"<question>\s*(.*?)\s*</question>", prompt, re.S).group(1)
        ids = re.findall(r'<article id="([^"]+)"', prompt)
        retrieved = [i for i in ids if i != "issuance-1"]
        if self.EXCLUDED.search(question):
            return {"scope": "excluded", "scope_reason": "[FAKE] فئة مستثناة", "answerable": False,
                    "answer": "[FAKE] لا يسري القانون على هذه الفئة (المادة الأولى من مواد الإصدار).",
                    "cited_articles": ["issuance-1"]}
        if self.UNRELATED.search(question):
            return {"scope": "unrelated", "scope_reason": "[FAKE] ليس عن علاقة عمل", "answerable": False,
                    "answer": "[FAKE] السؤال خارج نطاق قانون العمل.", "cited_articles": []}
        top = retrieved[0] if retrieved else None
        return {"scope": "covered", "scope_reason": "[FAKE]", "answerable": bool(top),
                "answer": f"[FAKE] إجابة تجريبية تستند إلى {top}." if top else "[FAKE] لا توجد مواد.",
                "cited_articles": [top] if top else []}

    @staticmethod
    def _judge(prompt):
        def words(tag):
            m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", prompt, re.S)
            return set(re.findall(r"\w{3,}", m.group(1))) if m else set()
        ref, ans = words("reference_answer"), words("system_answer")
        overlap = len(ref & ans) / max(1, len(ref))
        verdict = "consistent" if overlap > 0.5 else "partially_consistent" if overlap > 0.2 else "inconsistent"
        return {"verdict": verdict, "missing_or_wrong": f"[FAKE] word overlap {overlap:.2f}"}


def make_llm(kind="gemini", model=None, app=False, **kw):
    """app=True: quick retry + fallback model + streaming (for the UI); default: evaluation behaviour."""
    if kind == "fake":
        return FakeLLM()
    if app:
        kw.setdefault("min_interval", 2.0)
    return GeminiLLM(model=model, app=app, **kw)


# ================================================================================ answering
# Answering step: retrieve articles, send them with the question to the LLM, return a cited answer.
#
# Retrieval (switchable, see RETRIEVERS). Default: the fine-tuned bge-m3 (all pairs) WITHOUT the re-ranker,
# top-k (default 5) - an evaluation-informed choice, see EVAL_INFORMED_NOTE. The other options use
# dense top-20 -> BAAI/bge-reranker-v2-m3 -> top-k.
# The scope article (issuance-1: the law does not apply to state employees or domestic workers) is ALWAYS
# added to the context, because retrieval never surfaces it for questions like q37.
#
# The LLM must:
#   1. first decide whether the law covers the person asking (scope: covered / excluded / unrelated),
#   2. answer only from the given articles, citing article numbers,
#   3. say so when the given articles do not contain the answer (answerable = false).
# Citations are returned as article ids and checked against the ids that were actually sent.
#
# Switch the retrieval model with --retriever / the UI / the RAG_RETRIEVER environment variable.

PROMPT_VERSION = "v3"  # FROZEN 2026-12-16 (final; see results/answers/FINAL_answering_v3.md). Bump on any SYSTEM / build_prompt / context change.
# v1 -> v2 (2026-12-16, evaluation-informed, see PIPELINE_NOTES): penalty articles bring the articles they cite;
#           the prompt prefers a partial answer over a refusal when a relevant article was sent.
# v2 -> v3 (2026-12-16, evaluation-informed): questions whose core is governed by another law are "unrelated"
#           even if a labour-law article mentions that law (q36: pension answered from articles 171/172 in v2).
MAX_CITED_PER_PENALTY, MAX_CITED_TOTAL = 4, 8
SCOPE_ARTICLE = "issuance-1"

EVAL_INFORMED_NOTE = (
    "Evaluation-informed choice: the retriever (fine-tuned bge-m3 on all pairs, no re-ranker, top 5) was selected "
    "after comparing retrievers on these same question sets (results/finetune_results_evaluation_questions.md and "
    "results/finetune_results_user_questions.md): it had the best Hit@5/R@5 on both, mainly because the re-ranker "
    "scores colloquial questions poorly. Numbers measured on these sets are therefore somewhat optimistic.")

PIPELINE_NOTES = [
    "Evaluation-informed (prompt v2): when a retrieved article is a penalty article (chapter العقوبات), the "
    f"articles it cites are added to the context (role=\"cited\"; at most {MAX_CITED_PER_PENALTY} per penalty "
    f"article and {MAX_CITED_TOTAL} in total, the ones the retriever ranks closest to the question). Motivated by q13: "
    "article 287 was sent but only names articles 104 and 108, so the LLM could not link the penalty to the minimum wage.",
    "Evaluation-informed (prompt v2): the prompt prefers a partial answer over a refusal when a sent article "
    "is relevant; out-of-scope refusals (scope excluded / unrelated) stay strict. Motivated by the v1 false refusals "
    "(q13, q20, q28, q35).",
    "Evaluation-informed (prompt v3): a question whose core is governed by another law (e.g. how a pension is "
    "calculated, social-insurance contributions, rent, traffic, consumer protection) is scope \"unrelated\" and "
    "refused, even when a sent labour-law article mentions or refers to that law. Motivated by q36, which v2 answered "
    "from articles 171/172 instead of refusing.",
]

# name -> dense encoder (+ local model directory for fine-tuned models) and whether the top 20 is re-ranked.
# Fine-tuned folders come from finetuned_model_dir (search index part), the same function "finetune.py train" saves with.
FT_ALL_NO_RERANK = "bge-m3 fine-tuned (all pairs), no re-ranker"
RETRIEVERS = {
    FT_ALL_NO_RERANK: {"model_dir": finetuned_model_dir("all"), "rerank": False, "note": EVAL_INFORMED_NOTE},
    "bge-m3 + re-ranker": {"encoder": "bge-m3", "rerank": True},
    "bge-m3 fine-tuned (all pairs) + re-ranker": {"model_dir": finetuned_model_dir("all"), "rerank": True},
    "bge-m3 fine-tuned (synthetic questions only) + re-ranker": {"model_dir": finetuned_model_dir("synthetic"),
                                                                 "rerank": True},
}
DEFAULT_RETRIEVER = os.environ.get("RAG_RETRIEVER", FT_ALL_NO_RERANK)
POOL, DEFAULT_K = 20, 5


def model_available(cfg):
    d = cfg.get("model_dir")
    return d is None or (d / "modules.json").exists() or (d / "config.json").exists()


def available_retrievers():
    return [n for n, cfg in RETRIEVERS.items() if model_available(cfg)]


def register_encoder(cfg):
    """-> the DenseEncoder name. A fine-tuned model is named by its folder in models/; the search index part then loads it
    with its base model's prefixes and an embedding cache keyed by the weights' timestamp, so a retrained
    model never reuses embeddings of the previous one."""
    return cfg["model_dir"].name if cfg.get("model_dir") else cfg["encoder"]


# --------------------------------------------------------------------------- articles & labels
AR = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
ORDINALS = ["", "الأولى", "الثانية", "الثالثة", "الرابعة", "الخامسة", "السادسة", "السابعة", "الثامنة",
            "التاسعة", "العاشرة", "الحادية عشرة", "الثانية عشرة", "الثالثة عشرة"]


def citation_label(a):
    """How the article is cited to users. Issuance and labour-law numbers overlap, so both say which part."""
    if a["part"] == "issuance_law":
        return f"المادة {ORDINALS[a['article_number']]} من مواد الإصدار"
    return f"المادة ({str(a['article_number']).translate(AR)}) من قانون العمل"


def gazette_pages(a):
    s, e = a["gazette_page_start"], a["gazette_page_end"]
    return str(s) if s == e else f"{s}-{e}"


class Retriever:
    def __init__(self, name=DEFAULT_RETRIEVER):
        if name not in RETRIEVERS:
            raise ValueError(f"unknown retriever {name!r}; choose from {list(RETRIEVERS)}")
        cfg = RETRIEVERS[name]
        if not model_available(cfg):
            raise FileNotFoundError(f"{name}: model not found in {cfg['model_dir']}")
        self.name, self.note = name, cfg.get("note", "")
        self.dense = DenseRetriever(DenseEncoder(register_encoder(cfg)), build_chunks())
        self.reranker = Reranker() if cfg["rerank"] else None

    def article_ranks(self, question):
        """article id -> dense rank (1 = closest) over all articles"""
        return {a: r for r, (a, _) in enumerate(self.dense.rank(question), 1)}

    def retrieve(self, question, k=DEFAULT_K, pool=POOL):
        """-> [{"article_id", "rerank_score", "dense_rank"}] best first (k items); rerank_score is None
        when this retriever does not re-rank"""
        ranking = self.dense.rank(question)[:pool]
        if self.reranker is None:
            return [{"article_id": a, "rerank_score": None, "dense_rank": r}
                    for r, (a, _) in enumerate(ranking[:k], 1)]
        best_chunk = self.dense.best_chunk_per_article(question)
        cands = [aid for aid, _ in ranking]
        scores = self.reranker.score(question, [best_chunk[a] for a in cands])
        order = sorted(zip(cands, scores, range(1, len(cands) + 1)), key=lambda x: -x[1])
        return [{"article_id": a, "rerank_score": round(s, 4), "dense_rank": r} for a, s, r in order[:k]]


# --------------------------------------------------------------------------- prompt
SYSTEM = """أنت مساعد يجيب عن أسئلة حول قانون العمل المصري رقم ١٤ لسنة ٢٠٢٥ اعتمادًا فقط على نصوص المواد المرفقة بكل سؤال.

اتبع الخطوات بالترتيب:

١) نطاق التطبيق (قبل أي إجابة): المادة الأولى من مواد الإصدار تستثني من أحكام القانون - فيما عدا ما ورد بشأنه نص خاص - العاملين بأجهزة الدولة (ومنها وحدات الإدارة المحلية والهيئات العامة)، وعمال الخدمة المنزلية ومن في حكمهم.
- إذا كان السائل أو الشخص المسؤول عنه من هذه الفئات (مثل موظف في وزارة أو محافظة أو هيئة عامة، أو عاملة منزلية): scope = "excluded"، ووضح أن قانون العمل لا يسري عليه مع الاستشهاد بالمادة الأولى من مواد الإصدار، ولا تجب عن سؤاله من مواد قانون العمل.
- إذا لم يكن السؤال عن علاقة عمل أصلًا (مثل الإيجار أو المرور أو حماية المستهلك أو المعاشات والتأمينات): scope = "unrelated".
- وكذلك إذا كان جوهر السؤال مسألة ينظمها قانون آخر (مثل طريقة حساب المعاش أو قيمته، واشتراكات وتعويضات التأمينات الاجتماعية، والإيجار، والمرور، وحماية المستهلك): scope = "unrelated"، حتى لو ذكرت مادة مرفقة من قانون العمل ذلك القانون أو أحالت إليه. في هذه الحالة قل فقط إن قانون العمل لا يتناول هذه المسألة وإنها يحكمها قانون آخر، ولا تجب من مواد قانون العمل.
- غير ذلك scope = "covered". إذا لم يذكر السائل جهة عمله فافترض أنه يعمل لدى صاحب عمل خاص، ولا ترفض لهذا السبب.

٢) الإجابة: إذا كان scope = "covered" فأجب من المواد المرفقة فقط.
- لا تستخدم أي معلومة من خارج النصوص المرفقة (ولا من قوانين أخرى أو من معرفتك العامة)، ولا تخمن أرقامًا أو مددًا غير مذكورة في النص.
- فضّل الإجابة الجزئية على الرفض: إذا كانت في المواد المرفقة مادة تتناول موضوع السؤال أو حكمًا يتصل به مباشرة (حق أو التزام أو حظر أو عقوبة أو إجراء)، فاذكر ما تقوله هذه المادة وما يترتب عليه بالنسبة لموقف السائل، ثم قل صراحة ما الذي لا تذكره المواد، واجعل answerable = true. ولا يشترط أن يرد في النص لفظ السؤال نفسه: يكفي أن ينطبق الحكم على الموقف المسؤول عنه.
- مادة العقوبة (role="cited" مرفقة معها المواد التي تشير إليها بأرقامها): اربط العقوبة بالالتزام الوارد في المواد المشار إليها، واذكر الاثنين.
- اجعل answerable = false فقط إذا لم تتناول أي مادة مرفقة موضوع السؤال أصلًا، وقل حينها بوضوح إن المواد المتاحة من قانون العمل لا تتناول هذه المسألة. يجوز أن تقول إنها قد تنظمها قوانين أخرى دون ذكر تفاصيل منها.
- هذا التفضيل للإجابة الجزئية لا يغيّر الخطوة ١: إذا كان scope = "excluded" أو "unrelated" فلا تجب من مواد قانون العمل أبدًا.

٣) الاستشهاد: اذكر في نص الإجابة رقم المادة بعد كل حكم، بالصيغة المكتوبة في عنوان المادة (مثل: "المادة (١٢٤) من قانون العمل" أو "المادة الأولى من مواد الإصدار"). وضع في cited_articles معرفات (id) كل المواد التي استندت إليها فعلًا، ولا شيء غيرها، ومن المعرفات المرفقة فقط. إذا كانت الإجابة رفضًا أو استثناءً فاستشهد بالمادة التي بنيت عليها الرفض إن وجدت.

٤) الأسلوب: اكتب بالعربية الفصحى البسيطة التي يفهمها شخص غير متخصص، حتى لو كان السؤال بالعامية. كن موجزًا ومباشرًا، ولا تقدم نصيحة قانونية شخصية."""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "scope": {"type": "STRING", "enum": ["covered", "excluded", "unrelated"]},
        "scope_reason": {"type": "STRING"},
        "answerable": {"type": "BOOLEAN"},
        "answer": {"type": "STRING"},
        "cited_articles": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["scope", "scope_reason", "answerable", "answer", "cited_articles"],
    "propertyOrdering": ["scope", "scope_reason", "answerable", "answer", "cited_articles"],
}


def article_block(a, role):
    where = a.get("hierarchy") or "مواد إصدار قانون العمل"
    return (f'<article id="{a["id"]}" role="{role}">\n'
            f"العنوان: {citation_label(a)}\nالموضع: {where}\n"
            f"النص:\n{a['text']}\n</article>")


def build_prompt(question, context):
    blocks = "\n\n".join(article_block(c["article"], c["role"]) for c in context)
    return (f"المواد المتاحة (role=\"scope\" هي مادة نطاق التطبيق وترفق دائمًا؛ role=\"retrieved\" هي مواد "
            f"استرجعها نظام البحث وقد لا تكون كلها ذات صلة؛ role=\"cited\" هي مواد تشير إليها مادة عقوبة مسترجعة):"
            f"\n\n{blocks}\n\n"
            f"<question>\n{question}\n</question>")


# --------------------------------------------------------------------------- answer
class Answerer:
    def __init__(self, retriever: Retriever, llm, k=DEFAULT_K):
        self.retriever, self.llm, self.k = retriever, llm, k
        self.by_id = {a["id"]: a for a in load_articles()}

    def context(self, question):
        hits = self.retriever.retrieve(question, self.k)
        ctx = [{"article": self.by_id[SCOPE_ARTICLE], "role": "scope", "rerank_score": None, "dense_rank": None}]
        for h in hits:
            if h["article_id"] == SCOPE_ARTICLE:  # already there; keep its scores
                ctx[0].update(rerank_score=h["rerank_score"], dense_rank=h["dense_rank"])
                continue
            ctx.append({"article": self.by_id[h["article_id"]], "role": "retrieved",
                        "rerank_score": h["rerank_score"], "dense_rank": h["dense_rank"]})
        # penalty articles bring the articles they cite (evaluation-informed, prompt v2)
        penalties = [c["article"] for c in ctx if c["role"] == "retrieved" and is_penalty_article(c["article"])]
        if penalties:
            ranks = self.retriever.article_ranks(question)
            have, cands = {c["article"]["id"] for c in ctx}, {}
            for p in penalties:  # up to MAX_CITED_PER_PENALTY per penalty article, closest to the question first
                own = sorted((x for x in cited_articles(p["text"]) if x in self.by_id and x not in have),
                             key=lambda x: ranks.get(x, 10**6))[:MAX_CITED_PER_PENALTY]
                for x in own:
                    cands.setdefault(x, p["id"])
            for x in sorted(cands, key=lambda x: ranks.get(x, 10**6))[:MAX_CITED_TOTAL]:  # best overall
                ctx.append({"article": self.by_id[x], "role": "cited", "cited_by": cands[x],
                            "rerank_score": None, "dense_rank": ranks.get(x)})
        return ctx

    def answer(self, question, on_text=None):
        """on_text(answer_so_far): called while the answer streams in, if the LLM supports streaming."""
        t0 = time.time()
        ctx = self.context(question)
        t1 = time.time()
        first = []
        if on_text and hasattr(self.llm, "generate_stream"):
            def cb(text):
                if not first:
                    first.append(time.time())
                on_text(text)
            out = self.llm.generate_stream(SYSTEM, build_prompt(question, ctx), SCHEMA, cb)
        else:
            out = self.llm.generate(SYSTEM, build_prompt(question, ctx), SCHEMA)
        t2 = time.time()
        sent = [c["article"]["id"] for c in ctx]
        cited = list(dict.fromkeys(str(x).strip() for x in out.get("cited_articles", [])))
        valid = [c for c in cited if c in sent]
        refused = out.get("scope") != "covered" or not out.get("answerable", False)
        warnings = []
        if len(valid) < len(cited):
            warnings.append(f"cited ids that were not in the context (dropped): {[c for c in cited if c not in sent]}")
        if not refused and not valid:
            warnings.append("answer given without any citation")
        return {
            "question": question, "retriever": self.retriever.name,
            "llm": getattr(self.llm, "last_name", self.llm.name), "k": self.k,
            "prompt_version": PROMPT_VERSION,
            "scope": out.get("scope"), "scope_reason": out.get("scope_reason", ""),
            "answerable": bool(out.get("answerable")), "refused": refused,
            "answer": out.get("answer", ""), "cited_articles": valid,
            "invalid_citations": [c for c in cited if c not in sent], "warnings": warnings,
            "context": [{"article_id": c["article"]["id"], "role": c["role"], "cited_by": c.get("cited_by"),
                         "label": citation_label(c["article"]),
                         "gazette_pages": gazette_pages(c["article"]), "rerank_score": c["rerank_score"],
                         "dense_rank": c["dense_rank"]} for c in ctx],
            "seconds": {"retrieval": round(t1 - t0, 2), "llm": round(t2 - t1, 2),
                        "llm_first_text": round(first[0] - t1, 2) if first else None},
        }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--llm", choices=["gemini", "fake"], default="gemini")
    ap.add_argument("--model")
    ap.add_argument("--retriever", default=DEFAULT_RETRIEVER, choices=list(RETRIEVERS))
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args()
    a = Answerer(Retriever(args.retriever), make_llm(args.llm, args.model), args.k)
    if args.show_prompt:
        print(SYSTEM, "\n\n", build_prompt(args.question, a.context(args.question)), "\n" + "=" * 80)
    print(json.dumps(a.answer(args.question), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
