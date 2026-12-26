"""Data preparation, one subcommand per step:

  extract   gazette PDF -> data/labour_law_articles.json (stage 1: text lines, stage 2: articles)
  generate  ask Gemini for 2 formal + 2 colloquial questions per article -> data/synthetic_questions.json
  check     checks on the generated questions -> results/synthetic_check.md
  dedupe    mark cross-article near-duplicate questions as "excluded" from training (rewrites
            data/synthetic_questions.json)

Usage:  python scripts/data_prep.py extract data/labour_law_14_2025.pdf data/labour_law_articles.json [--lines <file>]
        python scripts/data_prep.py generate --list-models
        python scripts/data_prep.py generate --dry-run      # print one prompt, no API call
        python scripts/data_prep.py generate --model <model-id>
        python scripts/data_prep.py check
        python scripts/data_prep.py dedupe
        python scripts/data_prep.py <subcommand> --help
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import requests

sys.stdout.reconfigure(encoding="utf-8")
from rag import ROOT, DenseEncoder, bm25_tokens, context_header, load_articles, normalize_light


# ================================================================================ stage 1: PDF -> lines
# Stage 1: rebuild clean, logical-order Arabic text lines from the gazette PDF.
#
# The PDF (printed via doPDF from Word) has a poor text layer: spans are out of
# order, spaces are mis-positioned, digits come out reversed, brackets mirrored,
# some diacritics live in the Private Use Area, and letters use presentation forms.
# pymupdf's plain get_text() is therefore unusable. Instead we take every glyph with
# its bounding box and rebuild each line ourselves:
#
#   1. group glyphs into lines by baseline y
#   2. order glyphs right-to-left by their right edge (visual RTL order == logical
#      order for Arabic letters)
#   3. drop the PDF's own space glyphs and re-insert spaces from real gaps
#   4. reverse digit runs (they are drawn LTR inside RTL text) and swap brackets
#   5. NFKC-normalise presentation forms, map PUA diacritics, drop tatweel

# Private-use glyphs found in this PDF (identified by rendering them, see README).
PUA_MAP = {
    "\ue821": "\u064f",  # damma               e.g. يُعفى ، يُسمى
    "\ue823": "\u064b",  # fathatan            e.g. يومًا
    "\ue825": "\u0651",  # shadda              e.g. سكر بيّن (page 63)
}
HEADER_MAX_Y = 160   # running header "الجريدة الرسمية – العدد ١٨ ..." sits above this
FOOTER_MIN_Y = 790
LINE_TOL = 3.0       # glyphs whose baselines differ by less than this are one line
SPACE_GAP = 1.2      # horizontal gap (pt) between glyphs that counts as a word break

ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
DIGIT_RUN = re.compile(r"[0-9٠-٩۰-۹](?:[0-9٠-٩۰-۹]|[.,/](?=[0-9٠-٩۰-۹]))*")


def glyphs_of_page(page):
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                bold = "Bold" in span["font"] or "Heading" in span["font"]
                for ch in span["chars"]:
                    c = ch["c"]
                    if c.isspace():
                        continue  # PDF spaces are unreliable; we infer our own
                    x0, _, x1, _ = ch["bbox"]
                    if x1 - x0 < 0.3:
                        # zero-width glyphs (2 diacritics in the whole PDF) have bogus
                        # positions: one is a stray duplicate, one lands on the wrong word
                        continue
                    out.append({"c": c, "x0": x0, "x1": x1, "y": ch["origin"][1],
                                "bold": bold, "size": span["size"], "font": span["font"]})
    return out


def group_lines(glyphs):
    glyphs = sorted(glyphs, key=lambda g: g["y"])
    lines = []
    for g in glyphs:
        if lines and abs(lines[-1]["y"] - g["y"]) < LINE_TOL:
            lines[-1]["g"].append(g)
        else:
            lines.append({"y": g["y"], "g": [g]})
    return lines


def fix_visual_order(s):
    """Text is now in RTL visual order; fix the parts that are drawn LTR."""
    s = DIGIT_RUN.sub(lambda m: m.group(0)[::-1], s)
    s = s.translate(str.maketrans({"(": ")", ")": "(", "[": "]", "]": "["}))
    return s


def normalise(s):
    s = "".join(PUA_MAP.get(c, c) for c in s)
    # the font draws "لله" as the ligature ﷲ; NFKC would expand it to "الله" (extra alef in "بالله")
    s = re.sub(r"(?<=[\u0627\ufe8d\ufe8e])\ufdf2", "لله", s).replace("\ufdf2", "الله")
    s = unicodedata.normalize("NFKC", s)            # presentation forms -> base letters
    s = s.translate(str.maketrans(PERSIAN, ARABIC_INDIC))
    s = s.replace("ی", "ي").replace("ـ", "")        # Farsi yeh, tatweel
    s = s.replace("–", "-")
    # a lone "ه" is the abbreviation "هـ" (list letter / Hijri year) whose tatweel we just removed
    s = re.sub(r"(?<![ء-ي])ه(?![ء-يً-ْ])", "هـ", s)
    # NFKC turns isolated tanween (U+FE70 etc.) into "space + mark": re-attach it
    s = re.sub(r"\s+([ً-ْ])", r"\1", s)
    # punctuation spacing
    s = re.sub(r"\s+([،.:؛,])", r"\1", s)
    s = re.sub(r"([،:؛])(?=\S)", r"\1 ", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def build_line(line):
    gs = sorted(line["g"], key=lambda g: -g["x1"])  # stable: ties keep stream order
    parts, left = [], None
    for g in gs:
        if left is not None and left - g["x1"] > SPACE_GAP:
            parts.append(" ")
        parts.append(g["c"])
        left = g["x0"] if left is None else min(left, g["x0"])
    raw = "".join(parts)
    text = normalise(fix_visual_order(raw))
    n = len(line["g"])
    return {
        "y": round(line["y"], 1),
        "x_right": round(max(g["x1"] for g in line["g"]), 1),
        "x_left": round(min(g["x0"] for g in line["g"]), 1),
        "bold_ratio": round(sum(g["bold"] for g in line["g"]) / n, 2),
        "heading_font": sum("Heading" in g["font"] for g in line["g"]) / n > 0.5,
        "text": text,
    }


def extract(pdf_path):
    import pymupdf  # only this step needs it
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        glyphs = glyphs_of_page(page)
        header = [g for g in glyphs if g["y"] < HEADER_MAX_Y]
        body = [g for g in glyphs if HEADER_MAX_Y <= g["y"] < FOOTER_MIN_Y]
        head_line = build_line({"y": 0, "g": header})["text"] if header else ""
        m = re.match(r"^([٠-٩]+)\s", head_line) or re.search(r"\s([٠-٩]+)$", head_line)
        gazette_page = int(m.group(1).translate(str.maketrans(ARABIC_INDIC, "0123456789"))) if m else None
        lines = [build_line(l) for l in group_lines(body)]
        lines = [l for l in lines if l["text"]]
        pages.append({"pdf_page": i + 1, "gazette_page": gazette_page,
                      "header": head_line, "lines": lines})
    return pages

# ================================================================================ stage 2: lines -> articles
# Stage 2: split the cleaned lines (from stage 1) into articles.
#
# Part 1 = issuance law (articles headed "(المادة الأولى)" ... in words).
# Part 2 = the labour law (articles headed "مادة (١):" ... "مادة (٢٩٨):"),
# organised as كتاب (book) > باب (chapter) > فصل (section) > فرع (subsection).

AR2EN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

ORDINALS = {
    "الأولى": 1, "الثانية": 2, "الثالثة": 3, "الرابعة": 4, "الخامسة": 5,
    "السادسة": 6, "السابعة": 7, "الثامنة": 8, "التاسعة": 9, "العاشرة": 10,
    "الحادية عشرة": 11, "الثانية عشرة": 12, "الثالثة عشرة": 13,
    "الرابعة عشرة": 14, "الخامسة عشرة": 15,
}
ISSUANCE_ART = re.compile(r"^\(المادة (.+?)\)$")
LABOUR_ART = re.compile(r"^مادة \(([٠-٩]+)\)\s*:?$")
LEVELS = [  # order matters: a higher level resets everything below it
    ("book", re.compile(r"^\(?الكتاب [^\)]+\)?$")),
    ("chapter", re.compile(r"^\(?الباب [^\)]+\)?$")),
    ("section", re.compile(r"^\(?الفصل [^\)]+\)?$")),
    ("subsection", re.compile(r"^\(?الفرع [^\)]+\)?$")),
]
LEVEL_NAMES = [n for n, _ in LEVELS]
LIST_MARKER = re.compile(r"^([٠-٩]+\s*-|\([أ-ي]{1,2}\)|[أ-ي]\s*-)")

LEFT_MARGIN_SHORT = 140   # a line whose left end is past this did not fill the line
INDENT_RIGHT = (448, 458)  # first-line indent of a paragraph ends here


def is_new_paragraph(prev, cur):
    if prev is None:
        return True
    if prev["x_left"] > LEFT_MARGIN_SHORT:
        return True
    if INDENT_RIGHT[0] <= cur["x_right"] <= INDENT_RIGHT[1]:
        return True
    return bool(LIST_MARKER.match(cur["text"]))


def split(pages):
    articles, meta = [], {"promulgation": [], "skipped_lines": []}
    part = None
    hier = {n: None for n in LEVEL_NAMES}
    pending_level = None    # heading seen, waiting for its title line(s)
    cur = None
    prev_line = None

    def close():
        nonlocal cur
        if cur:
            cur["text"] = "\n".join(p.strip() for p in cur.pop("_paras"))
            articles.append(cur)
        cur = None

    for page in pages:
        for line in page["lines"]:
            t = line["text"]

            # ---- part boundaries
            if t.startswith("قانون رقم ١٤ لسنة ٢٠٢٥"):
                part = "issuance_law"
                continue
            if part == "issuance_law" and t == "قانون العمل" and line["heading_font"]:
                close()
                part = "labour_law"
                continue
            if part == "issuance_law" and t in ("بإصدار قانون العمل", "باسم الشعب", "رئيس الجمهورية") \
                    and line["heading_font"]:
                continue
            if part == "issuance_law" and (t.startswith("قرر مجلس النواب")):
                meta["preamble"] = t
                continue
            if part == "issuance_law" and (t.startswith("صدر برئاسة الجمهورية") or t.startswith("(الموافق")
                                           or t == "عبد الفتاح السيسى"):
                meta["promulgation"].append(t)
                continue

            # ---- structural headings (labour law only)
            if part == "labour_law" and line["heading_font"]:
                lvl = next((n for n, rx in LEVELS if rx.match(t)), None)
                if lvl:
                    close()
                    i = LEVEL_NAMES.index(lvl)
                    for n in LEVEL_NAMES[i:]:
                        hier[n] = None
                    hier[lvl] = {"label": t.strip("()"), "title": ""}
                    pending_level = lvl
                    continue
            if pending_level and line["bold_ratio"] > 0.5 and not line["heading_font"]:
                h = hier[pending_level]
                h["title"] = (h["title"] + " " + t).strip()
                continue
            pending_level = None

            # ---- article headings
            m_iss = ISSUANCE_ART.match(t) if part == "issuance_law" else None
            m_lab = LABOUR_ART.match(t) if part == "labour_law" else None
            if (m_iss or m_lab) and line["heading_font"]:
                close()
                if m_iss:
                    num, label = ORDINALS[m_iss.group(1)], f"المادة {m_iss.group(1)}"
                else:
                    num, label = int(m_lab.group(1).translate(AR2EN)), f"مادة ({m_lab.group(1)})"
                cur = {
                    "id": f"{'issuance' if part == 'issuance_law' else 'labour'}-{num}",
                    "part": part,
                    "part_title": "قانون رقم ١٤ لسنة ٢٠٢٥ بإصدار قانون العمل"
                    if part == "issuance_law" else "قانون العمل",
                    "article_number": num,
                    "article_label": label,
                    **({n: (dict(hier[n]) if hier[n] else None) for n in LEVEL_NAMES}
                       if part == "labour_law" else {n: None for n in LEVEL_NAMES}),
                    "page_start": page["pdf_page"], "page_end": page["pdf_page"],
                    "gazette_page_start": page["gazette_page"], "gazette_page_end": page["gazette_page"],
                    "_paras": [],
                }
                prev_line = None
                continue

            # ---- body text
            if cur is None:
                meta["skipped_lines"].append({"page": page["pdf_page"], "text": t})
                continue
            if is_new_paragraph(prev_line, line):
                cur["_paras"].append(t)
            else:
                cur["_paras"][-1] += " " + t
            cur["page_end"] = page["pdf_page"]
            cur["gazette_page_end"] = page["gazette_page"]
            prev_line = line
    close()

    for a in articles:
        path = [f"{a[n]['label']}: {a[n]['title']}" for n in LEVEL_NAMES if a[n]]
        a["hierarchy"] = " > ".join(path)
    return articles, meta


def validate_articles(articles):
    problems = []
    for part, expected in (("issuance_law", 13), ("labour_law", 298)):
        nums = [a["article_number"] for a in articles if a["part"] == part]
        if nums != list(range(1, expected + 1)):
            missing = sorted(set(range(1, expected + 1)) - set(nums))
            dups = sorted({n for n in nums if nums.count(n) > 1})
            out_of_order = [(x, y) for x, y in zip(nums, nums[1:]) if y != x + 1]
            problems.append(f"{part}: missing={missing} duplicates={dups} jumps={out_of_order[:10]}")
    for a in articles:
        if len(a["text"]) < 40:
            problems.append(f"{a['id']}: suspiciously short text: {a['text']!r}")
        if a["part"] == "labour_law" and not a["book"]:
            problems.append(f"{a['id']}: missing book")
        if re.search(r"[-ﭐ-﷿ﹰ-﻿]", a["text"]):
            problems.append(f"{a['id']}: leftover presentation-form/PUA characters")
        if re.search(r"\n?مادة \([٠-٩]+\):", a["text"]):
            problems.append(f"{a['id']}: contains another article heading")
    return problems


def run_extract():
    ap = argparse.ArgumentParser(description="Gazette PDF -> article JSON (stage 1: lines, stage 2: articles).")
    ap.add_argument("pdf", help="the gazette PDF, e.g. data/labour_law_14_2025.pdf")
    ap.add_argument("out", help="article file to write, e.g. data/labour_law_articles.json")
    ap.add_argument("--lines", help="also save the stage-1 lines to this JSON file")
    args = ap.parse_args()

    pages = extract(args.pdf)
    print(f"stage 1: {len(pages)} pages, {sum(len(p['lines']) for p in pages)} lines"
          + (f" -> {args.lines}" if args.lines else ""))
    if args.lines:
        with open(args.lines, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=1)

    articles, meta = split(pages)
    problems = validate_articles(articles)
    out = {
        "source": "قانون العمل رقم ١٤ لسنة ٢٠٢٥ - الجريدة الرسمية العدد ١٨ (تابع) فى ٣ مايو سنة ٢٠٢٥",
        "notes": {
            "page_start/page_end": "PDF page numbers (1-110)",
            "gazette_page_*": "page number printed in the gazette header (= PDF page + 1)",
            "levels": "book=الكتاب, chapter=الباب, section=الفصل, subsection=الفرع",
            "text": "paragraphs separated by \\n; digits kept as Arabic-Indic as printed",
        },
        "preamble": meta.get("preamble"),
        "promulgation": " ".join(meta["promulgation"]),
        "counts": {p: sum(a["part"] == p for a in articles) for p in ("issuance_law", "labour_law")},
        "articles": articles,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("stage 2: counts:", out["counts"], "->", args.out)
    print("skipped lines:", meta["skipped_lines"])
    print("problems:", problems or "none")


# ================================================================================ generate
# Generate synthetic training questions with Gemini: for every article, 2 formal-Arabic and
# 2 Egyptian-colloquial questions that the article answers.
#
# Gemini sees ONLY the original text of one article (plus its book/chapter/section titles).
# It never sees the evaluation questions, user questions, or the colloquial rewrite, and the
# prompt contains no example questions.
#
# Output: data/synthetic_questions.json (saved after every request; re-running resumes).
# Key:    GEMINI_API_KEY in the project's .env file (or the environment).

OUT = ROOT / "data" / "synthetic_questions.json"
API = "https://generativelanguage.googleapis.com/v1beta"

PROMPT = """أنت تساعد في بناء بيانات تدريب لنظام بحث في قانون العمل المصري رقم ١٤ لسنة ٢٠٢٥.

فيما يلي نص مادة واحدة من القانون. اكتب أسئلة يمكن الإجابة عنها من هذه المادة وحدها:
- سؤالان بالعربية الفصحى، بصياغة شخص عادي (عامل أو صاحب عمل) يسأل عن حقه أو التزامه.
- سؤالان بالعامية المصرية، كما يكتبها شخص عادي على الإنترنت أو في رسالة، بكلماته اليومية وليس بالمصطلحات القانونية، ويمكن أن يحكي موقفًا شخصيًا.

قواعد:
- لا تذكر رقم المادة ولا عبارة "وفقًا للمادة" ولا اسم القانون.
- لا تنسخ عبارات طويلة من نص المادة؛ أعد الصياغة بكلمات مختلفة.
- اجعل الأسئلة الأربعة مختلفة عن بعضها في الموضوع الفرعي أو الصياغة.
- كل سؤال جملة أو جملتان على الأكثر.
{term_rule}
الموضع في القانون: {where}

نص المادة:
{text}"""

TERM_RULE = ("- هذه المادة تعريفات مرقمة. اختر لكل سؤال تعريفًا واحدًا، واذكر رقمه في الحقل term، "
             "واجعل الأسئلة الأربعة عن أربعة تعريفات مختلفة.")

SCHEMA = {
    "type": "OBJECT",
    "properties": {"questions": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {"style": {"type": "STRING", "enum": ["formal", "colloquial"]},
                       "text": {"type": "STRING"},
                       "term": {"type": "INTEGER"}},
        "required": ["style", "text"]}}},
    "required": ["questions"],
}
ARTICLE_NUMBER = re.compile(r"(?:ال)?ماد(?:ة|تين|تان|ه)\s*\(?\s*[0-9٠-٩]+|القانون رقم")


def api_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("No GEMINI_API_KEY found: copy .env.example to .env in the project folder and add your key")
    return key


def build_prompt(a):
    is_terms = a["id"] == "labour-1"
    return PROMPT.format(term_rule=TERM_RULE if is_terms else "", where=context_header(a) or "مواد الإصدار",
                         text=a["text"])


BACKOFF = (15, 30, 60)          # seconds; stays at 60 after the third retry
SWITCH_AFTER = 20 * 60          # continuous overload (no success from any thread) before moving down the chain
STATE = {"chain": [], "i": 0, "overloaded_since": None}
STATE_LOCK = None


def current_model():
    return STATE["chain"][STATE["i"]]


def next_model(from_model, reason):
    """Move down the model chain (only once per failing model, even with several threads)."""
    with STATE_LOCK:
        if current_model() != from_model:
            return
        if STATE["i"] + 1 >= len(STATE["chain"]):
            print(f"{from_model}: {reason}; no model left in the chain - stopping (progress is saved).", flush=True)
            os._exit(2)
        STATE["i"] += 1
        STATE["overloaded_since"] = None
        print(f"SWITCH: {from_model} -> {current_model()} ({reason})", flush=True)


def call(prompt, key, max_attempts=60):
    """-> (questions, model that produced them)"""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.9, "responseMimeType": "application/json",
                                 "responseSchema": SCHEMA}}
    streak = 0  # consecutive failures of this request
    for attempt in range(max_attempts):
        model = current_model()
        try:
            r = requests.post(f"{API}/models/{model}:generateContent", json=body, timeout=300,
                              headers={"x-goog-api-key": key})
        except requests.RequestException as e:
            wait = BACKOFF[min(streak, len(BACKOFF) - 1)]
            streak += 1
            print(f"  {model}: {type(e).__name__}, retrying in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if r.status_code == 200:
            with STATE_LOCK:
                STATE["overloaded_since"] = None
            parts = r.json()["candidates"][0]["content"]["parts"]
            try:
                return json.loads("".join(p.get("text", "") for p in parts))["questions"], model
            except (json.JSONDecodeError, KeyError):
                print(f"  {model}: malformed JSON, retrying", flush=True)
                continue
        if r.status_code == 429 and "PerDay" in r.text:
            next_model(model, "daily free-tier quota used up")
            continue
        if r.status_code in (429, 500, 503):
            with STATE_LOCK:
                if STATE["overloaded_since"] is None:
                    STATE["overloaded_since"] = time.time()
                overloaded_for = time.time() - STATE["overloaded_since"]
            if r.status_code != 429 and overloaded_for > SWITCH_AFTER:
                next_model(model, f"overloaded for {overloaded_for / 60:.0f} min")
                streak = 0
                continue
            wait = BACKOFF[min(streak, len(BACKOFF) - 1)]
            m = re.search(r'"retryDelay":\s*"(\d+)s"', r.text)
            if r.status_code == 429 and m:
                wait = int(m.group(1)) + 2
            streak += 1
            print(f"  {model}: HTTP {r.status_code}, waiting {wait}s", flush=True)
            time.sleep(wait)
            continue
        print(f"{model}: HTTP {r.status_code}: {r.text[:500]}", flush=True)
        os._exit(1)
    print("Too many retries for one request - stopping (progress is saved).", flush=True)
    os._exit(1)


def save(data):
    """Write atomically, so an abort in another thread can never leave a half-written file."""
    tmp = OUT.with_suffix(".tmp")
    json.dump(data, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, OUT)


def validate(a, qs):
    problems = []
    if sum(q["style"] == "formal" for q in qs) != 2 or sum(q["style"] == "colloquial" for q in qs) != 2:
        problems.append("not 2 formal + 2 colloquial")
    for q in qs:
        if ARTICLE_NUMBER.search(q["text"]):
            problems.append(f"mentions an article/law number: {q['text']}")
        if a["id"] == "labour-1" and not q.get("term"):
            problems.append("article 1 question without term")
    return problems


def run_generate():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="comma-separated chain: first is preferred, later ones are fallbacks")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, help="only generate this many articles (for testing)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-interval", type=float, default=6.5, help="seconds between requests (free-tier RPM)")
    args = ap.parse_args()
    articles = load_articles()

    if args.dry_run:
        print(build_prompt(next(a for a in articles if a["id"] == "labour-165")))
        print("\n--- article 1 prompt starts:\n", build_prompt(articles[13])[:900] if articles[13]["id"] == "labour-1"
              else build_prompt(next(a for a in articles if a["id"] == "labour-1"))[:900])
        return
    key = api_key()
    if args.list_models:
        r = requests.get(f"{API}/models", headers={"x-goog-api-key": key}, params={"pageSize": 200}, timeout=60)
        r.raise_for_status()
        for m in r.json()["models"]:
            if "generateContent" in m.get("supportedGenerationMethods", []):
                print(m["name"].removeprefix("models/"), "|", m.get("displayName", ""))
        return
    if not args.model:
        sys.exit("--model is required (see --list-models)")

    import threading
    global STATE_LOCK
    STATE_LOCK = threading.Lock()
    STATE["chain"] = [m.strip() for m in args.model.split(",") if m.strip()]

    data = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {
        "meta": {"model": args.model, "created": str(date.today()), "prompt_template": PROMPT,
                 "article1_rule": TERM_RULE,
                 "note": "Synthetic training data. Gemini saw only one article's original text per request; "
                         "never the evaluation questions, user questions, or the colloquial rewrite."},
        "articles": {}}
    todo = [a for a in articles if a["id"] not in data["articles"]][: args.limit]
    # each question records the model that wrote it; backfill records from before that field existed
    for rec in data["articles"].values():
        for q in rec["questions"]:
            q.setdefault("model", data["meta"]["model"].split(",")[0])
        rec.setdefault("model", rec["questions"][0]["model"] if rec["questions"] else None)
    data["meta"]["model"] = "see the 'model' field of each article and question"
    data["meta"]["model_chain"] = STATE["chain"]
    data["meta"]["fallback_rule"] = (f"retry waits {BACKOFF} s; move to the next model in the chain after its "
                                     f"daily free-tier quota is used up or after {SWITCH_AFTER // 60} min of "
                                     "continuous overload")
    print(f"{len(todo)} articles to generate; model chain {STATE['chain']}")
    from concurrent.futures import ThreadPoolExecutor
    lock, gate, state = threading.Lock(), threading.Lock(), {"last": 0.0, "n": 0}

    def ask(a):
        with gate:  # space out request starts (free-tier requests-per-minute limit)
            time.sleep(max(0.0, args.min_interval - (time.time() - state["last"])))
            state["last"] = time.time()
        qs, model = call(build_prompt(a), key)
        return [{"style": q["style"], "text": q["text"].strip(), **({"term": q["term"]} if q.get("term") else {}),
                 "model": model} for q in qs]

    def work(a):
        qs = ask(a)
        problems = validate(a, qs)
        if problems:  # one retry with a fresh sample, then keep it flagged for review
            qs2 = ask(a)
            if not validate(a, qs2):
                qs, problems = qs2, []
        with lock:
            used = sorted({q["model"] for q in qs})
            data["articles"][a["id"]] = {"label": a["article_label"], "model": ", ".join(used),
                                         "questions": qs, "problems": problems}
            save(data)
            state["n"] += 1
            print(f"{state['n']}/{len(todo)} {a['id']}" + (f"  FLAGGED: {problems}" if problems else ""), flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        for f in [ex.submit(work, a) for a in todo]:
            f.result()
    order = {a["id"]: i for i, a in enumerate(articles)}  # keep the file in law order
    data["articles"] = dict(sorted(data["articles"].items(), key=lambda kv: order[kv[0]]))
    save(data)
    flagged = {k: v["problems"] for k, v in data["articles"].items() if v["problems"]}
    print(f"done: {len(data['articles'])} articles, {len(flagged)} flagged for review")

# ================================================================================ check
# Checks on data/synthetic_questions.json before it is used for training.
#
# 1. Coverage: every article has 2 formal + 2 colloquial questions; flagged items; article-1 terms.
# 2. Copying: share of each question's content words taken from its article's original text.
# 3. Near-duplicates inside the synthetic set.
# 4. Closeness to the 40 evaluation questions (which Gemini never saw): for each evaluation question,
#    the most similar synthetic questions by bge-m3 cosine and by word overlap, and whether that
#    synthetic question belongs to one of the evaluation question's gold articles.
#
# Writes results/synthetic_check.md

def run_check():
    syn = json.load(open(ROOT / "data" / "synthetic_questions.json", encoding="utf-8"))
    A = {a["id"]: a for a in load_articles()}
    Q = [(aid, q) for aid, rec in syn["articles"].items() for q in rec["questions"]]
    evalq = [r for r in csv.DictReader(open(ROOT / "data" / "evaluation_questions.csv", encoding="utf-8-sig"))]
    out = ["# Synthetic questions: checks", "",
           f"Model: {syn['meta']['model']}. Gemini saw one article's original text per request; never the evaluation "
           "questions, user questions, or the colloquial rewrite.", ""]

    # 1. coverage
    missing = [i for i in A if i not in syn["articles"]]
    bad = {aid: Counter(q["style"] for q in rec["questions"]) for aid, rec in syn["articles"].items()
           if Counter(q["style"] for q in rec["questions"]) != Counter({"formal": 2, "colloquial": 2})}
    flagged = {aid: rec["problems"] for aid, rec in syn["articles"].items() if rec["problems"]}
    terms = [q.get("term") for q in syn["articles"].get("labour-1", {}).get("questions", [])]
    by_style = Counter(q["style"] for _, q in Q)
    out += ["## 1. Coverage", "",
            f"- Articles with questions: {len(syn['articles'])}/{len(A)}; missing: {missing or 'none'}",
            f"- Questions: {len(Q)} ({by_style['formal']} formal, {by_style['colloquial']} colloquial)",
            f"- Articles without exactly 2 formal + 2 colloquial: {dict(bad) or 'none'}",
            f"- Flagged (article number mentioned etc.): {flagged or 'none'}",
            f"- Article 1 terms chosen: {terms}", ""]

    # 2. copying from the article
    def toks(t):
        return set(bm25_tokens(t))

    copy = []
    for aid, q in Q:
        qt = toks(q["text"])
        if qt:
            copy.append((len(qt & toks(A[aid]["text"])) / len(qt), aid, q))
    for style in ("formal", "colloquial"):
        v = [c for c, _, q in copy if q["style"] == style]
        out.append(f"- {style}: mean share of question words found in its own article {np.mean(v):.2f}, "
                   f"median {np.median(v):.2f}; >= 0.8 in {sum(x >= 0.8 for x in v)} questions")
    out = out[:-2] + ["## 2. Words taken from the article", ""] + out[-2:] + [""]

    # embeddings (bge-m3, same encoder as retrieval, cached per text)
    enc = DenseEncoder("bge-m3")
    syn_emb, _ = enc.encode_passages([normalize_light(q["text"]) for _, q in Q])
    ev = [r for r in evalq]
    ev_emb, _ = enc.encode_passages([normalize_light(r["question"]) for r in ev])

    # 3. near-duplicates inside the set
    S = syn_emb @ syn_emb.T
    np.fill_diagonal(S, -1)
    iu = np.triu_indices(len(Q), 1)
    pairs = sorted(zip(S[iu], iu[0], iu[1]), reverse=True)
    n95 = sum(1 for s, _, _ in pairs if s >= 0.95)
    out += ["## 3. Near-duplicates inside the synthetic set", "",
            f"Pairs with cosine >= 0.95: {n95}. Top 8:", ""]
    for s, i, j in pairs[:8]:
        out.append(f"- {s:.3f} | {Q[i][0]}: {Q[i][1]['text']}  ↔  {Q[j][0]}: {Q[j][1]['text']}")
    out.append("")

    # 4. closeness to evaluation questions
    out += ["## 4. Closest synthetic question to each evaluation question", "",
            "Gemini never saw these questions; similarity can only come from both describing the same article. "
            "'gold' = the synthetic question was written for one of the evaluation question's correct articles.", "",
            "| eval q | type | cosine | gold? | word overlap | closest synthetic question (article) |",
            "|---|---|---|---|---|---|"]
    E = ev_emb @ syn_emb.T
    rows_sorted = []
    for k, r in enumerate(ev):
        j = int(E[k].argmax())
        gold = set(filter(None, r["expected_articles"].split(";")))
        qt, st = toks(r["question"]), toks(Q[j][1]["text"])
        jac = len(qt & st) / max(1, len(qt | st))
        rows_sorted.append((E[k, j], r, j, Q[j][0] in gold, jac))
    for s, r, j, g, jac in sorted(rows_sorted, key=lambda x: -x[0]):
        out.append(f"| {r['id']} | {r['type']} | {s:.3f} | {'yes' if g else 'no'} | {jac:.2f} | "
                   f"{Q[j][1]['text']} ({Q[j][0]}) |")
    out.append("")
    out.append(f"Evaluation questions whose closest synthetic question has cosine >= 0.90: "
               f"{[r['id'] for s, r, *_ in rows_sorted if s >= 0.90] or 'none'}")

    (ROOT / "results" / "synthetic_check.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))

# ================================================================================ dedupe
# Mark near-duplicate synthetic questions as excluded from training.
#
# A pair of questions written for DIFFERENT articles with bge-m3 cosine >= 0.95 asks the same thing
# (mostly the shared clauses of the penalty articles: "does the fine double if repeated?", "per worker?").
# As training pairs they would teach a distinction the question itself cannot support, so BOTH questions
# of every such pair get  "excluded": "<reason>"  in data/synthetic_questions.json. They stay in the file
# for review; make_pairs in finetune.py skips them. Decided by the team on 2026-12-16.

THRESHOLD = 0.95


def run_dedupe():
    data = json.load(open(OUT, encoding="utf-8"))
    Q = [(aid, q) for aid, rec in data["articles"].items() for q in rec["questions"]]
    emb, _ = DenseEncoder("bge-m3").encode_passages([normalize_light(q["text"]) for _, q in Q])
    S = emb @ emb.T
    pairs = [(float(S[i, j]), i, j) for i in range(len(Q)) for j in range(i + 1, len(Q))
             if S[i, j] >= THRESHOLD and Q[i][0] != Q[j][0]]
    for q in (q for _, q in Q):
        q.pop("excluded", None)  # re-running recomputes from scratch
    for s, i, j in sorted(pairs, reverse=True):
        for a, b in ((i, j), (j, i)):
            reason = f"near-duplicate (cosine {s:.3f}) of a question for {Q[b][0]}"
            Q[a][1].setdefault("excluded", reason)
    excluded = [(aid, q) for aid, q in Q if "excluded" in q]
    data["meta"]["near_duplicates"] = (f"{len(pairs)} cross-article pairs with bge-m3 cosine >= {THRESHOLD}; both "
                                       f"questions of each pair are marked 'excluded' and not used for training "
                                       f"({len(excluded)} questions).")
    tmp = OUT.with_suffix(".tmp")
    json.dump(data, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tmp.replace(OUT)
    print(data["meta"]["near_duplicates"])
    for aid, q in excluded:
        print(f"  {aid} ({q['style']}): {q['text']}  [{q['excluded']}]")
    print("articles involved:", sorted({aid for aid, _ in excluded}, key=lambda x: int(x.split('-')[1])))


# =========================================================================================== command line
COMMANDS = {
    "extract": (run_extract, "gazette PDF -> article JSON"),
    "generate": (run_generate, "ask Gemini for 2 formal + 2 colloquial questions per article"),
    "check": (run_check, "checks on data/synthetic_questions.json -> results/synthetic_check.md"),
    "dedupe": (run_dedupe, "mark cross-article near-duplicates as excluded (rewrites the file)"),
}


def main():
    top = argparse.ArgumentParser(
        description="Data preparation. Options after the subcommand go to that step.",
        epilog="subcommands:\n" + "\n".join(f"  {c:<9} {h}" for c, (_, h) in COMMANDS.items())
               + "\n\nrun '<subcommand> --help' for its options",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("command", choices=list(COMMANDS), metavar="subcommand")
    cmd = top.parse_args(sys.argv[1:2]).command
    fn, help_ = COMMANDS[cmd]
    sys.argv = [f"{Path(sys.argv[0]).name} {cmd}"] + sys.argv[2:]  # the subcommand parses its own options
    if cmd in ("check", "dedupe"):  # no options: still give --help and reject unknown ones
        argparse.ArgumentParser(prog=sys.argv[0], description=help_).parse_args()
    fn()


if __name__ == "__main__":
    main()
