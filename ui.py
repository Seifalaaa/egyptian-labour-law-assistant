"""Visual layer for the Labour Law assistant (Streamlit) - "case file" design.

The page is a kraft case-file folder: tabs on top, a white label (ملف استفسار رقم ...), a white paper
on the right with the question and the numbered الرأي (opinion), a red stamp, and index-card attachments on
the left - one per cited article. The bottom kraft strip is a real st.form (استفسار جديد).

Design reference: design/case_file_design/case_file_reference.html (+ target_screenshot.png). Fonts
(Noto Kufi 600/800 for headings, Noto Naskh 400 for body/law text) are bundled in assets/fonts and inlined.

Public API (called from app.py):
    apply_theme()                         -> once, right after st.set_page_config
    tabs_and_label(file_no)               -> the folder tabs + "ملف استفسار رقم 00X" label
    new_question_form()      -> str|None  -> bottom "استفسار جديد" strip (text input + اسأل)
    render_empty(examples)   -> str|None  -> empty paper + clickable example questions
    render_loading(question)              -> paper with "جاري تجهيز الرأي…"
    render_result(result, question)       -> paper (opinion + stamp) + attachment cards
    render_error(question, message)       -> paper with the error message, no stamp/cards
    loading_html(message)    -> str       -> HTML for the one-time model-preload screen

`result` keeps the same shape app.py already builds: status, answer, cited, other, timing, model, fallback
(timing / model / fallback are no longer shown).
"""
from __future__ import annotations

import base64
import html
import re
from functools import lru_cache
from pathlib import Path

import streamlit as st

FONT_DIR = Path(__file__).parent / "assets" / "fonts"

AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
CARD_ROTATIONS = [-1.2, 1.6, -0.6, 1.1, -1.4, 0.7]  # cycled over the attachment cards


def ar_num(value) -> str:
    return str(value).translate(AR_DIGITS)


# --------------------------------------------------------------------------- fonts & theme
@lru_cache(maxsize=1)
def _font_css() -> str:
    faces = [
        ("Kufi", "noto-kufi-arabic-arabic-600-normal.woff2", 600),
        ("Kufi", "noto-kufi-arabic-arabic-800-normal.woff2", 800),
        ("Naskh", "noto-naskh-arabic-arabic-400-normal.woff2", 400),
    ]
    out = []
    for family, file, weight in faces:
        path = FONT_DIR / file
        if not path.exists():
            continue
        data = base64.b64encode(path.read_bytes()).decode()
        out.append(
            f"@font-face{{font-family:'{family}';src:url(data:font/woff2;base64,{data}) format('woff2');"
            f"font-weight:{weight};font-style:normal;font-display:swap;}}"
        )
    return "\n".join(out)


# Colours and sizes come from the reference CSS. No Python interpolation here, so braces are literal.
# Streamlit (1.68) wraps every element in .stElementContainer (position:relative, text-align:left), so the
# parts that hang off the folder edge need their wrapper taken out of the flow first.
_STATIC_CSS = """
/* ---- page ---- */
html,body{background:#262B33;}   /* no light strip on overscroll */
.stApp{background:#262B33;background-image:radial-gradient(ellipse at 50% 30%,#323945,#1C2027 85%);background-attachment:fixed;
  color:#EDE6D6;}   /* light text for anything outside the folder; the folder sets its own dark ink */
[data-testid="stSidebar"]{color:#2A2622;}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent;}
[data-testid="stHeader"],[data-testid="stToolbar"],.stDeployButton,[data-testid="stDecoration"],#MainMenu,footer{display:none !important;}

/* ---- the folder = the main block container ---- */
.stApp .stMainBlockContainer{
  position:relative;direction:rtl;text-align:right;overflow:visible;box-sizing:border-box;
  width:calc(100% - 72px);max-width:1080px;margin:76px auto 48px;padding:30px 32px 30px;
  background:#D4B07A;border-radius:4px 0 4px 4px;color:#2A2622;
  box-shadow:0 1px 0 #B8945F,0 30px 50px -26px #0000008c;
}
.stApp,.stMainBlockContainer .stMarkdown [data-testid="stMarkdownContainer"]{font-family:'Naskh','Traditional Arabic',serif;}
.stMainBlockContainer .stElementContainer,.stMainBlockContainer [data-testid="stMarkdownContainer"]{text-align:right;}
.stMainBlockContainer .stElementContainer:has(style){position:absolute;height:0;}
.stMainBlockContainer .stElementContainer:has(.cf-tabs){position:absolute;top:0;right:0;left:0;width:auto;height:0;}
.stMainBlockContainer .stElementContainer:has(.cf-grid) [data-testid="stMarkdownContainer"]{margin-bottom:0;}
.cf-tabs,.cf-grid{line-height:normal;}
.cf-grid *,.cf-tabs *,.cf-lbl{box-sizing:border-box;}

/* ---- folder tabs ---- */
.cf-tabs{position:absolute;top:-40px;right:0;display:flex;gap:4px;}
.cf-tabs span{font-family:'Kufi',sans-serif;font-weight:600;font-size:15px;padding:9px 26px 12px;
  border-radius:9px 9px 0 0;background:#C4A06A;color:#5B4524;}
.cf-tabs span.on{background:#D4B07A;color:#2A2622;}

/* ---- white file label ---- */
.cf-lbl{position:absolute;top:-28px;left:36px;background:#FBFAF6;border:1px solid #9A8F7E;padding:6px 16px;
  font-family:'Kufi',sans-serif;font-size:13px;line-height:1.5;transform:rotate(-1deg);box-shadow:0 2px 4px #0002;z-index:5;}
.cf-lbl b{font-weight:800;font-size:15px;display:block;}

/* ---- grid: paper (right) + attachments (left) ---- */
.cf-grid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:34px;align-items:start;}

/* ---- paper (.st-key-cf-empty is the same paper as a st.container, so real buttons can sit on it) ---- */
.cf-paper,.st-key-cf-empty{background:#FBFBF8;padding:42px 40px 36px;position:relative;transform:rotate(.4deg);
  box-shadow:0 1px 2px #0003,0 12px 24px -14px #0006;}
.cf-paper{min-height:340px;overflow-wrap:anywhere;}
.cf-clip{position:absolute;top:-22px;right:46px;}
.cf-k{font-family:'Kufi',sans-serif;font-weight:600;font-size:13px;line-height:normal;color:#7A7064;margin-bottom:4px;}
.cf-pq{font-family:'Kufi',sans-serif;font-weight:800;font-size:25px;line-height:1.6;margin-bottom:22px;
  padding-bottom:16px;border-bottom:1px solid #DDD7CC;}

/* ---- opinion (numbered list) ---- */
.stMainBlockContainer .cf-ol{list-style:none;counter-reset:o;margin:0;padding:0;}
.stMainBlockContainer .cf-ol li{counter-increment:o;position:relative;margin:0 0 12px;padding:0 34px 0 0;font-size:18px;line-height:1.9;}
.cf-ol li::before{content:counter(o,arabic-indic);position:absolute;right:0;top:3px;width:27px;height:27px;
  border:1.5px solid #2A2622;border-radius:50%;font-family:'Kufi',sans-serif;font-size:13px;font-weight:600;
  display:grid;place-items:center;line-height:1;}
.cf-ref{font-family:'Kufi',sans-serif;font-size:13px;font-weight:600;color:#A2342B;white-space:nowrap;}
.cf-spacer{height:70px;}
.cf-loading{font-family:'Kufi',sans-serif;font-weight:600;font-size:14px;color:#7A7064;}
.cf-err{font-size:18px;line-height:1.9;color:#8C2B2B;}

/* ---- stamp ---- */
.cf-stamp{position:absolute;left:30px;bottom:26px;max-width:62%;border:3px double #A93A2F;color:#A93A2F;padding:8px 16px;
  font-family:'Kufi',sans-serif;text-align:center;transform:rotate(-7deg);opacity:.86;mix-blend-mode:multiply;line-height:1.5;}
.cf-stamp b{font-weight:800;font-size:17px;display:block;}
.cf-stamp span{font-size:12px;font-weight:600;}
.cf-stamp.out{border-color:#4A5A70;color:#4A5A70;}

/* ---- attachment cards (normal flow, so long texts never overlap) ---- */
.cf-card{background:#F8F8F5;padding:0 22px 18px;margin-bottom:20px;overflow-wrap:anywhere;
  box-shadow:0 1px 2px #0003,0 10px 20px -12px #0005;}
.cf-ch{display:flex;justify-content:space-between;align-items:baseline;gap:12px;font-family:'Kufi',sans-serif;
  margin:0 -22px 6px;padding:12px 22px 5px;border-bottom:2px solid #C2413A;}
.cf-ch small{font-size:12px;color:#7A7064;font-weight:600;white-space:nowrap;}
.cf-ch b{font-size:22px;font-weight:800;}
.stMainBlockContainer .cf-card p{font-size:15.5px;line-height:1.85;color:#3B362F;margin:0;}
.cf-card.sm{padding-bottom:12px;margin-bottom:14px;}
.cf-card.sm .cf-ch{padding-top:8px;padding-bottom:4px;}
.cf-card.sm .cf-ch b{font-size:16px;}
.stMainBlockContainer .cf-card.sm p{font-size:14px;line-height:1.75;}
.cf-rel-h{font-family:'Kufi',sans-serif;font-weight:600;font-size:14px;color:#4D3A1E;margin:8px 0 12px;}
.cf-more{margin-top:8px;}
.cf-more summary{cursor:pointer;width:fit-content;font-family:'Kufi',sans-serif;font-size:12px;font-weight:600;color:#A2342B;}
.cf-more summary:focus-visible{outline:2px solid #A2342B;outline-offset:3px;}
.cf-card:has(.cf-more[open])>p{display:none;}   /* the full text replaces the excerpt */
.cf-full{margin-top:6px;}
.stMainBlockContainer .cf-full p{margin-bottom:.4em;}
.stMainBlockContainer .cf-card .cf-full p.cf-src{font-size:13px;line-height:1.7;color:#7A7064;margin:8px 0 0;}

/* ---- empty state ---- */
.stMainBlockContainer .st-key-cf-empty{width:calc((100% - 34px)*.5745);min-height:300px;gap:14px;}
.st-key-cf-empty .stElementContainer:has(.cf-clip){position:static;}
.st-key-cf-empty [data-testid="stMarkdownContainer"]{margin-bottom:0;}
.st-key-cf-empty .cf-pq{margin-bottom:18px;}
.st-key-cf-ex{gap:10px;}
.st-key-cf-ex button{background:transparent;border:1px solid #B9AF9E;color:#2A2622;border-radius:2px;padding:6px 14px;min-height:0;}
.st-key-cf-ex button p{font-family:'Naskh',serif;font-size:17px;line-height:1.6;}
.st-key-cf-ex button:hover,.st-key-cf-ex button:focus-visible{border-color:#A2342B;color:#A2342B;background:transparent;}

/* ---- bottom "استفسار جديد" strip (real st.form) ---- */
.stMainBlockContainer .st-key-newq{background:#C9A570;padding:12px 16px;border-radius:3px;margin-top:14px;}
.st-key-newq .stForm{border:none;padding:0;}
.st-key-newq .stHorizontalBlock{align-items:center;gap:14px;flex-wrap:nowrap;}
.stMainBlockContainer .st-key-newq .stColumn{flex:0 0 auto;width:auto;min-width:0;}
.stMainBlockContainer .st-key-newq .stColumn:nth-child(2){flex:1 1 0;}
.st-key-newq [data-testid="stMarkdownContainer"]{margin-bottom:0;}
.cf-newq-label{font-family:'Kufi',sans-serif;font-weight:600;font-size:14px;line-height:normal;color:#4D3A1E;white-space:nowrap;}
.st-key-newq [data-testid="stTextInputRootElement"]{height:auto;background:#FBFBF8;border:none;border-bottom:2px dotted #8A8276;border-radius:0;}
.st-key-newq [data-testid="stTextInputRootElement"]:focus-within{border-bottom:2px solid #2A2622;box-shadow:none;}
.st-key-newq .stTextInput input{height:auto;background:transparent;color:#2A2622;font-family:'Naskh',serif;font-size:17px;
  line-height:1.5;padding:8px 14px;text-align:right;}
.st-key-newq .stTextInput input::placeholder{color:#767065;opacity:1;}
.st-key-newq [data-testid="InputInstructions"]{display:none;}
.st-key-newq button{background:#2A2622;color:#FBFBF8;border:none;border-radius:2px;padding:10px 28px;}
.st-key-newq button p{font-family:'Kufi',sans-serif;font-weight:600;font-size:15px;}
.st-key-newq button:hover,.st-key-newq button:active{background:#17140F;color:#FBFBF8;}
.st-key-newq button:focus-visible{outline:2px solid #2A2622;outline-offset:2px;color:#FBFBF8;}

/* ---- model-preload screen ---- */
.cf-preload{display:grid;place-items:center;min-height:50vh;font-family:'Kufi',sans-serif;font-size:18px;font-weight:600;}

/* ---- mobile: one column, no rotations ---- */
@media (max-width:900px){
  .stApp .stMainBlockContainer{width:calc(100% - 24px);margin-top:124px;padding:26px 14px 18px;}
  .cf-lbl{top:-106px;left:0;}                  /* above the tabs: there is no room beside them */
  .cf-tabs span{padding:9px 18px 12px;font-size:14px;}
  .cf-grid{grid-template-columns:minmax(0,1fr);gap:20px;}
  .cf-paper,.cf-card,.cf-stamp,.cf-lbl,.st-key-cf-empty{transform:none !important;}
  .cf-paper,.st-key-cf-empty{padding:40px 22px 26px;}
  .cf-paper{min-height:0;}
  .cf-pq{font-size:21px;}
  .cf-spacer{height:8px;}
  .cf-stamp{position:static;width:fit-content;max-width:100%;margin:0 auto 0 0;}
  .stMainBlockContainer .st-key-cf-empty{width:100%;min-height:0;}
  .st-key-newq .stHorizontalBlock{flex-wrap:wrap;gap:10px;}
  .stMainBlockContainer .st-key-newq .stColumn:nth-child(1){flex:0 0 100%;}
  .st-key-newq button{padding:10px 20px;}
}
"""


def apply_theme() -> None:
    """Inject fonts + styles. Call once, right after st.set_page_config."""
    st.markdown(f"<style>\n{_font_css()}\n{_STATIC_CSS}\n</style>", unsafe_allow_html=True)


_CLIP = ('<svg class="cf-clip" width="28" height="74" viewBox="0 0 28 74" fill="none" stroke="#8C939B" '
         'stroke-width="2.6" stroke-linecap="round"><path d="M20 24v32a6.5 6.5 0 0 1-13 0V13a8 8 0 0 1 16 0v40"/></svg>')


# --------------------------------------------------------------------------- building blocks
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _paras(text: str) -> str:
    return "".join(f"<p>{html.escape(p)}</p>" for p in (text or "").split("\n") if p.strip())


def _card_title(a: dict) -> str:
    """Card heading, e.g. 'مادة ١٥٧' (parentheses dropped, as in the reference)."""
    title = (a.get("label") or "").replace("(", "").replace(")", "").strip()
    return f"{title} (إصدار)" if a.get("part") == "issuance" else title  # both parts have an article 1


_SENTENCE_END = re.compile(r"(?<=[.؟!])(?<!\s[0-9٠-٩]\.)(?<!\s[0-9٠-٩]{2}\.)\s+")
_BULLET = re.compile(r"^\s*(?:[-•*]|[0-9٠-٩]{1,2}[.)\-])\s+")
_CITATION = re.compile(r"(?:ماد[ةه]|مادتين|مادتان|مواد)\s*((?:[\s(),،و]|[٠-٩]|من|إلى|رقم)+)")


def _points(answer: str) -> list[str]:
    """The answer as a list of points. The LLM nearly always returns one paragraph, so every sentence is a
    point; a very short opener ("نعم.") stays with the sentence after it. The wording is never changed."""
    points = []
    for line in (answer or "").split("\n"):
        carry = ""
        for s in _SENTENCE_END.split(_BULLET.sub("", line).strip()):
            carry = f"{carry} {s}".strip()
            if len(carry) >= 25:
                points.append(carry)
                carry = ""
        if carry:
            points.append(carry)
    return points


def _refs_for(point: str, cards: list[dict]) -> list[int]:
    """Attachment numbers (1-based) of the articles this point cites. Only numbers that follow the word
    "المادة/المواد" count, so "١٥ يومًا" is never read as article 15."""
    cited = set()
    for group in _CITATION.findall(ar_num(point)):
        cited.update(re.findall(r"[٠-٩]+", group))
    refs = []
    for i, a in enumerate(cards, 1):
        if a.get("part") == "issuance":
            ordinal = (a.get("label") or "").removeprefix("المادة").strip()
            if ordinal and ordinal in point and "إصدار" in point:
                refs.append(i)
        elif ar_num(a.get("number", "")) in cited:
            refs.append(i)
    return refs


def _opinion_html(answer: str, cards: list[dict]) -> str:
    points = _points(answer)
    refs = [_refs_for(p, cards) for p in points]
    if points and cards and not any(refs):  # articles cited by the pipeline but not named in the text
        refs[-1] = list(range(1, len(cards) + 1))
    items = []
    for p, r in zip(points, refs):
        tag = f' <span class="cf-ref">مرفق {" و".join(ar_num(i) for i in r)}</span>' if r else ""
        items.append(f"<li>{html.escape(p)}{tag}</li>")
    return '<ol class="cf-ol">' + "".join(items) + "</ol>"


def _stamp_html(status: str, cards: list[dict]) -> str:
    if status in ("excluded", "out_of_scope", "not_found"):
        return '<div class="cf-stamp out"><b>خارج نطاق القانون</b></div>'
    if status == "partial":
        return '<div class="cf-stamp"><b>إجابة جزئية</b></div>'
    nums = [(a.get("label") or "").removeprefix("المادة").strip() + " (إصدار)" if a.get("part") == "issuance"
            else ar_num(a["number"]) for a in cards]
    if not nums:
        return '<div class="cf-stamp"><b>مُسنَد بنص القانون</b></div>'
    label = f"المادة {nums[0]}" if len(nums) == 1 else "المواد " + " و".join(nums)
    return f'<div class="cf-stamp"><b>مُسنَد بنص القانون</b><span>{html.escape(label)}</span></div>'


def _excerpt(text: str, limit: int = 250) -> str:
    """First ~250 characters, cut at a word boundary."""
    text = _clean(text)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip("،؛. ") + "…"


def _card_html(a: dict, index: int, ref_no: int | None = None) -> str:
    """Index card. ref_no gives the "مرفق N" tag; without it the card is a smaller "مواد ذات صلة" one."""
    src = [a["hierarchy"].replace(" > ", "، ")] if a.get("hierarchy") else []
    if a.get("gazette_page"):
        src.append(f'الجريدة الرسمية، صفحة {ar_num(a["gazette_page"])}')
    extra = "".join(f'<p class="cf-src">{html.escape(s)}</p>' for s in src)
    tag = f"مرفق {ar_num(ref_no)}" if ref_no else ""
    rot = CARD_ROTATIONS[index % len(CARD_ROTATIONS)] * (1 if ref_no else 0.5)
    return (f'<div class="cf-card{"" if ref_no else " sm"}" style="transform:rotate({rot:g}deg)">'
            f'<div class="cf-ch"><small>{tag}</small><b>{html.escape(_card_title(a))}</b></div>'
            f'<p>{html.escape(_excerpt(a.get("text") or ""))}</p>'
            f'<details class="cf-more"><summary>النص كامل</summary>'
            f'<div class="cf-full">{_paras(a.get("text") or "")}{extra}</div></details></div>')


def _att_html(cited: list[dict], other: list[dict]) -> str:
    cards = "".join(_card_html(a, i, ref_no=i + 1) for i, a in enumerate(cited))
    if other:
        cards += '<div class="cf-rel-h">مواد ذات صلة</div>' + "".join(_card_html(a, i) for i, a in enumerate(other))
    return cards


def _grid(paper_inner: str, att_inner: str = "") -> str:
    return (f'<div class="cf-grid"><div class="cf-paper">{_CLIP}{paper_inner}</div>'
            f'<div class="cf-att">{att_inner}</div></div>')


# --------------------------------------------------------------------------- public renderers
def tabs_and_label(file_no) -> None:
    st.markdown(
        '<div class="cf-tabs"><span>السؤال</span><span class="on">الرأي</span><span>المرفقات</span></div>'
        f'<div class="cf-lbl"><b>ملف استفسار رقم {ar_num(f"{int(file_no):03d}")}</b>قانون العمل ١٤ لسنة ٢٠٢٥</div>',
        unsafe_allow_html=True,
    )


def render_result(result: dict, question: str) -> None:
    status = result.get("status", "answered")
    with_cards = status in ("answered", "partial")
    cited = (result.get("cited") or []) if with_cards else []
    other = (result.get("other") or []) if with_cards else []
    paper = (f'<div class="cf-k">موضوع الاستفسار</div>'
             f'<div class="cf-pq">{html.escape(_clean(question))}</div>'
             f'<div class="cf-k">الرأي</div>{_opinion_html(result.get("answer", ""), cited)}'
             f'<div class="cf-spacer"></div>{_stamp_html(status, cited)}')
    st.markdown(_grid(paper, _att_html(cited, other)), unsafe_allow_html=True)


def render_loading(question: str) -> None:
    paper = (f'<div class="cf-k">موضوع الاستفسار</div>'
             f'<div class="cf-pq">{html.escape(_clean(question))}</div>'
             f'<div class="cf-loading">جاري تجهيز الرأي…</div>')
    st.markdown(_grid(paper), unsafe_allow_html=True)


def render_error(question: str, message: str) -> None:
    q = html.escape(_clean(question)) if question else "—"
    paper = (f'<div class="cf-k">موضوع الاستفسار</div><div class="cf-pq">{q}</div>'
             f'<div class="cf-err">{html.escape(message)}</div>')
    st.markdown(_grid(paper), unsafe_allow_html=True)


def render_empty(examples: list[str] | None = None) -> str | None:
    """Empty-state paper with clickable example questions. Returns a clicked example, or None."""
    clicked = None
    with st.container(key="cf-empty"):
        st.markdown(
            f'{_CLIP}<div class="cf-k">موضوع الاستفسار</div>'
            '<div class="cf-pq">اكتب سؤالك في خانة الاستفسار الجديد</div>'
            '<div class="cf-k">أو جرّب سؤال من دول</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="cf-ex"):
            for i, ex in enumerate(examples or []):
                if st.button(ex, key=f"cf_ex_{i}"):
                    clicked = ex
    return clicked


def new_question_form() -> str | None:
    """Bottom kraft strip: text input + اسأل. Returns the submitted question, or None."""
    asked = None
    with st.container(key="newq"):
        with st.form("newq_form", clear_on_submit=True, border=False):
            c_lbl, c_in, c_btn = st.columns([0.16, 0.64, 0.20])
            with c_lbl:
                st.markdown('<div class="cf-newq-label">استفسار جديد</div>', unsafe_allow_html=True)
            with c_in:
                q = st.text_input("استفسار", label_visibility="collapsed",
                                  placeholder="اكتب سؤالك بالعامية أو الفصحى")
            with c_btn:
                if st.form_submit_button("اسأل"):
                    asked = (q or "").strip() or None
    return asked


def loading_html(message: str) -> str:
    """HTML for the one-time model-preload screen (written into an st.empty() by app.py)."""
    return f'<div class="cf-preload">{html.escape(message)}</div>'
