"""Streamlit UI for the labour-law RAG.   Run:  python -m streamlit run app.py

Look and layout come from ui.py ("case file" design, see design/case_file_design/), with fonts in
assets/fonts and the theme in .streamlit/config.toml. This file only runs the pipeline and maps its output
to the ui.* renderers; it never touches retrieval, scripts/rag.py, the prompts or the models.

The retrieval model is chosen in the sidebar from rag.RETRIEVERS (only models present on disk are
listed); the default comes from the RAG_RETRIEVER environment variable. Adding the fine-tuned model means
saving it with `scripts/finetune.py train` (models/bge-m3-ft-all or models/bge-m3-ft-synthetic) - no change here.

The offline test model ("fake" LLM) is hidden from users; set RAG_DEV=1 (environment or .env) to show it.

Speed: the search model, index and LLM client are loaded once per server process (st.cache_resource). The
search model and index are preloaded up front, behind a one-time "جاري تحميل النموذج..." loading screen, so
the ~25 s wait happens before the UI appears instead of on the first question. Gemini is called in app mode
(rag.make_llm(app=True)): one quick retry, then a fallback flash-lite model.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import ui  # noqa: E402
from rag import (DEFAULT_GEMINI_MODEL, DEFAULT_K, DEFAULT_RETRIEVER, SCOPE_ARTICLE, Answerer,  # noqa: E402
                 Overloaded, QuotaExceeded, Retriever, available_retrievers, load_articles, make_llm, read_env)

EXAMPLES = ["ينفع يمشوني من غير سبب؟", "عايز أطلع حج، ليا إجازة؟", "إجازتي السنوية كام يوم؟"]

st.set_page_config(page_title="ملف استفسار - قانون العمل", page_icon="⚖️",
                   layout="centered", initial_sidebar_state="collapsed")
ui.apply_theme()

DEV = read_env("RAG_DEV", "") == "1"


@st.cache_resource(show_spinner=False)
def get_retriever(name):
    return Retriever(name)


@st.cache_resource
def _preloaded():
    """Retriever names already preloaded in this server process (shared across reruns and sessions),
    so the loading screen is shown once per model, not on every rerun."""
    return set()


@st.cache_resource
def get_llm(kind, model):
    return make_llm(kind, model, app=True)


@st.cache_resource
def get_answerer(retriever_name, kind, model, k):
    return Answerer(get_retriever(retriever_name), get_llm(kind, model), k)


@st.cache_data
def articles_by_id():
    return {a["id"]: a for a in load_articles()}


# ------------------------------------------------------------------ pipeline output -> ui.render_result
def ui_article(c, by_id):
    """One context item of the pipeline result -> the kit's article dict (original article text only)."""
    a = by_id[c["article_id"]]
    ref = by_id[c["cited_by"]]["article_number"] if c["role"] == "cited" and c.get("cited_by") in by_id else None
    return {"id": a["id"], "label": a["article_label"], "number": a["article_number"],
            "part": "issuance" if a["part"] == "issuance_law" else "labour",
            "hierarchy": a.get("hierarchy") or "", "text": a["text"],
            "gazette_page": a["gazette_page_start"], "referred_from": ref}


def to_ui_result(res, chosen_model):
    by_id = articles_by_id()
    if res["scope"] == "excluded":
        status = "excluded"
    elif res["scope"] == "unrelated":
        status = "out_of_scope"
    elif not res["answerable"]:
        status = "not_found"  # on topic, but no sent article addresses it (state added to ui.py)
    else:
        status = "answered"   # prompt v3 has no "partial" flag, so the kit's partial state is not used
    ctx = {c["article_id"]: c for c in res["context"]}
    cited = [aid for aid in res["cited_articles"] if aid in ctx]
    if status != "excluded":  # the scope article is shown as cited only when the answer rests on it
        cited = [aid for aid in cited if aid != SCOPE_ARTICLE]
    other = [c["article_id"] for c in res["context"] if c["article_id"] not in cited]
    llm = res["llm"]
    return {"status": status, "answer": res["answer"],
            "cited": [ui_article(ctx[aid], by_id) for aid in cited],
            "other": [ui_article(ctx[aid], by_id) for aid in other],
            "timing": {"search_s": res["seconds"]["retrieval"], "llm_s": res["seconds"]["llm"]},
            "model": llm.removeprefix("gemini:"),
            "fallback": llm not in ("fake", f"gemini:{chosen_model}")}


# ------------------------------------------------------------------ sidebar (settings, starts collapsed)
with st.sidebar:
    st.header("الإعدادات")
    names = available_retrievers()
    retriever_name = st.selectbox("نموذج البحث", names,
                                  index=names.index(DEFAULT_RETRIEVER) if DEFAULT_RETRIEVER in names else 0)
    k = st.slider("عدد المواد المرسلة للنموذج", 1, 10, DEFAULT_K)
    if DEV:  # developer-only: offline test model
        llm_kind = st.radio("نموذج الإجابة", ["gemini", "fake"],
                            format_func=lambda x: "Gemini" if x == "gemini" else "تجريبي (بدون Gemini)")
    else:
        llm_kind = "gemini"
    model = st.text_input("Gemini model", read_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
                          disabled=llm_kind != "gemini")
    st.caption("مادة نطاق التطبيق (المادة الأولى من مواد الإصدار) ترسل دائمًا مع المواد المسترجعة.")

# Preload the search model and index up front (once per server), not on the first question. On the very
# first load of a model the heavy work (~25 s) runs behind a one-time loading screen that replaces the whole
# page; on later reruns the retriever is cached and this is instant, so no message is shown.
done = _preloaded()
if retriever_name not in done:
    loading = st.empty()
    loading.markdown(ui.loading_html("جاري تحميل النموذج..."), unsafe_allow_html=True)
    get_retriever(retriever_name)
    done.add(retriever_name)
    loading.empty()
else:
    get_retriever(retriever_name)

# ------------------------------------------------------------------ case-file layout
file_no = max(1, st.session_state.get("n_asked", 0))
ui.tabs_and_label(file_no)

main = st.container()                 # the paper + attachments (stays above the bottom form)
asked = ui.new_question_form()        # bottom "استفسار جديد" strip

with main:                            # fill the folder according to the current state
    if st.session_state.get("pending"):
        ui.render_loading(st.session_state.get("question", ""))
    elif st.session_state.get("error"):
        ui.render_error(st.session_state.get("question", ""), st.session_state["error"])
    elif st.session_state.get("result"):
        ui.render_result(st.session_state["result"], st.session_state.get("question", ""))
    else:
        asked = ui.render_empty(EXAMPLES) or asked   # example questions are clickable

# A new question (typed or an example): open a new file, show the loading paper, then compute on rerun.
if asked:
    st.session_state["question"] = asked
    st.session_state["n_asked"] = st.session_state.get("n_asked", 0) + 1
    st.session_state["pending"] = True
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)
    st.rerun()

# Compute the answer while the loading paper is on screen, then rerun to show the result.
if st.session_state.get("pending"):
    try:
        answerer = get_answerer(retriever_name, llm_kind, model, k)
        res = answerer.answer(st.session_state["question"])
        st.session_state["result"] = to_ui_result(res, model)
    except Overloaded:
        st.session_state["error"] = "Gemini مشغول دلوقتي (وجربنا الموديل الاحتياطي كمان). جرّب تاني بعد دقيقة."
    except QuotaExceeded:
        st.session_state["error"] = "خلصت الحصة المجانية اليومية لـ Gemini. جرّب تاني بكرة."
    except Exception as e:  # show the error on the paper instead of a blank page
        st.session_state["error"] = f"حصل خطأ: {e}"
    st.session_state["pending"] = False
    st.rerun()
