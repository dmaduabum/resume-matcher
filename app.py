"""Streamlit app: match a résumé to one or more job descriptions.

Run with:  streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from resume_matcher import Matcher, get_embedder, read_text
from resume_matcher.advice import available_providers, generate_advice

SAMPLES = Path(__file__).parent / "samples"

st.set_page_config(page_title="Résumé–Job Matcher", page_icon=None, layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model…")
def load_embedder(kind):
    return get_embedder(kind)


def sample(name):
    return (SAMPLES / name).read_text()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    backend = st.radio(
        "Matching method",
        ["auto", "tfidf", "openai"],
        format_func={"auto": "Semantic (sentence embeddings)",
                     "tfidf": "Keyword overlap (TF-IDF, no download)",
                     "openai": "OpenAI embeddings (needs key)"}.get,
        help="Semantic matching recognizes paraphrases; keyword overlap only "
             "counts shared words. Semantic falls back to keywords if the "
             "model can't be loaded.",
    )
    st.divider()
    st.subheader("Written advice (optional)")
    providers = available_providers()
    provider = st.selectbox("Provider", ["none", "anthropic", "openai"],
                            index=(["none", "anthropic", "openai"].index(providers[0])
                                   if providers else 0))
    api_key = None
    if provider != "none" and provider not in providers:
        api_key = st.text_input(f"{provider.title()} API key", type="password",
                                help="Used for this session only; never stored.")
    use_samples = st.toggle("Fill in sample résumé and jobs", value=False)

# ---------------------------------------------------------------- inputs
st.title("Résumé–Job Matcher")
st.caption("Pairs every line of a job description with the closest line of your "
           "résumé, so you can see which requirements you've shown evidence for "
           "and which you haven't.")

left, right = st.columns(2)
with left:
    st.subheader("Your résumé")
    upload = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    resume_default = sample("resume.txt") if use_samples else ""
    resume_text = st.text_area("…or paste it", value=resume_default, height=320,
                               key=f"resume_{use_samples}")
    if upload is not None:
        resume_text = read_text(upload.getvalue(), filename=upload.name)
        st.success(f"Read {len(resume_text.split())} words from {upload.name}.")

with right:
    st.subheader("Job descriptions")
    n_default = 2 if use_samples else 1
    n_jobs = st.number_input("How many jobs?", 1, 10, n_default)
    jobs = []
    for i in range(int(n_jobs)):
        files = sorted(SAMPLES.glob("job_*.txt"))
        d_title = files[i].stem.replace("job_", "").replace("_", " ").title() if use_samples and i < len(files) else f"Job {i + 1}"
        d_text = files[i].read_text() if use_samples and i < len(files) else ""
        with st.expander(d_title, expanded=(i == 0)):
            title = st.text_input("Title", value=d_title, key=f"t{i}_{use_samples}")
            text = st.text_area("Description", value=d_text, height=200, key=f"j{i}_{use_samples}")
        if text.strip():
            jobs.append((title or f"Job {i + 1}", text))

go = st.button("Match", type="primary", disabled=not (resume_text.strip() and jobs))

# ---------------------------------------------------------------- results
if go:
    embedder = load_embedder(backend)
    matcher = Matcher(embedder)
    try:
        results = matcher.match_many(resume_text, jobs)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    st.session_state["results"] = (results, resume_text, dict(jobs), embedder.name)

if "results" in st.session_state:
    results, r_text, job_texts, method = st.session_state["results"]
    st.divider()
    st.caption(f"Method: {method}")

    if len(results) > 1:
        st.subheader("Ranking")
        st.dataframe(pd.DataFrame([{
            "Job": r.job_title, "Fit score": r.score,
            "Requirements covered": f"{r.coverage:.0%}",
            "Skills matched": f"{len(r.matched_skills)}/{len(r.matched_skills) + len(r.missing_skills)}",
        } for r in results]), hide_index=True, use_container_width=True)

    for r in results:
        st.subheader(r.job_title)
        a, b, c = st.columns(3)
        a.metric("Fit score", f"{r.score:.0f}/100")
        b.metric("Requirements covered", f"{r.coverage:.0%}")
        c.metric("Job skills on résumé", f"{r.skill_overlap:.0%}")

        s1, s2 = st.columns(2)
        s1.markdown("**Skills you show**  \n" + (", ".join(r.matched_skills) or "—"))
        s2.markdown("**Skills the job names that your résumé doesn't**  \n"
                    + (", ".join(r.missing_skills) or "None, nice."))

        table = pd.DataFrame([{
            "Covered": "Yes" if q.covered else "No",
            "Job requirement": q.requirement,
            "Closest résumé line": q.best_evidence,
            "Similarity": round(q.similarity, 2),
        } for q in sorted(r.requirements, key=lambda q: q.similarity)])
        with st.expander("Requirement by requirement (weakest first)", expanded=len(results) == 1):
            st.dataframe(table, hide_index=True, use_container_width=True)

        if provider != "none":
            if st.button(f"Write advice for {r.job_title}", key=f"adv_{r.job_title}"):
                with st.spinner("Writing…"):
                    try:
                        st.markdown(generate_advice(r, r_text, job_texts[r.job_title],
                                                    provider, api_key=api_key))
                    except Exception as e:  # network, auth, missing package
                        st.error(f"Couldn't get advice: {e}")
        st.divider()
