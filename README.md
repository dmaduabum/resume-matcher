# Résumé–Job Matcher

A Streamlit app that shows **which requirements of a job your résumé gives evidence for, and which it doesn't**.

Most résumé matchers give you one opaque score. This one breaks the job description into its requirements and pairs each with the closest line of your résumé, so you can see exactly where the fit is strong and where it's thin. Then you can decide what to reword, what to add, and what to handle in the cover letter.

## What it does

- **Requirement-by-requirement matching.** Each line of the job description is embedded and paired with its most similar résumé line. Requirements above a similarity threshold count as covered.
- **Fit score (0–100).** A weighted blend of requirement coverage (50%), whole-document similarity (25%) and named-skill overlap (25%).
- **Skill gaps.** Extracts named tools and methods (about 70 skills with aliases, weighted toward data science and research) and lists the ones the job asks for that your résumé doesn't show.
- **Rank several jobs at once.** Paste up to ten job descriptions to see which fits best.
- **Optional written advice.** With an Anthropic or OpenAI key, an LLM suggests specific edits tied to real lines of your résumé. It is told never to invent experience.
- **Reads PDF, DOCX and plain text.**

## Matching methods

| Method | Recognizes paraphrases | Needs |
|---|---|---|
| Sentence embeddings (default) | Yes: "ran A/B tests" matches "online experiments" | `sentence-transformers`; downloads a small model (about 90 MB) on first run |
| TF-IDF keyword overlap | No: shared words only | nothing extra |
| OpenAI embeddings | Yes | `openai` and an API key |

If the sentence-embedding model can't be loaded, the app falls back to TF-IDF and says so.

## Run it

```bash
git clone https://github.com/dmaduabum/resume-matcher.git
cd resume-matcher
pip install -r requirements.txt
streamlit run app.py
```

Turn on **Fill in sample résumé and jobs** in the sidebar to try it with the examples in `samples/`.

For written advice, set a key before launching, or paste one into the sidebar (kept for the session only):

```bash
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY=...
```

## Use it from Python

```python
from resume_matcher import Matcher, get_embedder, read_text

resume = read_text("my_resume.pdf")
jobs = [("Economist", open("econ.txt").read()), ("Data Scientist", open("ds.txt").read())]

for r in Matcher(get_embedder("auto")).match_many(resume, jobs):
    print(r.job_title, r.score, f"{r.coverage:.0%} covered", r.missing_skills)
    for q in r.weakest(3):
        print("  weak:", q.requirement, "<-", q.best_evidence)
```

## Project layout

```
app.py                     Streamlit interface
resume_matcher/
  parsing.py               reading files, splitting text into requirement-sized units
  embeddings.py            sentence-transformers, TF-IDF and OpenAI backends
  matcher.py               requirement coverage and the fit score
  skills.py                skill vocabulary and gap analysis
  advice.py                optional LLM advice
samples/                   example résumé and job descriptions
tests/                     unit tests and an end-to-end app test
```

## Tests

```bash
pip install pytest
pytest
```

## Limitations

- The score measures textual evidence, not ability. A strong candidate with a terse résumé will score low, and that's the point: it shows what to spell out.
- The similarity thresholds are heuristics. The defaults for sentence embeddings (0.45) and TF-IDF (0.10) can be changed with `Matcher(embedder, threshold=...)`.
- The skill vocabulary leans toward data science, economics and research roles. Add your field's terms to `SKILLS` in `resume_matcher/skills.py`.

## License

MIT
