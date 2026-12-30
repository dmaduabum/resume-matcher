from pathlib import Path

import pytest

from resume_matcher import Matcher, extract_skills, get_embedder, read_text, skill_gap, split_units
from resume_matcher.advice import build_prompt

SAMPLES = Path(__file__).parent.parent / "samples"
RESUME = (SAMPLES / "resume.txt").read_text()
ECON = (SAMPLES / "job_marketplace_economist.txt").read_text()
MLE = (SAMPLES / "job_ml_engineer.txt").read_text()


@pytest.fixture
def matcher():
    return Matcher(get_embedder("tfidf"))


def test_split_units_drops_headings_and_bullets():
    units = split_units(RESUME)
    assert "EXPERIENCE" not in units and "SKILLS" not in units
    assert any(u.startswith("Designed and analyzed A/B tests") for u in units)
    assert all(not u.startswith("-") for u in units)


def test_long_paragraph_is_split_into_sentences():
    para = ("I built pipelines for court records in Python and cleaned them carefully. " * 3
            + "Then I ran randomized trials with many partners across several states and countries.")
    assert len(split_units(para)) >= 2


def test_skills_extraction_and_gap():
    s = extract_skills(RESUME)
    assert {"Python", "SQL", "A/B testing", "Difference-in-differences", "Machine learning"} <= s
    matched, missing, extra = skill_gap(RESUME, ECON)
    assert "Instrumental variables" in missing and "Regression discontinuity" in missing
    assert "SQL" in matched
    assert "Graph" not in " ".join(extract_skills("a paragraph about photography"))


def test_better_fit_ranks_first(matcher):
    results = matcher.match_many(RESUME, [("MLE", MLE), ("Economist", ECON)])
    assert [r.job_title for r in results] == ["Economist", "MLE"]
    assert results[0].score > results[1].score + 10
    assert 0 <= results[1].score <= results[0].score <= 100


def test_requirement_evidence_is_sensible(matcher):
    r = matcher.match(RESUME, ECON, "Economist")
    by_req = {q.requirement: q for q in r.requirements}
    q = by_req["Communicate findings and recommendations to senior product and finance leaders"]
    assert "stakeholders" in q.best_evidence
    assert not any("present)" in u for u in split_units(RESUME))  # role headers dropped
    assert len(r.strongest(3)) == 3 and r.weakest(1)[0].similarity <= r.strongest(1)[0].similarity


def test_identical_documents_score_high(matcher):
    r = matcher.match(ECON, ECON)
    assert r.coverage == 1.0 and r.score > 95


def test_empty_inputs_raise(matcher):
    with pytest.raises(ValueError):
        matcher.match("", ECON)
    with pytest.raises(ValueError):
        matcher.match(RESUME, "Hi")


def test_read_text_formats(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Built causal forests in Python for pricing")
    p = tmp_path / "cv.docx"
    d.save(p)
    assert "causal forests" in read_text(p)
    assert read_text(b"plain bytes text", filename="x.txt") == "plain bytes text"
    assert read_text("already a string") == "already a string"


def test_prompt_forbids_invention(matcher):
    r = matcher.match(RESUME, ECON, "Economist")
    prompt = build_prompt(r, RESUME, ECON)
    assert "Economist" in prompt and "Least-supported" in prompt
    from resume_matcher.advice import SYSTEM_PROMPT
    assert "Never invent" in SYSTEM_PROMPT
