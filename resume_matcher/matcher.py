"""Score how well a résumé fits a job description, requirement by requirement."""

from dataclasses import dataclass, field

import numpy as np

from .parsing import clean, split_units
from .skills import skill_gap


@dataclass
class RequirementMatch:
    requirement: str
    best_evidence: str
    similarity: float
    covered: bool


@dataclass
class MatchResult:
    job_title: str
    score: float                 # 0-100 overall fit
    document_similarity: float   # cosine of whole documents
    coverage: float              # share of requirements with good evidence
    skill_overlap: float         # share of the job's skills on the résumé
    requirements: list = field(default_factory=list)
    matched_skills: list = field(default_factory=list)
    missing_skills: list = field(default_factory=list)
    extra_skills: list = field(default_factory=list)

    def strongest(self, k=3):
        return sorted(self.requirements, key=lambda r: -r.similarity)[:k]

    def weakest(self, k=3):
        return sorted(self.requirements, key=lambda r: r.similarity)[:k]


class Matcher:
    """Match a résumé to one or more job descriptions.

    The overall score blends three signals:

    * requirement coverage: each job line is paired with its most similar
      résumé line, and counts as covered above ``threshold``;
    * whole-document similarity;
    * overlap in named skills.

    Parameters
    ----------
    embedder : object with ``fit(corpus)`` and ``encode(texts)``
    threshold : float, optional
        Similarity above which a requirement counts as covered. Defaults to
        a value suited to the embedder (lower for TF-IDF, which gives
        smaller similarities).
    weights : tuple of three floats
        Weights on (coverage, document similarity, skill overlap).
    """

    def __init__(self, embedder, threshold=None, weights=(0.5, 0.25, 0.25)):
        self.embedder = embedder
        is_tfidf = type(embedder).__name__ == "TfidfEmbedder"
        self.threshold = threshold if threshold is not None else (0.1 if is_tfidf else 0.45)
        # similarities are rescaled from [floor, ceiling] to [0, 1] before scoring
        self._floor, self._ceiling = (0.0, 0.3) if is_tfidf else (0.15, 0.75)
        w = np.asarray(weights, dtype=float)
        self.weights = w / w.sum()

    def _rescale(self, s):
        return float(np.clip((s - self._floor) / (self._ceiling - self._floor), 0, 1))

    def match(self, resume_text, job_text, job_title="Job"):
        return self.match_many(resume_text, [(job_title, job_text)])[0]

    def match_many(self, resume_text, jobs):
        """Score a résumé against several jobs, best fit first.

        ``jobs`` is a list of ``(title, description)`` pairs.
        """
        resume_text = clean(resume_text)
        r_units = split_units(resume_text)
        if not r_units:
            raise ValueError("Could not find any content in the résumé.")
        job_units = []
        for title, text in jobs:
            units = split_units(text)
            if not units:
                raise ValueError(f"Could not find any requirements in '{title}'.")
            job_units.append(units)

        corpus = [resume_text] + [clean(t) for _, t in jobs] + r_units + sum(job_units, [])
        self.embedder.fit(corpus)
        r_doc = self.embedder.encode([resume_text])[0]
        r_emb = self.embedder.encode(r_units)

        results = []
        for (title, text), units in zip(jobs, job_units):
            j_doc = self.embedder.encode([clean(text)])[0]
            j_emb = self.embedder.encode(units)
            sims = j_emb @ r_emb.T                       # requirements x résumé lines
            best = sims.argmax(axis=1)
            reqs = [RequirementMatch(u, r_units[b], float(sims[i, b]),
                                     bool(sims[i, b] >= self.threshold))
                    for i, (u, b) in enumerate(zip(units, best))]
            doc_sim = float(r_doc @ j_doc)
            coverage = float(np.mean([r.covered for r in reqs]))
            matched, missing, extra = skill_gap(resume_text, text)
            n_job_skills = len(matched) + len(missing)
            overlap = len(matched) / n_job_skills if n_job_skills else coverage
            score = 100 * float(self.weights @ [coverage, self._rescale(doc_sim), overlap])
            results.append(MatchResult(title, round(score, 1), doc_sim, coverage, overlap,
                                       reqs, matched, missing, extra))
        return sorted(results, key=lambda r: -r.score)
