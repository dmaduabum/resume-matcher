"""Match a résumé to job descriptions, requirement by requirement."""

from .embeddings import get_embedder
from .matcher import Matcher, MatchResult, RequirementMatch
from .parsing import read_text, split_units
from .skills import extract_skills, skill_gap

__version__ = "1.0.0"
__all__ = ["Matcher", "MatchResult", "RequirementMatch", "get_embedder",
           "read_text", "split_units", "extract_skills", "skill_gap"]
