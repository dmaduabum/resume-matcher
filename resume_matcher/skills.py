"""Skill extraction from a curated vocabulary, with aliases."""

import re

# canonical name -> aliases (lower case). Extend freely.
SKILLS = {
    # languages & tools
    "Python": ["python"], "R": [r"\bR\b"], "SQL": ["sql", "postgres", "mysql", "bigquery", "snowflake"],
    "Stata": ["stata"], "MATLAB": ["matlab"], "Julia": ["julia"], "Scala": ["scala"],
    "Java": [r"\bjava\b"], "C++": [r"c\+\+"], "JavaScript": ["javascript", "typescript"],
    "Git": [r"\bgit\b", "github", "gitlab"], "Docker": ["docker", "container"],
    "Spark": ["spark", "pyspark"], "AWS": [r"\baws\b", "amazon web services", "sagemaker"],
    "GCP": [r"\bgcp\b", "google cloud"], "Azure": ["azure"], "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"], "Excel": ["excel", "spreadsheet"], "dbt": [r"\bdbt\b"],
    "Airflow": ["airflow"], "HPC / SLURM": ["slurm", r"\bhpc\b", "high-performance computing", "cluster computing"],
    "Streamlit": ["streamlit"], "LaTeX": ["latex"],
    # python/R libraries
    "pandas": ["pandas"], "NumPy": ["numpy"], "scikit-learn": ["scikit-learn", "sklearn"],
    "PyTorch": ["pytorch", "torch"], "TensorFlow": ["tensorflow", "keras"],
    "statsmodels": ["statsmodels"], "tidyverse": ["tidyverse", "dplyr", "ggplot"],
    "Hugging Face": ["hugging face", "huggingface", "transformers library"],
    # methods
    "Causal inference": ["causal inference", "causal effect", "treatment effect", "causal ml", "causal machine learning", "causal forest", "causal analysis", "heterogeneous effect"],
    "A/B testing": ["a/b test", "ab test", "online experiment", "experimentation platform"],
    "Experimental design": ["experimental design", "randomized controlled trial", r"\brct", "field experiment", "randomized saturation", "experiment design"],
    "Difference-in-differences": ["difference-in-differences", "diff-in-diff", r"\bdid\b", "event study"],
    "Regression discontinuity": ["regression discontinuity", r"\brdd?\b"],
    "Instrumental variables": ["instrumental variable", r"\biv\b", "2sls"],
    "Matching": ["propensity score", "matching estimator", "mahalanobis", "matched sample", "k-tuples"],
    "Econometrics": ["econometric"], "Panel data": ["panel data", "fixed effects", "longitudinal"],
    "Bayesian statistics": ["bayesian", "mcmc", "stan "],
    "Time series": ["time series", "forecasting", "arima"],
    "Statistical modeling": ["regression", "statistical model", "glm", "mixed model", "hierarchical model"],
    "Hypothesis testing": ["hypothesis test", "power analysis", "statistical significance", "multiple testing"],
    "Survey methods": ["survey", "questionnaire", "sampling design"],
    "Machine learning": ["machine learning", r"\bml\b", "random forest", "gradient boosting", "xgboost", "causal forest"],
    "Deep learning": ["deep learning", "neural network"],
    "NLP": [r"\bnlp\b", "natural language processing", "text analysis", "topic model", "bertopic", "sentiment analysis", "text-as-data"],
    "LLMs": [r"\bllms?\b", "large language model", r"\bgpt", "prompt engineering"],
    "Embeddings": ["embedding"],
    "Network analysis": ["network analysis", "social network", r"\bgraphs?\b", "peer effects", "spillover"],
    "Structural modeling": ["structural model", "demand estimation", r"\bblp\b", "discrete choice"],
    "Optimization": ["optimization", "integer programming", "linear programming", "network flow", "gurobi"],
    "Simulation": ["simulation", "monte carlo"],
    "Data visualization": ["data visualization", "visualization", "dashboard"],
    "Data pipelines": ["data pipeline", r"\betl\b", "data engineering", "web scraping", "scraper"],
    "Qualitative research": ["interview", "qualitative", "mixed-methods", "mixed methods", "user research"],
    "Pricing": ["pricing", "price elasticity", "revenue management"],
    "Marketplaces": ["marketplace", "two-sided", "platform"],
    "Product analytics": ["product analytics", r"\bmetrics\b", r"\bkpis?\b", "funnel", "retention"],
    "Stakeholder communication": ["stakeholder", "present findings", "policy brief", "communicat"],
}

_COMPILED = {
    name: [re.compile(a if a.startswith(r"\b") or "\\" in a else re.escape(a), re.I)
           for a in aliases]
    for name, aliases in SKILLS.items()
}


def extract_skills(text):
    """Return the set of canonical skills mentioned in ``text``."""
    found = set()
    for name, patterns in _COMPILED.items():
        if any(p.search(text) for p in patterns):
            found.add(name)
    return found


def skill_gap(resume_text, job_text):
    """Compare skills: (matched, missing, extra) as sorted lists."""
    r, j = extract_skills(resume_text), extract_skills(job_text)
    return sorted(r & j), sorted(j - r), sorted(r - j)
