"""Optional LLM-written advice on closing the gaps a match reveals.

The matcher never needs an API key. Advice is generated only when the user
supplies one (OpenAI or Anthropic), and the prompt tells the model not to
invent experience.
"""

import os

SYSTEM_PROMPT = (
    "You are a careful career advisor. Using only what the résumé actually "
    "says, explain how well it fits the job and how to tailor it. Never "
    "invent experience, numbers or skills the candidate has not shown; when "
    "something is missing, say so and suggest how they could honestly "
    "address it (reframing real work, a short project, or the cover letter)."
)


def build_prompt(result, resume_text, job_text):
    weak = "\n".join(f"- {r.requirement} (closest résumé line: \"{r.best_evidence}\", "
                     f"similarity {r.similarity:.2f})" for r in result.weakest(5))
    strong = "\n".join(f"- {r.requirement} <- \"{r.best_evidence}\"" for r in result.strongest(5))
    return f"""Job: {result.job_title}
Fit score: {result.score:.0f}/100 (requirement coverage {result.coverage:.0%})
Skills the job names that the résumé shows: {', '.join(result.matched_skills) or 'none'}
Skills the job names that the résumé does not show: {', '.join(result.missing_skills) or 'none'}

Best-supported requirements:
{strong}

Least-supported requirements:
{weak}

Write, in under 250 words:
1. A two-sentence verdict on fit.
2. Three to five specific résumé edits, each tied to a real line of the résumé.
3. Gaps that can't be closed by rewording, and an honest way to handle each.

=== JOB DESCRIPTION ===
{job_text[:6000]}

=== RÉSUMÉ ===
{resume_text[:6000]}"""


def available_providers():
    out = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        out.append("anthropic")
    if os.environ.get("OPENAI_API_KEY"):
        out.append("openai")
    return out


def generate_advice(result, resume_text, job_text, provider, api_key=None, model=None):
    prompt = build_prompt(result, resume_text, job_text)
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        msg = client.messages.create(
            model=model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-6"),
            max_tokens=900, system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        resp = client.chat.completions.create(
            model=model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}])
        return resp.choices[0].message.content
    raise ValueError("provider must be 'anthropic' or 'openai'.")
