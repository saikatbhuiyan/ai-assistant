"""
The findings the agent keeps while it researches, and their verification.

The model writes a finding and the evidence for it. That isn't checked against
the model: the evidence must be in the page it came from, word for word, and
only then is the model asked whether it supports the finding. A note is
verified when it's added, so verification can't be skipped.
"""

import json
import re

from research_agent.llm import ask

# Shorter evidence, such as "Yes" or a single name, proves nothing
MIN_EVIDENCE_CHARACTERS = 30

VERIFIER_PROMPT = """You are an evidence verification assistant. Decide whether
the evidence supports the finding. A finding that says more than the evidence,
such as "the most popular" when the evidence says "popular", isn't supported.
Return only JSON with exactly two fields:
{"supported": true or false, "explanation": "one short sentence"}"""


def add_research_note(research, source, finding, evidence) -> dict:
    """
    Stores a finding, verifies it, and returns the result for the model.

    Args:
        research: The run's Research, with the pages read so far.
        source (str): The URL the finding came from.
        finding (str): What the agent concluded.
        evidence (str): Text copied from the page that supports it.
    """
    verified, explanation = verify_note(research.pages, source, finding, evidence)

    research.notes.append(
        {
            "source": source,
            "finding": finding,
            "evidence": evidence,
            "verified": verified,
            "explanation": explanation,
        }
    )

    return {"status": "stored", "verified": verified, "explanation": explanation}


def get_research_notes(research) -> list[dict]:
    """Every note so far, as copies, so changing one doesn't change the run's."""

    return [note.copy() for note in research.notes]


def verified_notes(notes) -> list[dict]:
    """Only the notes that passed verification."""

    return [note.copy() for note in notes if note["verified"]]


def verify_note(pages, source, finding, evidence) -> tuple[bool, str]:
    """
    Checks a note in three steps, cheapest first. Returns (verified, why).

    1. The source is a page read in this run.
    2. The evidence is in that page's text.
    3. The model agrees the evidence supports the finding.
    """
    page = pages.get(source)

    if page is None:
        return False, "Not verified: that page wasn't read in this research."

    if len(evidence.strip()) < MIN_EVIDENCE_CHARACTERS:
        return False, "Not verified: the evidence is too short to show anything."

    if normalize(evidence) not in normalize(page):
        return False, (
            "Not verified: the evidence isn't in the page. Copy a sentence from "
            "the page word for word."
        )

    return verify_finding(source, finding, evidence)


def normalize(text) -> str:
    """
    Lower case, one space between words, and plain quotes and dashes.

    So the check doesn't fail on a line break or a curly quote the model
    copied differently.
    """
    text = text.lower()
    text = text.translate(str.maketrans("‘’“”–—", "''\"\"--"))
    return re.sub(r"\s+", " ", text).strip().strip("\"'").rstrip(".…").strip()


def verify_finding(source, finding, evidence) -> tuple[bool, str]:
    """Asks the model whether the evidence supports the finding."""

    message = ask(
        [
            {"role": "system", "content": VERIFIER_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Source: {source}\n\nFinding: {finding}\n\nEvidence: {evidence}"
                ),
            },
        ],
        response_format={"type": "json_object"},
    )

    try:
        result = json.loads(message.content or "")
        supported = result["supported"] is True
        explanation = str(result.get("explanation") or "")
    except (ValueError, TypeError, KeyError):
        # A reply that isn't the JSON asked for verifies nothing
        return False, "Not verified: the verifier's reply wasn't usable."

    return supported, explanation
