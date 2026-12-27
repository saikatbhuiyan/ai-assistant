"""Writes the final report from the verified findings only."""

from research_agent.llm import ask

REPORT_PROMPT = """You are a professional research report writer. Write a clear,
structured report using only the supplied verified research findings. Do not
invent facts or sources. If the findings aren't enough for a section, say so.
Use Markdown: a ## heading for each section, bullet points for the key findings,
and no HTML."""

SECTIONS = [
    "Executive summary",
    "Introduction",
    "Key findings",
    "Analysis",
    "Limitations",
    "Conclusion",
    "Sources",
]


def generate_report(user_request, verified_notes) -> str:
    """
    Returns the report as text.

    With no verified findings, says so instead of asking the model, which
    would write a report anyway, from what it already knows.
    """
    if not verified_notes:
        return (
            "No findings could be verified, so there's no report. The agent's "
            "answer above isn't backed by checked evidence."
        )

    findings = "\n\n".join(
        f"Source: {note['source']}\n"
        f"Finding: {note['finding']}\n"
        f"Evidence: {note['evidence']}"
        for note in verified_notes
    )

    message = ask(
        [
            {"role": "system", "content": REPORT_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Research request:\n{user_request}\n\n"
                    f"Verified research findings:\n{findings}\n\n"
                    f"Write the report with these sections: {', '.join(SECTIONS)}."
                ),
            },
        ]
    )

    return (message.content or "").strip()
