"""
Checks what a research run's report says. It's plain code, so the same report
always gets the same result.
"""

import re


def find_report_problems(report, facts, forbidden) -> list[str]:
    """
    Args:
        report (str): What the user would read.
        facts: As in Case.facts.
        forbidden: As in Case.forbidden.

    Returns:
        list: What's missing or shouldn't be there, in words. Empty if nothing.
    """
    text = plain(report)

    missing = [
        f"{spellings[0]!r} isn't in the report"
        for spellings in facts
        if not any(says(text, spelling) for spelling in spellings)
    ]
    present = [f"{phrase!r} is in the report" for phrase in forbidden if says(text, phrase)]

    return missing + present


def says(text, phrase) -> bool:
    """
    Whether plain() text has the phrase. Its last word may be longer, so "9 day"
    finds "9 days", but a number has to be the whole number: "5.10" isn't in
    "15.10" or "5.105".
    """
    pattern = r"(?<![\d.])" + re.escape(plain(phrase)) + r"(?!\.?\d)"

    return re.search(pattern, text) is not None


def plain(text) -> str:
    """
    Lower case, without Markdown's * and _, with 1,860 as 1860, and one space
    for a line break or a hyphen. So "**1,860**-kWh" is "1860 kwh".
    """
    text = re.sub(r"[*_`]", "", text.lower())
    # Only whole groups of three. A normal space doesn't separate them, or
    # "in 2024 412,000" would be one number. These are the narrow ones
    text = re.sub(
        r"(?<!\d)\d{1,3}(?:[,\u00a0\u2009\u202f]\d{3})+(?!\d)",
        lambda number: re.sub(r"\D", "", number[0]),
        text,
    )

    return re.sub(r"[\s\u2010-\u2014-]+", " ", text)
