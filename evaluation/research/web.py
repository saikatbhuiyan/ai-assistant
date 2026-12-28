"""
A small web of saved pages, which the research agent searches and reads instead
of the real one.

Real websites change and block searches, so a different result could come from
them and not from a change in the agent. The pages are invented, a ferry
included, so the model can't know the answers from its training: a right one
was read.

Each file in pages/ is a whole web page. Its address is in its canonical link
and its search snippet in its description, as on many real pages.
"""

import re
from pathlib import Path

from bs4 import BeautifulSoup

from research_agent.tools import MAX_SEARCH_RESULTS, page_text

PAGES = Path(__file__).parent / "pages"


class SavedWeb:
    """Has the same two functions as research_agent/tools.py."""

    def __init__(self, folder=PAGES):
        self.results = {}
        self.texts = {}

        for path in sorted(folder.glob("*.html")):
            html = path.read_text(encoding="utf-8")
            soup = BeautifulSoup(html, "html.parser")
            url = str(soup.select("link[rel=canonical]")[0]["href"])

            self.results[url] = {
                "title": soup.select("title")[0].get_text(strip=True),
                "url": url,
                "snippet": str(soup.select("meta[name=description]")[0]["content"]),
            }
            # The agent's own function, so a change to it is evaluated too
            self.texts[url] = page_text(html)

    def search_web(self, query, max_results=5) -> list[dict]:
        """The pages that contain the most different words of the query."""

        max_results = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
        wanted = words(query)
        scores = {
            url: len(wanted & words(result["title"] + " " + self.texts[url]))
            for url, result in self.results.items()
        }
        # sorted() keeps the order of equal ones, so a query always gets the
        # same results
        best = sorted(scores, key=lambda url: scores[url], reverse=True)

        return [self.results[url].copy() for url in best if scores[url]][:max_results]

    def read_web_page(self, url) -> str:

        if url not in self.texts:
            raise LookupError(f"404 Not Found: {url}")

        return self.texts[url]


def words(text) -> set[str]:
    """Its words, without short ones such as "the", which are on every page."""

    return {word for word in re.findall(r"\w+", text.lower()) if len(word) > 3}
