"""
The research agent's tools: search the web, and read a web page.

The model chooses when to call them and with what, so their inputs aren't
trusted: a web page the agent reads can tell the model which URL to read next.
"""

import ipaddress
import socket
from urllib.parse import parse_qs, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

SEARCH_URL = "https://html.duckduckgo.com/html/"

# DuckDuckGo answers requests that say they come from Python with a "prove
# you're human" page, so this says it's a browser, as the lesson does. That's
# a workaround DuckDuckGo objects to: fine for a learning project, but use a
# search API for anything more
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    )
}

TIMEOUT_SECONDS = 20

# The model may ask for any number, as text or a number
MAX_SEARCH_RESULTS = 10

# A page's text is sent to the model, so only the start of a long page
MAX_PAGE_CHARACTERS = 12_000

# Stops a huge file being downloaded only to keep its first 12,000 characters
MAX_DOWNLOAD_BYTES = 2_000_000
MAX_REDIRECTS = 5
READABLE_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


def search_web(query, max_results=5) -> list[dict]:
    """
    Search the web using DuckDuckGo.

    Args:
        query (str): What to search for.
        max_results (int): How many results to return, at most 10.

    Returns:
        list: One {"title", "url", "snippet"} per result.

    Raises:
        RuntimeError: If DuckDuckGo asks to confirm a person is searching.
        requests.RequestException: If the search fails.
    """
    max_results = max(1, min(int(max_results), MAX_SEARCH_RESULTS))

    response = requests.get(
        SEARCH_URL, params={"q": query}, headers=HEADERS, timeout=TIMEOUT_SECONDS
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Its challenge page comes with 202, which raise_for_status() accepts, so
    # without this check a blocked search would look like no results
    if response.status_code == 202 or "bots use DuckDuckGo" in response.text:
        raise RuntimeError(
            "DuckDuckGo asked to confirm a person is searching, so there are no "
            "results. Try again later."
        )

    results = []

    for result in soup.select(".result"):
        # A sponsored link isn't a source
        if "result--ad" in result.get("class", []):
            continue

        link = result.select_one(".result__a")
        if link is None:
            continue

        snippet = result.select_one(".result__snippet")

        results.append(
            {
                "title": link.get_text(strip=True),
                "url": real_url(link.get("href", "")),
                "snippet": snippet.get_text(" ", strip=True) if snippet else "",
            }
        )

        if len(results) == max_results:
            break

    return results


def real_url(href) -> str:
    """
    The page a DuckDuckGo result links to.

    Its links go through DuckDuckGo, as "//duckduckgo.com/l/?uddg=<the page>",
    which has no https: and can't be fetched as it is.
    """
    target = parse_qs(urlsplit(href).query).get("uddg")
    if target:
        return target[0]

    return urljoin("https:", href)


def read_web_page(url) -> str:
    """
    Download a web page and return its text.

    Args:
        url (str): The page's address, starting with http:// or https://.

    Returns:
        str: The page's readable text, up to 12,000 characters.

    Raises:
        PermissionError: If the address, or one it redirects to, isn't public.
        ValueError: If the address isn't http(s), or the file isn't a web page.
        requests.RequestException: If the download fails.
    """
    response = fetch_public(url)

    content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
    if content_type and content_type not in READABLE_TYPES:
        response.close()
        raise ValueError(f"Not a web page: {content_type}")

    return page_text(read_limited(response))


def page_text(html) -> str:
    """The page's readable text, up to 12,000 characters."""

    soup = BeautifulSoup(html, "html.parser")

    # Code and styling, not text
    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    text = soup.get_text("\n", strip=True)

    return text[:MAX_PAGE_CHARACTERS]


def fetch_public(url):
    """
    GETs the URL, following redirects only to public addresses.

    requests would follow a redirect anywhere, such as from a public page to
    http://localhost, so each one is checked first.
    """
    for _ in range(MAX_REDIRECTS + 1):
        check_public(url)

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=TIMEOUT_SECONDS,
            allow_redirects=False,
            stream=True,
        )

        if not response.is_redirect:
            response.raise_for_status()
            return response

        response.close()
        url = urljoin(url, response.headers["Location"])

    raise requests.TooManyRedirects(f"More than {MAX_REDIRECTS} redirects")


def check_public(url):
    """
    Raises unless the URL is http(s) and every address its host has is public.

    Not public: this computer (localhost), the home or office network, and
    addresses such as a cloud server's settings at 169.254.169.254.

    Raises:
        ValueError: If it isn't an http(s) URL with a host.
        PermissionError: If an address isn't public.
    """
    parts = urlsplit(url)

    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"Not an http(s) web address: {url}")

    port = parts.port or (443 if parts.scheme == "https" else 80)

    addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)

    for *_, address in addresses:
        # Python treats ::ffff:127.0.0.1, which is 127.0.0.1 written as IPv6,
        # as 127.0.0.1. is_global, not is_private: 100.64.0.0/10, used by
        # Tailscale and some internet providers, is neither
        ip = ipaddress.ip_address(address[0])

        if not ip.is_global:
            raise PermissionError(f"Not a public address: {parts.hostname} ({ip})")


def read_limited(response) -> str:
    """The response's text, stopping after MAX_DOWNLOAD_BYTES."""

    content = bytearray()

    for chunk in response.iter_content(chunk_size=65_536):
        content.extend(chunk)
        if len(content) >= MAX_DOWNLOAD_BYTES:
            break

    response.close()

    return content[:MAX_DOWNLOAD_BYTES].decode(response.encoding or "utf-8", "replace")
