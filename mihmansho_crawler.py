"""Crawl Mihmansho search-result pages into structured JSON.

Install dependencies:
    pip install requests beautifulsoup4

Use as a function:
    from mihmansho_crawler import crawl_mihmansho

    result = crawl_mihmansho("<search-url>")

Use from the command line:
    python mihmansho_crawler.py "<search-url>"
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import ALLOWED_HOSTS


_ALLOWED_HOSTS = ALLOWED_HOSTS
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)


class MihmanshoCrawlerError(RuntimeError):
    """Raised when a Mihmansho result page cannot be fetched or parsed."""


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _ascii_digits(value: str) -> str:
    return value.translate(_DIGIT_TRANSLATION)


def _first_int(value: str | None) -> int | None:
    if not value:
        return None
    match = re.search(r"\d+", _ascii_digits(value).replace(",", ""))
    return int(match.group()) if match else None


def _first_float(value: str | None) -> float | None:
    if not value:
        return None
    match = re.search(r"\d+(?:\.\d+)?", _ascii_digits(value))
    return float(match.group()) if match else None


def _price_toman(value: str | None) -> int | None:
    """Convert a localized Toman price string to an integer."""

    return _first_int(value)


def _text(node: Tag | None) -> str:
    return _clean_text(node.get_text(" ", strip=True)) if node else ""


def _number_after(pattern: str, value: str) -> int | None:
    match = re.search(pattern, _ascii_digits(value))
    return int(match.group(1)) if match else None


def _normalize_input_url(url: str) -> str:
    # A URL copied from Markdown may contain escaped ampersands (``\&``).
    cleaned = html.unescape(url.strip()).replace("\\&", "&")
    parsed = urlparse(cleaned)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must start with http:// or https://")
    if parsed.username or parsed.password:
        raise ValueError("URL must not contain a username or password")
    if not _ALLOWED_HOSTS:
        raise ValueError("MIHMANSHO_ALLOWED_HOSTS is not configured")
    if (parsed.hostname or "").lower() not in _ALLOWED_HOSTS:
        raise ValueError("The URL host is not in MIHMANSHO_ALLOWED_HOSTS")

    return cleaned


def _validate_final_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise MihmanshoCrawlerError("The server redirected to an invalid URL")
    if (parsed.hostname or "").lower() not in _ALLOWED_HOSTS:
        raise MihmanshoCrawlerError("The server redirected outside configured hosts")


def _build_session() -> requests.Session:
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)

    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "Chrome/150.0 Safari/537.36 MihmanshoBookingAssistant/1.0"
            ),
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.6",
        }
    )
    return session


def _download_html(
    session: requests.Session,
    url: str,
    *,
    timeout: tuple[float, float],
) -> tuple[str, str]:
    try:
        with session.get(
            url,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        ) as response:
            _validate_final_url(response.url)
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" not in content_type:
                raise MihmanshoCrawlerError(
                    f"Expected an HTML page, received {content_type or 'unknown'}"
                )

            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > _MAX_RESPONSE_BYTES:
                    raise MihmanshoCrawlerError("The HTML response is unexpectedly large")
                chunks.append(chunk)

            encoding = response.encoding or "utf-8"
            return b"".join(chunks).decode(encoding, errors="replace"), response.url
    except requests.RequestException as exc:
        raise MihmanshoCrawlerError(f"Could not fetch {url}: {exc}") from exc


def _absolute_image_urls(card: Tag, page_url: str) -> list[str]:
    images: list[str] = []
    seen: set[str] = set()

    for image in card.select("img"):
        candidates = (image.get("src"), image.get("data-src"))
        selected = next(
            (
                str(candidate)
                for candidate in candidates
                if candidate and str(candidate).startswith(("http://", "https://"))
            ),
            None,
        )
        if selected:
            absolute = urljoin(page_url, selected)
            if absolute not in seen:
                seen.add(absolute)
                images.append(absolute)

    return images


def _parse_card(card: Tag, page_url: str, page_number: int) -> dict[str, Any]:
    room_id = _first_int(str(card.get("data-id", "")))
    details_link = card.select_one("a.box-p.box-1[href]")
    details_url = urljoin(page_url, str(details_link.get("href"))) if details_link else None

    title = _text(card.select_one("h2.box-title"))
    location = _text(card.select_one(".box-title.smt small.pull-left"))
    location_parts = [part.strip() for part in location.split("|") if part.strip()]

    rating_text = _text(card.select_one(".rated-c"))
    reviews_text = _text(card.select_one(".review"))
    bookings_text = _text(card.select_one("small.unre span"))

    summary = _text(card.select_one(".features ul.iconMain li"))
    feature_items = [
        _text(item)
        for item in card.select(".features ul.text-feature li:not(.br)")
        if _text(item)
    ]
    all_features = " | ".join([summary, *feature_items])

    amenity_nodes = card.select(".features ul.text-feature.bt li span")
    amenities = []
    for node in amenity_nodes:
        value = _text(node)
        if value and value != "با" and value not in amenities:
            amenities.append(value)

    nightly_node = card.select_one(".price .rp.pr span")
    total_node = card.select_one(".price .rp.tot span")
    original_price_node = card.select_one(".price .rp.pr del")

    tags: list[str] = []
    for tag in card.select(
        ".bottom-card-tags .m-tag, .image-top-tags .m-tag, .image-bottom-tags .m-tag"
    ):
        value = _text(tag)
        if value and value not in tags:
            tags.append(value)

    images = _absolute_image_urls(card, page_url)

    return {
        "id": room_id,
        "title": title,
        "url": details_url,
        "image": images[0] if images else None,
        "images": images,
        "location": location,
        "neighborhood": location_parts[0] if len(location_parts) >= 1 else None,
        "city": location_parts[1] if len(location_parts) >= 2 else None,
        "province": location_parts[2] if len(location_parts) >= 3 else None,
        "latitude": _first_float(str(card.get("data-lat", ""))),
        "longitude": _first_float(str(card.get("data-lng", ""))),
        "rating": _first_float(rating_text),
        "review_count": _first_int(reviews_text),
        "booking_count": _first_int(bookings_text),
        "summary": summary or None,
        "room_count": _number_after(r"(\d+)\s*اتاق", all_features),
        "guest_capacity": (
            _number_after(r"تا\s*(\d+)\s*میهمان", all_features)
            or _number_after(r"حداکثر\s*(\d+)\s*نفر", all_features)
        ),
        "single_bed_count": _number_after(r"(\d+)\s*تخت یک نفره", all_features),
        "double_bed_count": _number_after(r"(\d+)\s*تخت دو نفره", all_features),
        "area_sqm": _number_after(r"(\d+)\s*متری", all_features),
        "features": feature_items,
        "amenities": amenities,
        "nightly_price_toman": _price_toman(_text(nightly_node)),
        "original_nightly_price_toman": _price_toman(_text(original_price_node)),
        "total_price_toman": _price_toman(_text(total_node)),
        "tags": tags,
        "source_page": page_number,
    }


def _parse_page(html_text: str, page_url: str) -> tuple[list[dict[str, Any]], str | None]:
    soup = BeautifulSoup(html_text, "html.parser")
    query = parse_qs(urlparse(page_url).query)
    page_number = _first_int(query.get("page", ["1"])[0]) or 1

    cards = soup.select("#result-list li.item-home[data-id]")
    listings = [_parse_card(card, page_url, page_number) for card in cards]

    next_link = soup.select_one('link[rel~="next"][href]')
    next_url = urljoin(page_url, str(next_link.get("href"))) if next_link else None
    return listings, next_url


def crawl_mihmansho(
    url: str,
    *,
    max_pages: int = 1,
    delay_seconds: float = 0.8,
    timeout: tuple[float, float] = (5.0, 30.0),
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Crawl one or more Mihmansho search-result pages.

    Args:
        url: A Mihmansho result URL, including optional ``cg``, ``st`` and ``en``.
        max_pages: Maximum number of result pages to follow. Defaults to one.
        delay_seconds: Polite delay between pages; ignored for a single page.
        timeout: Requests connect/read timeout pair in seconds.
        session: Optional preconfigured ``requests.Session`` for testing/reuse.

    Returns:
        A JSON-serializable dictionary containing the request filters and listings.

    Raises:
        ValueError: If input settings or the URL are invalid.
        MihmanshoCrawlerError: If downloading or parsing fails.
    """

    if not isinstance(max_pages, int) or isinstance(max_pages, bool) or not 1 <= max_pages <= 50:
        raise ValueError("max_pages must be an integer between 1 and 50")
    if delay_seconds < 0:
        raise ValueError("delay_seconds cannot be negative")
    if len(timeout) != 2 or timeout[0] <= 0 or timeout[1] <= 0:
        raise ValueError("timeout must contain positive connect/read values")

    requested_url = _normalize_input_url(url)
    owns_session = session is None
    http = session or _build_session()

    listings_by_id: dict[int | str, dict[str, Any]] = {}
    page_urls: list[str] = []
    visited: set[str] = set()
    current_url: str | None = requested_url

    try:
        while current_url and len(page_urls) < max_pages:
            if current_url in visited:
                break
            visited.add(current_url)

            html_text, final_url = _download_html(http, current_url, timeout=timeout)
            page_listings, next_url = _parse_page(html_text, final_url)
            page_urls.append(final_url)

            for index, listing in enumerate(page_listings):
                key: int | str = listing["id"] or f"{final_url}#{index}"
                listings_by_id[key] = listing

            if next_url and len(page_urls) < max_pages:
                _normalize_input_url(next_url)
                time.sleep(delay_seconds)
            current_url = next_url
    finally:
        if owns_session:
            http.close()

    query = parse_qs(urlparse(requested_url).query)
    return {
        "source_url": requested_url,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "filters": {
            "guest_count": _first_int(query.get("cg", [None])[0]),
            "start_date": query.get("st", [None])[0],
            "end_date": query.get("en", [None])[0],
        },
        "pages_crawled": len(page_urls),
        "page_urls": page_urls,
        "listing_count": len(listings_by_id),
        "listings": list(listings_by_id.values()),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Crawl Mihmansho result pages")
    parser.add_argument("url", help="Mihmansho search-result URL")
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.8)
    args = parser.parse_args()

    result = crawl_mihmansho(
        args.url,
        max_pages=args.max_pages,
        delay_seconds=args.delay,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
