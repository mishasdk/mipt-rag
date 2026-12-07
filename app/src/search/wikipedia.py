"""Внешний источник: русская Википедия.

В Википедию уходит только поисковый запрос, текст локальных документов не передаётся.
Поиск — через REST API (как в notebooks/api/wikipedia.ipynb), затем одним запросом
к Action API подтягиваются вступления статей: короткого `excerpt` для ответа мало.
"""

import html
import logging
import re
import time
from collections.abc import Sequence
from urllib.parse import quote

import httpx

from .config import WikipediaSettings
from .contracts import ExternalFragment, WebSource

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class ExternalSourceError(RuntimeError):
    """Внешний источник недоступен или ответил ошибкой."""


def _strip_html(text: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub("", text)).split())


class WikipediaSearch:
    """Реализация контракта ExternalSearch для ru.wikipedia.org."""

    def __init__(self, settings: WikipediaSettings, client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._client = client or httpx.Client(
            timeout=settings.timeout, headers={"User-Agent": settings.user_agent}
        )

    def search(self, query: str, *, limit: int) -> Sequence[ExternalFragment]:
        pages = self._get(
            f"{self._settings.base_url}/w/rest.php/v1/search/page",
            {"q": query, "limit": limit},
        ).get("pages", [])
        if not pages:
            return []

        extracts = self._fetch_extracts([page["title"] for page in pages])

        fragments: list[ExternalFragment] = []
        for page in pages:
            title = page["title"]
            text = extracts.get(title) or _strip_html(page.get("excerpt") or "")
            if not text:
                continue
            url = f"{self._settings.base_url}/wiki/{quote(page['key'])}"
            fragments.append(
                ExternalFragment(
                    text=text[: self._settings.extract_chars],
                    source=WebSource(url=url, title=title),
                )
            )
        return fragments

    def _fetch_extracts(self, titles: list[str]) -> dict[str, str]:
        """Вступления статей. При сбое возвращает пустой словарь: хватит и excerpt."""
        try:
            data = self._get(
                f"{self._settings.base_url}/w/api.php",
                {
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "redirects": 1,
                    "titles": "|".join(titles),
                    "format": "json",
                    "formatversion": 2,
                },
            )
        except ExternalSourceError as exc:
            logger.warning("Wikipedia extracts unavailable, using excerpts: %s", exc)
            return {}

        query = data.get("query", {})
        # Если заголовок нормализован или был редиректом, сопоставляем с исходным.
        aliases: dict[str, str] = {}
        for item in query.get("normalized", []) + query.get("redirects", []):
            aliases[item["to"]] = aliases.get(item["from"], item["from"])
        result: dict[str, str] = {}
        for page in query.get("pages", []):
            extract = " ".join((page.get("extract") or "").split())
            if extract:
                result[aliases.get(page["title"], page["title"])] = extract
        return result

    def _get(self, url: str, params: dict) -> dict:
        attempts = self._settings.retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self._client.get(url, params=params)
                if response.status_code in _RETRYABLE_STATUS and attempt + 1 < attempts:
                    last_error = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}", request=response.request, response=response
                    )
                    time.sleep(0.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response.json()
            except (httpx.TransportError,) as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(0.5 * (attempt + 1))
            except (httpx.HTTPStatusError, ValueError) as exc:
                raise ExternalSourceError(f"Wikipedia request failed: {exc}") from exc
        raise ExternalSourceError(f"Wikipedia request failed: {last_error}") from last_error
