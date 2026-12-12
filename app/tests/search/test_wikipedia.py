from urllib.parse import quote

import httpx
import pytest

from src.search import ExternalSourceError, WikipediaSearch
from src.search.config import WikipediaSettings

SEARCH_RESPONSE = {
    "pages": [
        {
            "key": "Трудовой_кодекс",
            "title": "Трудовой кодекс",
            "excerpt": '<span class="searchmatch">Трудовой</span> кодекс&nbsp;— закон',
        },
        {"key": "Отпуск", "title": "Отпуск", "excerpt": "Отпуск — время отдыха"},
    ]
}
EXTRACTS_RESPONSE = {
    "query": {
        "redirects": [{"from": "Отпуск", "to": "Отпуск (право)"}],
        "pages": [
            {"title": "Трудовой кодекс", "extract": "Трудовой кодекс —\n кодифицированный закон."},
            {"title": "Отпуск (право)", "extract": "Отпуск — время отдыха работника."},
        ],
    }
}


def make(handler, retries=0):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return WikipediaSearch(WikipediaSettings(retries=retries), client=client)


def test_search_returns_extracts_with_urls():
    seen = []

    def handler(request):
        seen.append(request.url)
        if request.url.path.endswith("/search/page"):
            return httpx.Response(200, json=SEARCH_RESPONSE)
        return httpx.Response(200, json=EXTRACTS_RESPONSE)

    result = make(handler).search("отпуск", limit=2)

    assert seen[0].params["q"] == "отпуск"
    assert [f.text for f in result] == [
        "Трудовой кодекс — кодифицированный закон.",
        "Отпуск — время отдыха работника.",
    ]
    assert result[0].source.title == "Трудовой кодекс"
    assert result[0].source.url == "https://ru.wikipedia.org/wiki/" + quote("Трудовой_кодекс")


def test_falls_back_to_excerpt_when_extracts_fail():
    def handler(request):
        if request.url.path.endswith("/search/page"):
            return httpx.Response(200, json=SEARCH_RESPONSE)
        return httpx.Response(500)

    result = make(handler).search("отпуск", limit=2)
    assert result[0].text == "Трудовой кодекс — закон"


def test_empty_result():
    result = make(lambda r: httpx.Response(200, json={"pages": []})).search("zzz", limit=3)
    assert result == []


def test_retries_then_raises_on_outage():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("no network")

    with pytest.raises(ExternalSourceError):
        make(handler, retries=1).search("отпуск", limit=1)
    assert len(calls) == 2


def test_retries_on_429_then_succeeds():
    responses = iter([httpx.Response(429), httpx.Response(200, json={"pages": []})])
    assert make(lambda r: next(responses), retries=1).search("q", limit=1) == []


def test_short_intro_fetches_extended_extract():
    def handler(request):
        if request.url.path.endswith("/search/page"):
            return httpx.Response(
                200,
                json={"pages": [{"key": "OpenVPN", "title": "OpenVPN", "excerpt": "VPN"}]},
            )
        if "exintro" in request.url.params:
            return httpx.Response(
                200,
                json={"query": {"pages": [{"title": "OpenVPN", "extract": "Короткое вступление."}]}},
            )
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "title": "OpenVPN",
                            "extract": "Короткое вступление. Для шифрования используется библиотека OpenSSL.",
                        }
                    ]
                }
            },
        )

    result = make(handler).search("OpenVPN", limit=1)
    assert len(result) == 1
    assert "OpenSSL" in result[0].text
