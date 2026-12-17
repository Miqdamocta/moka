import io
from email.message import Message
from unittest.mock import patch

import pytest

from moka.mcp import tool_webfetch
from moka.webresearch import fetch_page, research


def test_fetch_page_extracts_text_and_ignores_script(monkeypatch):
    headers = Message()
    headers["Content-Type"] = "text/html; charset=utf-8"

    class Response(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(
        "moka.webresearch.socket.getaddrinfo",
        lambda *_args: [(None, None, None, None, ("93.184.216.34", 0))],
    )
    monkeypatch.setattr(
        "moka.webresearch._open",
        lambda *_args, **_kwargs: type(
            "FakeResponse", (Response,), {"headers": headers}
        )(b"<title>Example</title><p>Hello page</p><script>ignore me</script>"),
    )
    result = fetch_page("https://example.com/")
    assert result["title"] == "Example"
    assert "Hello page" in result["text"]
    assert "ignore me" not in result["text"]


def test_fetch_page_blocks_private_addresses(monkeypatch):
    monkeypatch.setattr(
        "moka.webresearch.socket.getaddrinfo",
        lambda *_args: [(None, None, None, None, ("127.0.0.1", 0))],
    )
    with pytest.raises(ValueError, match="blocked"):
        fetch_page("http://localhost/")


def test_fetch_page_rejects_non_http_schemes():
    with pytest.raises(ValueError, match="Only public"):
        fetch_page("file:///etc/passwd")


def test_webfetch_saves_snapshot_to_local_rag(monkeypatch):
    monkeypatch.setattr(
        "moka.webresearch.fetch_page",
        lambda _url: {
            "url": "https://example.com/article",
            "title": "Article",
            "text": "Public article text.",
        },
    )
    saved = {}

    def fake_index(text, source):
        saved.update(text=text, source=source)
        return 1, "/local/knowledge.sqlite"

    monkeypatch.setattr("moka.rag.index_text", fake_index)
    result = tool_webfetch({"url": "https://example.com/article"})
    assert "saved 1 chunk" in result["content"][0]["text"]
    assert "https://example.com/article" in saved["source"]
    assert "Public article text." in saved["text"]


def test_live_price_query_returns_live_quote_or_no_result(monkeypatch):
    calls = []

    def fake_get(url):
        calls.append(url)
        if "coingecko.com/en/coins/bitcoin" in url:
            return '<meta name="description" content="Price of Bitcoin (BTC) today is $47,528.65 with a 24-hour trading volume">'
        return ""

    monkeypatch.setattr("moka.webresearch._get", fake_get)
    result = research("berapa harga bitcoin sekarang", save=False)

    assert result is not None
    assert "USD 47,528.65" in result["text"]
    assert "wikipedia.org" not in " ".join(calls)
    assert "news.google.com" not in " ".join(calls)


def test_live_price_does_not_fall_back_to_stale_headlines(monkeypatch):
    monkeypatch.setattr("moka.webresearch._get", lambda _url: "")
    result = research("berapa harga bitcoin sekarang", save=False)
    assert result is None


def test_get_caches_repeated_requests(monkeypatch):
    from moka import webresearch

    calls = []

    class Response(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def fake_urlopen(request, timeout=0):
        calls.append(request.full_url)
        return Response(b'{"ok": true}')

    monkeypatch.setattr("moka.webresearch.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(webresearch, "_GET_CACHE", {})
    monkeypatch.setattr(webresearch, "_GET_CACHE_TTL", 300.0)
    monkeypatch.setattr(webresearch, "_HOST_COOLDOWN", {})
    url = "https://id.wikipedia.org/w/api.php?action=query&list=search&srsearch=x"
    assert webresearch._get(url) == '{"ok": true}'
    assert webresearch._get(url) == '{"ok": true}'
    assert calls == [url]


def test_normal_fact_search_uses_wikipedia_not_news(monkeypatch):
    calls = []

    def fake_get(url):
        calls.append(url)
        if "generator=search" in url:
            return (
                '{"query":{"pages":{"1":{"index":1,"title":"Monumen Nasional",'
                '"extract":"Monumen Nasional adalah monumen setinggi 132 meter '
                '(433 kaki), terletak di Jakarta."}}}}'
            )
        return ""

    monkeypatch.setattr("moka.webresearch._get", fake_get)
    result = research("berapa tinggi monas", save=False)
    assert result is not None
    assert "132 meter" in result["text"]
    assert not any("news.google.com" in url for url in calls)
