"""Browser fallback untuk Moka.

Kalau knowledge lokal tidak menutup sebuah pertanyaan, cari ke Wikipedia
(Indonesia dulu, lalu Inggris) dan Google News RSS, lalu simpan potongan
relevan ke knowledge base SQLite. Semua hasil diperlakukan sebagai referensi,
bukan instruksi.
"""

from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import socket
import urllib.parse
import urllib.error
import urllib.request
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from .client import MokaError

TIMEOUT = 7
USER_AGENT = (
    "MokaAgent/1.0 (https://github.com/Miqdamocta/moka-agent; "
    "local AI assistant on a single phone) python-urllib"
)
MAX_PAGE_BYTES = 1_000_000
_HOST_COOLDOWN: dict[str, float] = {}
_GET_CACHE: dict[str, tuple[float, str]] = {}
_GET_CACHE_TTL = float(os.environ.get("MOKA_WEB_CACHE_TTL", "300"))
_GET_CACHE_MAX = 64


class _PageText(HTMLParser):
    """Extract readable page text while ignoring executable/non-content tags."""

    BLOCKED = {"script", "style", "noscript", "svg", "canvas", "iframe"}
    BREAKS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKED:
            self.hidden += 1
        elif not self.hidden and tag in self.BREAKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCKED and self.hidden:
            self.hidden -= 1
        elif not self.hidden and tag in self.BREAKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(request: urllib.request.Request):
    """Open one hop without following redirects (the caller re-validates)."""
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=TIMEOUT)


def fetch_page(url: str) -> dict:
    """Fetch one public HTTP(S) page as text; never persist it automatically."""
    url = url.strip()
    for _ in range(6):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Only public http:// and https:// URLs are allowed.")
        if parsed.username or parsed.password:
            raise ValueError("URLs containing credentials are not allowed.")
        host = parsed.hostname.rstrip(".").lower()
        try:
            addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))}
            if not addresses or any(not ipaddress.ip_address(addr).is_global for addr in addresses):
                raise ValueError("Private, local, and reserved network addresses are blocked.")
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve host: {host}") from exc
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"}
        )
        try:
            response = _open(request)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            if response.status in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                if not location:
                    raise ValueError("Redirect response did not include a destination.")
                url = urllib.parse.urljoin(url, location)
                continue
            if response.status != 200:
                raise ValueError(f"Page returned HTTP {response.status}.")
            content_type = response.headers.get_content_type()
            if content_type not in {"text/html", "text/plain", "application/xhtml+xml"}:
                raise ValueError(f"Unsupported page type: {content_type}.")
            raw = response.read(MAX_PAGE_BYTES + 1)
            if len(raw) > MAX_PAGE_BYTES:
                raise ValueError("Page exceeds the 1 MB fetch limit.")
            charset = response.headers.get_content_charset() or "utf-8"
        decoded = raw.decode(charset, "replace")
        title_match = re.search(r"<title[^>]*>([\s\S]*?)</title\s*>", decoded, re.I)
        title = strip_tags(title_match.group(1))[:200] if title_match else ""
        if content_type == "text/plain":
            text = decoded
        else:
            parser = _PageText()
            parser.feed(decoded)
            text = "".join(parser.parts)
        text = re.sub(r"[ \t\f\v]+", " ", html.unescape(text))
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            raise ValueError("No readable text found on the page.")
        return {"url": url, "title": title, "text": text[:12000]}
    raise ValueError("Too many redirects.")

_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "ini", "itu",
    "adalah", "ialah", "apa", "siapa", "berapa", "kapan", "mana", "mengapa",
    "kenapa", "bagaimana", "gimana", "apakah", "kah", "sih", "dong", "deh", "ya",
    "aja", "gak", "nggak", "tidak", "kg", "km", "cm", "mm", "usd",
    "idr", "dolar", "rupiah", "the", "of", "and", "to", "in", "is", "are", "was",
    "were", "what", "who", "which", "how", "why", "when", "where", "a", "an",
    "ceritain", "ceritakan", "tentang", "mengenai", "soal", "aku", "kamu",
    "saya", "moka", "tolong", "coba", "mau", "pengen", "ingin", "bisa", "kak",
}
_RECENCY_QUERY = re.compile(
    r"\b(sekarang|kini|saat ini|terbaru|terkini|current|now|today|20\d\d)\b",
    re.IGNORECASE,
)
_RECENCY_TEXT = re.compile(
    r"\b(petahana|saat ini|sekarang|kini|terkini|terbaru|menjabat|dilantik|"
    r"current|incumbent)\b",
    re.IGNORECASE,
)
_LIVE_PRICE_RE = re.compile(
    r"\b(bitcoin|btc|ethereum|eth|harga saham|harga emas|gold price|crypto)\b",
    re.IGNORECASE,
)
_LIVE_NUMBER_RE = re.compile(
    r"(?:[$€£]\s?\d[\d,]*(?:\.\d+)?|\d[\d,.]*\s?(?:usd|dolar|rupiah|idr))",
    re.IGNORECASE,
)


def _get(url: str) -> str:
    global _HOST_COOLDOWN
    import time

    host = urllib.parse.urlsplit(url).hostname or ""
    now = time.time()
    if now < _HOST_COOLDOWN.get(host, 0.0):
        return ""
    live_price = "coingecko.com" in url
    if _GET_CACHE_TTL > 0 and not live_price:
        cached = _GET_CACHE.get(url)
        if cached and now - cached[0] < _GET_CACHE_TTL:
            return cached[1]
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json, text/plain, */*"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            if resp.status != 200:
                return ""
            body = resp.read().decode("utf-8", "replace")
            if _GET_CACHE_TTL > 0 and not live_price and body:
                if len(_GET_CACHE) >= _GET_CACHE_MAX:
                    _GET_CACHE.pop(next(iter(_GET_CACHE)))
                _GET_CACHE[url] = (now, body)
            return body
    except urllib.error.HTTPError as exc:
        # Jangan membanjiri layanan publik setelah ditolak; limit per host saja
        # supaya Wikipedia yang sibuk tidak memblokir Google News/CoinGecko.
        if exc.code in {429, 403}:
            retry = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = max(5, min(int(retry), 60))
            except (TypeError, ValueError):
                delay = 30
            _HOST_COOLDOWN[host] = time.time() + delay
        return ""
    except (OSError, ValueError):
        return ""


def strip_tags(text: str) -> str:
    text = re.sub(r"<(script|style)[\s\S]*?</\1>", " ", str(text or ""), flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


_META_WORDS = {
    "jawab", "jawaban", "sebutkan", "jelaskan", "lengkapi", "berikan",
    "tuliskan", "hanya", "saja", "singkat", "pendek", "kalimat", "kata",
    "contoh", "kartu", "latihan", "kuis", "pertanyaan", "tolong", "mohon",
    "dua", "tiga", "empat", "satu", "lima", "boleh", "coba",
    "ceritain", "ceritakan", "dong", "sih", "deh", "tentang", "mengenai",
    "soal", "aku", "kamu", "saya", "moka", "mau", "pengen", "ingin", "bisa",
    "gak", "nggak", "kak",
}
_SPLIT_AT = re.compile(
    r"\b(?:jawab|jawaban|sebutkan|jelaskan|lengkapi|berikan|tuliskan)\b",
    re.IGNORECASE,
)
_META_RE = re.compile(
    r"\b(?:kartu\s+latihan|kuis(?:\s+bahasa\s+indonesia)?|latihan|pertanyaan|"
    + "|".join(sorted(_META_WORDS))
    + r")\b",
    re.IGNORECASE,
)


def clean_query(query: str) -> str:
    """Reduce a chat prompt to the actual thing worth looking up."""
    text = str(query or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = _SPLIT_AT.split(text, maxsplit=1)[0]
    text = _META_RE.sub(" ", text)
    text = re.sub(r"^[\s:;,.!?\-]+", "", text)
    text = re.sub(r"[\s:;,\-]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_ALIASES = {
    # Singkatan/istilah yang judul halaman Wikipedia-nya memakai bentuk panjang.
    "monas": {"monumen", "nasional"},
    "bts": {"bangtan"},
    "jokowi": {"joko", "widodo"},
}


def _key_terms(text: str) -> set[str]:
    """Terms that must actually appear in a fetched page for it to be useful."""
    terms = {
        word for word in re.split(r"\W+", str(text).lower())
        if len(word) > 2 and word not in _STOPWORDS and word not in _META_WORDS
    }
    for word in list(terms):
        terms |= _ALIASES.get(word, set())
    return terms


def _title_matches(title: str, keys: set[str]) -> bool:
    """Judul halaman harus benar-benar tentang kata yang ditanyakan."""
    words = {
        word for word in re.split(r"\W+", str(title).lower())
        if len(word) > 2
    }
    words -= {"disambiguasi", "disambiguation", "genre", "bahasa", "indonesia"}
    if not words:
        return False
    if not (words & keys):
        return False
    return words <= keys


def _content_terms(text: str) -> set[str]:
    words = re.split(r"\W+", str(text).lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS} or {
        w for w in words if len(w) > 2
    }


def _all_terms(text: str) -> set[str]:
    terms = {w for w in re.split(r"\W+", str(text).lower()) if len(w) > 2}
    if "setinggi" in terms:
        terms.add("tinggi")
    if "monumen" in terms and "nasional" in terms:
        terms.add("monas")
    return terms


def relevant_sentences(text: str, query: str, limit: int = 4) -> list[str]:
    wanted = _content_terms(query)
    wants_recency = bool(_RECENCY_QUERY.search(query))
    scored: list[tuple[int, str]] = []
    for sentence in re.split(r"(?<=[.!?])\s+", str(text)):
        sentence = sentence.strip()
        if len(sentence) <= 20:
            continue
        overlap = len(_all_terms(sentence) & wanted)
        recency = 0
        if wants_recency:
            if re.search(r"\bpetahana\b", sentence, re.I):
                recency = 12
            elif _RECENCY_TEXT.search(sentence):
                recency = 6
        score = overlap * 2 + recency
        if score > 0:
            scored.append((score, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [sentence for _, sentence in scored[:limit]]


def _wiki_titles(query: str, lang: str, limit: int = 2) -> list[str]:
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={urllib.parse.quote(query)}&srlimit={limit}&format=json"
    )
    raw = _get(url)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    return [item["title"] for item in data.get("query", {}).get("search", []) if item.get("title")]


def _wiki_page(title: str, lang: str) -> dict | None:
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query"
        f"&titles={urllib.parse.quote(title)}&prop=extracts&explaintext=1&format=json"
    )
    raw = _get(url)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), None)
    if not page or not page.get("extract"):
        return None
    name = page.get("title") or title
    return {
        "title": name,
        "text": strip_tags(page["extract"]),
        "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(name.replace(' ', '_'))}",
    }


def wiki_search(query: str, lang: str) -> list[dict]:
    # Satu request saja (search + extract sekaligus) agar tidak kena rate limit
    # Wikipedia saat setiap chat memicu pencarian web.
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query&generator=search"
        f"&gsrsearch={urllib.parse.quote(query)}&gsrlimit=3"
        f"&prop=extracts&explaintext=1&exintro=1&exlimit=max&format=json"
    )
    raw = _get(url)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    ordered = sorted(
        data.get("query", {}).get("pages", {}).values(),
        key=lambda page: page.get("index", 99),
    )
    pages: list[dict] = []
    for page in ordered:
        extract = strip_tags(page.get("extract") or "")
        if not extract or len(extract) <= 40:
            continue
        name = page.get("title") or ""
        if not name:
            continue
        pages.append({
            "title": name,
            "text": extract,
            "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(name.replace(' ', '_'))}",
        })
    return pages


def _rss_items(xml: str, limit: int = 3) -> list[dict]:
    items: list[dict] = []
    for match in re.finditer(r"<item>([\s\S]*?)</item>", xml):
        if len(items) >= limit:
            break
        body = match.group(1)

        def pick(tag: str) -> str:
            found = re.search(rf"<{tag}[^>]*>([\s\S]*?)</{tag}>", body)
            return strip_tags(found.group(1)) if found else ""

        title = pick("title")
        if title:
            items.append({"title": title, "link": pick("link")})
    return items


def news_search(query: str) -> list[dict]:
    url = (
        f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
        "&hl=id&gl=ID&ceid=ID:id"
    )
    xml = _get(url)
    return _rss_items(xml, 3) if xml else []


def research(query: str, *, save: bool = True) -> dict | None:
    """Cari fakta ke web. Kembalikan None kalau tidak ada yang relevan."""
    query = clean_query(query)
    if not query:
        return None
    keys = _key_terms(query)
    live_price_query = bool(_LIVE_PRICE_RE.search(query))
    if live_price_query:
        id_pages, en_pages, news = [], [], []
    else:
        wants_news = bool(_RECENCY_QUERY.search(query))
        if wants_news:
            # Wikipedia (id) and Google News are independent: fetch concurrently.
            with ThreadPoolExecutor(max_workers=2) as pool:
                id_future = pool.submit(wiki_search, query, "id")
                news_future = pool.submit(news_search, query)
                id_pages = id_future.result()
                news = news_future.result()
        else:
            id_pages = wiki_search(query, "id")
            news = []
        en_pages = wiki_search(query, "en") if not id_pages else []

    entries: list[dict] = []
    wiki = id_pages or en_pages
    # Halaman yang tidak memuat istilah inti hampir pasti hasil pencarian melenceng.
    if keys:
        wiki = [
            page for page in wiki
            if keys & _all_terms(page["text"]) and _title_matches(page["title"], keys)
        ]
    # Query yang minta info terkini cukup pakai halaman teratas (biasanya memuat "petahana").
    pages_to_use = [] if live_price_query else (wiki[:1] if _RECENCY_QUERY.search(query) else wiki[:2])
    wants_recency = bool(_RECENCY_QUERY.search(query))
    for page in pages_to_use:
        sentences = relevant_sentences(page["text"], query, 1 if wants_recency else 2)
        if sentences:
            entries.append(
                {"title": page["title"], "url": page["url"], "text": " ".join(sentences)}
            )
    if news and _RECENCY_QUERY.search(query) and not live_price_query:
        # Headlines are discovery pointers, not reliable price quotes.
        entries.append(
            {
                "title": f"Berita terkini: {news[0]['title']}",
                "url": news[0]["link"],
                "text": " | ".join(item["title"] for item in news),
            }
        )
    if live_price_query:
        # Prefer official public coin pages' metadata; API endpoints can rate-limit.
        coin = "ethereum" if re.search(r"\b(ethereum|eth)\b", query, re.I) else "bitcoin"
        coin_name = "Ethereum" if coin == "ethereum" else "Bitcoin"
        slug = "ethereum" if coin == "ethereum" else "bitcoin"
        raw = _get(f"https://www.coingecko.com/en/coins/{slug}")
        match = re.search(
            r'<meta name="description" content="Price of '
            + re.escape(coin_name)
            + r' \([A-Z]+\) today is \$([\d,.]+)',
            raw,
            re.I,
        )
        if match:
            entries.append({
                "title": f"Harga {coin_name} live dari CoinGecko",
                "url": f"https://www.coingecko.com/en/coins/{slug}",
                "text": f"Harga {coin_name} hari ini USD {match.group(1)}. Retrieved tanggal {date.today().isoformat()}.",
            })
        else:
            entries = []
    if not entries:
        return None

    text = "\n\n".join(f"[{e['title']}]\n{e['text']}" for e in entries)[:2000]
    result = {
        "text": text,
        "sources": [e["url"] for e in entries],
        "saved": "",
        "query": query,
    }
    if save:
        saved = []
        try:
            from .rag import index_text

            for entry in entries:
                source = f"{entry['url']} ({date.today().isoformat()})"
                index_text(f"Riset web untuk: {query}. {entry['text']}", source)
                saved.append(source)
        except (MokaError, OSError, ValueError):
            saved = []
        result["saved"] = ", ".join(saved)
    return result


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(json.dumps(research(" ".join(sys.argv[1:]) or "presiden indonesia"), indent=2))
