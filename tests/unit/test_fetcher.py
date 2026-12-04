from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from config.sources import SourceConfig
from sources.fetcher import NewsItem, _build_item, _item_id, _parse_date


def _source(**kwargs) -> SourceConfig:
    defaults = {
        "key": "test",
        "name": "Test Source",
        "credibility": 0.5,
        "tier": 2,
        "languages": ["en"],
        "rss_url": "https://example.com/feed",
    }
    defaults.update(kwargs)
    return SourceConfig(**defaults)


def _entry(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


def test_item_id_is_deterministic_and_hex() -> None:
    a = _item_id("src", "https://example.com/a")
    b = _item_id("src", "https://example.com/a")
    c = _item_id("src", "https://example.com/b")
    assert a == b
    assert a != c
    assert len(a) == 16
    assert all(ch in "0123456789abcdef" for ch in a)


def test_parse_date_rfc2822() -> None:
    assert _parse_date("Sat, 01 Jan 2022 12:00:00 GMT") == datetime(
        2022, 1, 1, 12, 0, tzinfo=timezone.utc
    )


def test_parse_date_iso8601() -> None:
    assert _parse_date("2022-01-01T12:00:00Z") == datetime(
        2022, 1, 1, 12, 0, tzinfo=timezone.utc
    )


def test_parse_date_invalid_falls_back_to_now() -> None:
    before = datetime.now(timezone.utc)
    parsed = _parse_date("not a real date")
    after = datetime.now(timezone.utc)
    assert before <= parsed <= after


def test_build_item_full_entry_normalizes_language() -> None:
    src = _source()
    entry = _entry(
        title="A headline",
        link="https://example.com/story",
        summary="A summary",
        content=[{"value": "The full article body"}],
        published="Sat, 01 Jan 2022 12:00:00 GMT",
        language="en-US",
    )
    item = _build_item(entry, src)
    assert isinstance(item, NewsItem)
    assert item.title == "A headline"
    assert item.content == "The full article body"
    assert item.url == "https://example.com/story"
    assert item.source_key == "test"
    assert item.source_name == "Test Source"
    assert item.language == "en"
    assert item.id == _item_id("test", "https://example.com/story")
    assert item.rag_language_coverage in {"strong", "partial", "weak", "none"}


def test_build_item_missing_title_or_url_returns_none() -> None:
    src = _source()
    assert _build_item(_entry(title="", link="https://x.com"), src) is None
    assert _build_item(_entry(title="Title", link=""), src) is None


def test_build_item_content_falls_back_to_title() -> None:
    src = _source()
    item = _build_item(_entry(title="Just a title", link="https://x.com/story", summary=""), src)
    assert item is not None
    assert item.content == "Just a title"


def test_build_item_content_is_capped_to_2000_chars() -> None:
    src = _source()
    body = "x" * 5000
    item = _build_item(_entry(title="T", link="https://x.com/story", content=[{"value": body}]), src)
    assert item is not None
    assert len(item.content) == 2000


def test_build_item_falls_back_to_source_language() -> None:
    src = _source(languages=["hi"])
    item = _build_item(_entry(title="T", link="https://x.com/story", summary="s"), src)
    assert item is not None
    assert item.language == "hi"
