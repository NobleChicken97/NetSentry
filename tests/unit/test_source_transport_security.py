"""Transport-security regressions for external source ingestion."""
from __future__ import annotations

import inspect

from sources import fetcher
from rag import backfill


def test_rss_fetcher_does_not_disable_tls_verification_globally() -> None:
    source = inspect.getsource(fetcher.fetch_all_sources)

    assert "ssl=False" not in source
    assert "aiohttp.TCPConnector(limit=20)" in source


def test_backfill_does_not_disable_tls_verification() -> None:
    source = inspect.getsource(backfill.run_backfill)

    assert "ssl=False" not in source
    assert "aiohttp.TCPConnector(limit=5)" in source
