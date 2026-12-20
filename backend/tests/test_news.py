from datetime import date
from unittest.mock import patch

from pydantic import SecretStr

from app.tools import news_search as news


def test_news(monkeypatch):
    monkeypatch.setattr(news.get_settings(), "finnhub_api_key", SecretStr("mock"))
    article = {
        "title": "Example",
        "canonicalUrl": {"url": "https://example.org/story"},
        "provider": {"displayName": "Publisher"},
        "pubDate": "2025-01-01T02:00:00Z",
    }
    with (
        patch.object(news.yf, "Ticker") as asset,
        patch.object(
            news,
            "finnhub",
            return_value=[
                {
                    "headline": "Duplicate",
                    "url": "https://example.org/story#part",
                    "datetime": 1735696800,
                },
                {
                    "headline": "New",
                    "url": "https://example.org/other",
                    "datetime": 1735696800,
                },
            ],
        ),
    ):
        asset.return_value.get_news.return_value = [
            {"content": article},
            {},
            dict(
                article, pubDate="2024-01-01T02:00:00Z", link="https://example.org/old"
            ),
        ]
        result = news.news_search("XYZ", date(2025, 1, 1), date(2025, 1, 1))
        assert [item["headline"] for item in result.data] == ["Example", "New"]
        assert result.evidence[0].source.name == "Publisher"
        assert result.unavailable_data
