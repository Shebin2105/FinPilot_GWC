from datetime import datetime, timezone
from unittest.mock import patch

from app.core.config import Settings
from app.core.llm import get_llm
from app.tools.contracts import TOOLS
from app.tools.market_data import Result


def test_bind_all():
    model = get_llm(
        Settings(
            _env_file=None, llm_model="mock", groq_api_key="mock", llm_provider="groq"
        )
    )
    assert len(model.bind_tools(TOOLS).kwargs["tools"]) == 7


def test_contract():
    tools = {tool.name: tool for tool in TOOLS}
    data = tools["financial_metric"].invoke(
        {"metric": "pe", "numerator": 20, "denominator": 2}
    )
    result = Result.model_validate(data)
    assert result.evidence[0].value == 10
    assert result.data[0]["evidence_id"] == result.evidence[0].evidence_id
    assert tools["market_data"].invoke({"ticker": "!"})["errors"]
    assert tools["dcf"].invoke({})["errors"]
    close = datetime(2025, 11, 10, 21, tzinfo=timezone.utc)
    with patch("app.tools.market_data.yf.Ticker") as asset, patch("app.tools.market_data.now", return_value=close):
        asset.return_value.info = {"regularMarketPrice": 20, "regularMarketTime": int(close.timestamp()),
                                   "currency": "USD", "exchange": "NMS"}
        with patch("app.tools.market_data.finnhub", return_value={}):
            assert (
                tools["market_data"].invoke({"ticker": "ABC"})["data"][0]["price"] == 20
            )
