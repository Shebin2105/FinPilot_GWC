import pytest

from app.tools.technical_indicators import ema, macd, rsi, sma, volatility


def test_known_series():
    assert sma([1, 2, 3, 4], 3) == 3
    assert ema([1, 2, 3, 7], 3) == 4.5
    assert rsi([1, 3, 2], 2) == pytest.approx(200 / 3)
    assert macd(list(range(1, 41))) == pytest.approx((7, 7, 0))
    assert volatility([1, 2, 4], 2) == 0


def test_incomplete_history():
    assert sma([1, None, 2], 2) is None
    assert ema([1, 2, None, 4], 2) is None
    assert rsi([1, 2]) is None
    assert volatility([1, 0, 1], 2) is None
    assert macd([1]) == (None, None, None)
