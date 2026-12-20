import pytest

from app.tools.calculator import calculate, discounted_cash_flow


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("growth", 21),
        ("return", 21),
        ("cagr", 10),
        ("profit_margin", 121),
        ("roe", 121),
        ("roa", 121),
        ("debt_to_equity", 1.21),
        ("current_ratio", 1.21),
        ("pe", 1.21),
        ("ev_multiple", 1.21),
    ],
)
def test_metrics(metric, expected):
    assert calculate(metric, 121, 100, 2) == pytest.approx(expected)


@pytest.mark.parametrize(
    "args",
    [
        ("pe", 2, 0),
        ("return", None, 1),
        ("cagr", 1, 2, 0),
        ("cagr", -1, 1, 2),
        ("roe", float("nan"), 2),
    ],
)
def test_invalid(args):
    with pytest.raises(ValueError):
        calculate(*args)


def test_dcf():
    assert discounted_cash_flow([10, 10], 0.1, 0) == pytest.approx(100)
    for flows, rate, growth in [([], 0.1, 0), ([1], 0.1, 0.1), ([-2], 0.1, 0)]:
        with pytest.raises(ValueError):
            discounted_cash_flow(flows, rate, growth)
