"""Unit tests for Kalshi market and trade model deserialization."""

from __future__ import annotations

import pytest

from src.indexers.kalshi.models import Market, Trade


def _make_trade_payload(yes_dollars: str | float | int | None, no_dollars: str | float | int | None) -> dict:
    return {
        "trade_id": "trade-1",
        "ticker": "INXD-24JAN01",
        "count_fp": "10.00",
        "yes_price_dollars": yes_dollars,
        "no_price_dollars": no_dollars,
        "taker_side": "yes",
        "created_time": "2024-06-01T12:00:00Z",
    }


def _make_market_payload(**overrides) -> dict:
    payload = {
        "ticker": "INXD-24JAN01",
        "event_ticker": "INXD-24JAN01",
        "status": "open",
        "yes_bid_dollars": "0.4800",
        "yes_ask_dollars": "0.5200",
        "no_bid_dollars": "0.4800",
        "no_ask_dollars": "0.5200",
        "last_price_dollars": "0.5000",
        "volume_fp": "100.00",
        "volume_24h_fp": "25.00",
        "open_interest_fp": "50.00",
        "result": "",
        "created_time": "2024-06-01T00:00:00Z",
        "open_time": "2024-06-01T01:00:00Z",
        "close_time": "2024-06-02T00:00:00Z",
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize("cents", range(1, 100))
def test_trade_dollars_to_cents_exact_for_all_price_pairs(cents: int):
    """Every binary price pair in 1..99c must convert without off-by-one float truncation."""
    yes_dollars = f"{cents / 100:.4f}"
    no_dollars = f"{(100 - cents) / 100:.4f}"

    trade = Trade.from_dict(_make_trade_payload(yes_dollars, no_dollars))

    assert trade.yes_price == cents
    assert trade.no_price == 100 - cents
    assert trade.yes_price + trade.no_price == 100


def test_trade_dollars_to_cents_ieee754_regression_values():
    """Explicit regression test for 0.29, 0.57, and 0.58 where int(float(x) * 100) truncates by -1c."""
    for dollars, expected in [("0.2900", 29), ("0.5700", 57), ("0.5800", 58)]:
        trade = Trade.from_dict(_make_trade_payload(dollars, f"{(100 - expected) / 100:.4f}"))
        assert trade.yes_price == expected
        assert trade.no_price == 100 - expected


def test_market_dollars_to_cents_ieee754_regression_values():
    """Market bid/ask/last dollar strings must not lose 1c on 0.29, 0.57, and 0.58."""
    market = Market.from_dict(
        _make_market_payload(
            yes_bid_dollars="0.2900",
            yes_ask_dollars="0.5700",
            no_bid_dollars="0.7100",
            no_ask_dollars="0.4300",
            last_price_dollars="0.5800",
        )
    )

    assert market.yes_bid == 29
    assert market.yes_ask == 57
    assert market.no_bid == 71
    assert market.no_ask == 43
    assert market.last_price == 58


@pytest.mark.parametrize(
    ("raw_val", "expected_market", "expected_trade"),
    [
        (None, None, 0),
        ("", None, 0),
        ("   ", None, 0),
        ("0.0000", 0, 0),
        (0, 0, 0),
        (0.0, 0, 0),
        (0.29, 29, 29),
        ("0.5650", 57, 57),
        ("0.0050", 1, 1),
        ("0.0040", 0, 0),
        ("1.0000", 100, 100),
    ],
)
def test_dollars_to_cents_boundary_and_subcent_values(raw_val, expected_market, expected_trade):
    """Check missing/empty vs numeric/string zero, sub-cent half-up rounding, and boundary 0/100."""
    market = Market.from_dict(_make_market_payload(yes_bid_dollars=raw_val, last_price_dollars=raw_val))
    trade = Trade.from_dict(_make_trade_payload(raw_val, "0.5000"))

    assert market.yes_bid == expected_market
    assert market.last_price == expected_market
    assert trade.yes_price == expected_trade
