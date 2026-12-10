"""Regression tests for exact fixed-point dollar-to-cent conversion in Kalshi v2 models."""

from __future__ import annotations

import pytest

from src.indexers.kalshi.models import Market, Trade


@pytest.mark.parametrize("cents", list(range(1, 100)))
def test_trade_from_dict_preserves_all_cent_levels_and_zero_sum_complement(cents: int) -> None:
    complement = 100 - cents
    trade = Trade.from_dict(
        {
            "trade_id": f"t-{cents}",
            "ticker": "KXTEST-26",
            "count_fp": "10.00",
            "yes_price_dollars": f"{cents / 100:.4f}",
            "no_price_dollars": f"{complement / 100:.4f}",
            "taker_side": "yes",
            "created_time": "2026-06-01T12:00:00Z",
        }
    )
    assert trade.yes_price == cents
    assert trade.no_price == complement
    assert trade.yes_price + trade.no_price == 100


def test_market_from_dict_handles_ieee754_boundary_prices_and_empty_fields() -> None:
    market = Market.from_dict(
        {
            "ticker": "KXTEST-26",
            "event_ticker": "KXTEST",
            "status": "open",
            "yes_bid_dollars": "0.2900",
            "yes_ask_dollars": "0.5700",
            "no_bid_dollars": "0.4300",
            "no_ask_dollars": "0.7100",
            "last_price_dollars": "0.5800",
            "volume_fp": "100.00",
            "volume_24h_fp": "25.00",
            "open_interest_fp": "50.00",
        }
    )
    assert market.yes_bid == 29
    assert market.yes_ask == 57
    assert market.no_bid == 43
    assert market.no_ask == 71
    assert market.last_price == 58

    empty_market = Market.from_dict(
        {
            "ticker": "KXEMPTY-26",
            "event_ticker": "KXEMPTY",
            "status": "unopened",
            "yes_bid_dollars": None,
            "yes_ask_dollars": "",
            "last_price_dollars": "0.0000",
        }
    )
    assert empty_market.yes_bid is None
    assert empty_market.yes_ask is None
    assert empty_market.last_price == 0
