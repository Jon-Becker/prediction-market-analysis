"""Offline regression tests for Polymarket blockchain log-range splitting."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.indexers.polymarket.blockchain import CTF_EXCHANGE, BlockchainTrade, PolygonClient
from src.indexers.polymarket.fpmm_trades import FPMM_BUY_TOPIC, FPMM_SELL_TOPIC, PolymarketLegacyTradesIndexer


def _make_polygon_client() -> PolygonClient:
    return PolygonClient(rpc_url="http://localhost:8545")


def _make_fake_trade(block_number: int) -> BlockchainTrade:
    return BlockchainTrade(
        block_number=block_number,
        transaction_hash="0xabc",
        log_index=0,
        order_hash="0xdef",
        maker="0x0000000000000000000000000000000000000001",
        taker="0x0000000000000000000000000000000000000002",
        maker_asset_id=0,
        taker_asset_id=1,
        maker_amount=500_000,
        taker_amount=1_000_000,
        fee=0,
    )


def test_polygon_fetch_chunk_single_block_too_large_does_not_recurse():
    """A single block raising 'too large' cannot be split further and must not recurse."""
    client = _make_polygon_client()
    calls: list[tuple[int, int]] = []

    def fake_get_trades(start: int, end: int, contract_address: str = CTF_EXCHANGE) -> list[BlockchainTrade]:
        calls.append((start, end))
        if end > start:
            raise ValueError("query returned more than 10000 results: response too large")
        if start == end == 100:
            raise ValueError("query returned more than 10000 results: response too large")
        return [_make_fake_trade(end)]

    client.get_trades = fake_get_trades  # type: ignore[method-assign]

    # Direct single-block call: must invoke get_trades once and return []
    single_trades, s_start, s_end = client._fetch_chunk(100, 100, CTF_EXCHANGE)
    assert single_trades == []
    assert (s_start, s_end) == (100, 100)
    assert calls == [(100, 100)]

    # Adjacent multi-block call: block 100 fails once, block 101 still returns its trade
    calls.clear()
    trades, start, end = client._fetch_chunk(100, 101, CTF_EXCHANGE)
    assert (start, end) == (100, 101)
    assert [t.block_number for t in trades] == [101]
    assert calls.count((100, 100)) == 1


def test_polygon_fetch_chunk_inverted_range_too_large_does_not_recurse():
    """An inverted block range (start > end) raising 'too large' must return empty instead of recursing."""
    client = _make_polygon_client()
    calls: list[tuple[int, int]] = []

    def fake_get_trades(start: int, end: int, contract_address: str = CTF_EXCHANGE) -> list[BlockchainTrade]:
        calls.append((start, end))
        raise ValueError("Log response size too large")

    client.get_trades = fake_get_trades  # type: ignore[method-assign]

    trades, start, end = client._fetch_chunk(105, 100, CTF_EXCHANGE)

    assert trades == []
    assert (start, end) == (105, 100)
    assert calls == [(105, 100)]


def test_polygon_fetch_chunk_multi_block_splits_and_preserves_order():
    """Multi-block 'too large' ranges must recursively bisect and return trades in block order."""
    client = _make_polygon_client()

    def fake_get_trades(start: int, end: int, contract_address: str = CTF_EXCHANGE) -> list[BlockchainTrade]:
        if end > start:
            raise ValueError("Range too large")
        return [_make_fake_trade(start)]

    client.get_trades = fake_get_trades  # type: ignore[method-assign]

    trades, start, end = client._fetch_chunk(100, 102, CTF_EXCHANGE)

    assert (start, end) == (100, 102)
    assert [t.block_number for t in trades] == [100, 101, 102]


def _make_fake_rpc_client(get_logs_fn) -> MagicMock:
    fake_client = MagicMock()
    fake_client.w3.eth.get_logs.side_effect = get_logs_fn
    return fake_client


def test_fpmm_fetch_logs_with_retry_single_block_too_large_raises_original_error():
    """Single-block 'too large' error in FPMM log fetch must re-raise original error, not RecursionError."""
    indexer = PolymarketLegacyTradesIndexer()
    calls: list[tuple[int, int]] = []

    def fake_get_logs(params: dict) -> list[dict]:
        calls.append((params["fromBlock"], params["toBlock"]))
        raise ValueError("query returned more than 10000 results: too large")

    fake_client = _make_fake_rpc_client(fake_get_logs)

    with pytest.raises(ValueError, match="too large"):
        indexer._fetch_logs_with_retry(fake_client, FPMM_BUY_TOPIC, 100, 100)

    assert calls == [(100, 100)]


def test_fpmm_fetch_logs_with_retry_splits_multi_block_range():
    """Multi-block 'too large' FPMM ranges must bisect and return combined logs in order."""
    indexer = PolymarketLegacyTradesIndexer()

    def fake_get_logs(params: dict) -> list[dict]:
        start, end = params["fromBlock"], params["toBlock"]
        if end > start:
            raise ValueError("Response too large")
        return [{"blockNumber": start}]

    fake_client = _make_fake_rpc_client(fake_get_logs)

    logs = indexer._fetch_logs_with_retry(fake_client, FPMM_BUY_TOPIC, 100, 102)

    assert [log["blockNumber"] for log in logs] == [100, 101, 102]


def test_fpmm_fetch_chunk_single_block_too_large_handles_gracefully():
    """FPMM _fetch_chunk must survive a single-block 'too large' error without RecursionError."""
    indexer = PolymarketLegacyTradesIndexer()

    def fake_get_logs(params: dict) -> list[dict]:
        start, end = params["fromBlock"], params["toBlock"]
        topic = params["topics"][0]
        if end > start:
            raise ValueError("Response too large")
        if start == end == 100 and topic == FPMM_SELL_TOPIC:
            raise ValueError("Response too large")
        if start == end == 101 and topic == FPMM_BUY_TOPIC:
            return [
                {
                    "blockNumber": 101,
                    "transactionHash": bytes.fromhex("ab" * 32),
                    "logIndex": 0,
                    "address": "0x0000000000000000000000000000000000000003",
                    "topics": [
                        bytes.fromhex(FPMM_BUY_TOPIC[2:]),
                        bytes.fromhex("00" * 12 + "11" * 20),
                        (0).to_bytes(32, "big"),
                    ],
                    "data": (1_000_000).to_bytes(32, "big")
                    + (20_000).to_bytes(32, "big")
                    + (2_000_000).to_bytes(32, "big"),
                }
            ]
        return []

    fake_client = _make_fake_rpc_client(fake_get_logs)

    trades, start, end = indexer._fetch_chunk(fake_client, 100, 101)

    assert (start, end) == (100, 101)
    assert len(trades) == 1
    assert trades[0].block_number == 101
    assert trades[0].is_buy is True
