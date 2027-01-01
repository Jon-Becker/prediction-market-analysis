"""Offline regression tests for ParquetStorage and Polymarket indexers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

import src.indexers.polymarket.blocks as blocks_mod
import src.indexers.polymarket.trades as trades_mod
from src.common.storage import ParquetStorage
from src.indexers.polymarket.blockchain import CTF_EXCHANGE, NEGRISK_CTF_EXCHANGE
from src.indexers.polymarket.blocks import PolymarketBlocksIndexer
from src.indexers.polymarket.trades import PolymarketTradesIndexer


@dataclass
class _FakeMarket:
    ticker: str


@dataclass
class _FakeTrade:
    block_number: int
    transaction_hash: str = "0xabc"
    log_index: int = 0
    order_hash: str = "0xdef"
    maker: str = "0x0000000000000000000000000000000000000001"
    taker: str = "0x0000000000000000000000000000000000000002"
    maker_asset_id: int = 0
    taker_asset_id: int = 1
    maker_amount: int = 500_000
    taker_amount: int = 1_000_000
    fee: int = 0


class TestParquetStorage:
    def test_load_existing_tickers_handles_single_quote_and_ignores_unmatched_files(self, tmp_path: Path):
        data_dir = tmp_path / "user's markets [1]"
        storage = ParquetStorage(data_dir=data_dir)
        storage.append_markets([_FakeMarket("T1"), _FakeMarket("T2")])

        # Unmatched parquet file should not break or be scanned by _load_existing_tickers
        pd.DataFrame({"other_col": [1]}).to_parquet(data_dir / "markets_backup.parquet")

        reloaded = ParquetStorage(data_dir=data_dir)
        assert reloaded._load_existing_tickers() == {"T1", "T2"}
        assert reloaded.append_markets([_FakeMarket("T2"), _FakeMarket("T3")]) == 3

    def test_initial_write_larger_than_chunk_size_splits_into_multiple_chunks(self, tmp_path: Path):
        storage = ParquetStorage(data_dir=tmp_path)
        storage.CHUNK_SIZE = 10

        markets = [_FakeMarket(f"M{i}") for i in range(25)]
        total = storage.append_markets(markets)

        assert total == 25
        chunks = storage._get_market_chunks()
        assert [(c.name, len(pd.read_parquet(c))) for c in chunks] == [
            ("markets_0_10.parquet", 10),
            ("markets_10_20.parquet", 10),
            ("markets_20_25.parquet", 5),
        ]

    def test_incremental_append_spanning_multiple_chunks_replaces_undersized_chunk(self, tmp_path: Path):
        storage = ParquetStorage(data_dir=tmp_path)
        storage.CHUNK_SIZE = 10

        storage.append_markets([_FakeMarket(f"M{i}") for i in range(4)])
        assert [c.name for c in storage._get_market_chunks()] == ["markets_0_4.parquet"]

        storage.append_markets([_FakeMarket(f"M{i}") for i in range(4, 24)])

        chunks = storage._get_market_chunks()
        assert [(c.name, len(pd.read_parquet(c))) for c in chunks] == [
            ("markets_0_10.parquet", 10),
            ("markets_10_20.parquet", 10),
            ("markets_20_24.parquet", 4),
        ]

        all_tickers = []
        for c in chunks:
            all_tickers.extend(pd.read_parquet(c)["ticker"].tolist())
        assert all_tickers == [f"M{i}" for i in range(24)]


class TestPolymarketBlocksIndexer:
    def test_interpolate_deduplicates_duplicate_blocks(self):
        indexer = PolymarketBlocksIndexer()
        records = indexer._interpolate_timestamps(
            [(100, 1000), (100, 1000), (200, 1200), (200, 1205)],
            start_block=100,
            end_block=201,
        )
        block_numbers = [r["block_number"] for r in records]
        assert block_numbers == list(range(100, 201))

    def test_low_latest_block_clamps_start_block_to_zero(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        blocks_dir = tmp_path / "blocks"
        monkeypatch.setattr(blocks_mod, "BLOCKS_DIR", blocks_dir)
        monkeypatch.setattr(blocks_mod, "SAMPLE_INTERVAL", 25)

        requested_blocks: list[int] = []

        class _FakeClient:
            def get_block_number(self) -> int:
                return 50

            def get_block_timestamp(self, block_number: int) -> int:
                assert block_number >= 0, f"Requested negative block number: {block_number}"
                requested_blocks.append(block_number)
                return 1_700_000_000 + block_number * 2

        with patch.object(blocks_mod, "PolygonClient", return_value=_FakeClient()):
            indexer = PolymarketBlocksIndexer()
            indexer.run()

        assert sorted(requested_blocks) == [0, 25, 50]
        output_file = blocks_dir / "blocks_0_51.parquet"
        assert output_file.exists()
        df = pd.read_parquet(output_file)
        assert df["block_number"].tolist() == list(range(0, 51))

    def test_partial_sample_failure_skips_saving_incomplete_bucket(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        blocks_dir = tmp_path / "blocks"
        monkeypatch.setattr(blocks_mod, "BLOCKS_DIR", blocks_dir)
        monkeypatch.setattr(blocks_mod, "SAMPLE_INTERVAL", 25)

        class _FlakyClient:
            def get_block_number(self) -> int:
                return 50

            def get_block_timestamp(self, block_number: int) -> int:
                if block_number == 25:
                    raise RuntimeError("temporary RPC timeout")
                return 1_700_000_000 + block_number * 2

        with patch.object(blocks_mod, "PolygonClient", return_value=_FlakyClient()):
            indexer = PolymarketBlocksIndexer()
            indexer.run()

        # Must not write an incomplete bucket file that would cause resume to skip missing blocks
        assert list(blocks_dir.glob("blocks_*.parquet")) == []
        assert indexer._get_last_indexed_block() == 0

        # Retry once RPC recovers: bucket should now complete and persist cleanly
        class _HealthyClient:
            def get_block_number(self) -> int:
                return 50

            def get_block_timestamp(self, block_number: int) -> int:
                return 1_700_000_000 + block_number * 2

        with patch.object(blocks_mod, "PolygonClient", return_value=_HealthyClient()):
            indexer.run()

        assert (blocks_dir / "blocks_0_51.parquet").exists()
        assert indexer._get_last_indexed_block() == 51
        df = pd.read_parquet(blocks_dir / "blocks_0_51.parquet")
        assert df["block_number"].tolist() == list(range(0, 51))


class TestPolymarketTradesIndexerSplit:
    def test_trades_indexer_bisects_too_large_range_in_order(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        data_dir = tmp_path / "trades"
        cursor_file = tmp_path / ".backfill_block_cursor"
        monkeypatch.setattr(trades_mod, "DATA_DIR", data_dir)
        monkeypatch.setattr(trades_mod, "CURSOR_FILE", cursor_file)

        class _RangeLimitedClient:
            def get_block_number(self) -> int:
                return 105

            def get_trades(self, from_block: int, to_block: int, contract_address: str) -> list[_FakeTrade]:
                if to_block - from_block >= 3:
                    raise ValueError("query returned more than 10000 results: response too large")
                if contract_address == CTF_EXCHANGE:
                    return [_FakeTrade(block_number=b) for b in range(from_block, to_block + 1)]
                return []

        with patch.object(trades_mod, "PolygonClient", return_value=_RangeLimitedClient()):
            indexer = PolymarketTradesIndexer(from_block=100, to_block=105, chunk_size=6)
            indexer.run()

        parquet_files = list(data_dir.glob("trades_*.parquet"))
        assert len(parquet_files) == 1
        df = pd.read_parquet(parquet_files[0])
        assert df["block_number"].tolist() == [100, 101, 102, 103, 104, 105]

    def test_trades_indexer_single_block_too_large_raises_original_error(self):
        indexer = PolymarketTradesIndexer()
        calls: list[tuple[int, int, str]] = []

        class _SingleBlockErrorClient:
            def get_trades(self, from_block: int, to_block: int, contract_address: str) -> list:
                calls.append((from_block, to_block, contract_address))
                raise ValueError("Log response size too large")

        with pytest.raises(ValueError, match="too large"):
            indexer._get_trades_with_split(_SingleBlockErrorClient(), 100, 100, NEGRISK_CTF_EXCHANGE)

        assert calls == [(100, 100, NEGRISK_CTF_EXCHANGE)]
