"""Regression tests for PolymarketMarketsIndexer reliability and atomic writes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

import src.indexers.polymarket.markets as markets_mod
from src.indexers.polymarket.markets import PolymarketMarketsIndexer


@dataclass
class FakeMarket:
    id: str
    condition_id: str
    question: str
    slug: str
    outcomes: str = '["Yes", "No"]'
    outcome_prices: str = '["0.5", "0.5"]'
    clob_token_ids: str = '["1", "2"]'
    volume: float = 100.0
    liquidity: float = 50.0
    active: bool = True
    closed: bool = False
    end_date: datetime | None = None
    created_at: datetime | None = None
    market_maker_address: str | None = None


def _make_markets(ids: list[int]) -> list[FakeMarket]:
    return [
        FakeMarket(
            id=str(i),
            condition_id=f"0x{i:04x}",
            question=f"Question {i}?",
            slug=f"question-{i}",
        )
        for i in ids
    ]


class StubPolymarketClient:
    """Context-manager stub tracking close() calls and requested offsets."""

    def __init__(self, pages, *, fail_after: int | None = None, exc: BaseException | None = None):
        self._pages = pages
        self._fail_after = fail_after
        self._exc = exc
        self.requested_offsets: list[int] = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closed = True

    def iter_markets(self, limit: int = 500, offset: int = 0):
        self.requested_offsets.append(offset)
        total_steps = len(self._pages) + (1 if self._fail_after is not None else 0)
        for idx in range(total_steps):
            if self._fail_after is not None and idx == self._fail_after:
                raise self._exc if self._exc is not None else RuntimeError("boom")
            yield self._pages[idx]


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "markets"
    offset_file = tmp_path / ".backfill_offset"
    monkeypatch.setattr(markets_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(markets_mod, "OFFSET_FILE", offset_file)
    return data_dir, offset_file


def _read_all_saved_ids(data_dir: Path) -> list[str]:
    ids: list[str] = []
    for path in sorted(data_dir.glob("markets_*_*.parquet")):
        df = pd.read_parquet(path)
        ids.extend(df["id"].tolist())
    return ids


def test_client_closed_on_exception_and_keyboard_interrupt(isolated_env, monkeypatch: pytest.MonkeyPatch):
    _, _ = isolated_env

    for exc in (RuntimeError("network error"), KeyboardInterrupt()):
        client = StubPolymarketClient(pages=[], fail_after=0, exc=exc)
        monkeypatch.setattr(markets_mod, "PolymarketClient", lambda c=client: c)
        with pytest.raises(type(exc)):
            PolymarketMarketsIndexer().run()
        assert client.closed is True


def test_negative_offset_is_reset_to_zero(isolated_env, monkeypatch: pytest.MonkeyPatch):
    data_dir, offset_file = isolated_env
    offset_file.parent.mkdir(parents=True, exist_ok=True)
    offset_file.write_text("-50")

    client = StubPolymarketClient(pages=[(_make_markets([0, 1]), 2)])
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client)

    PolymarketMarketsIndexer().run()

    assert client.requested_offsets == [0]
    assert (data_dir / "markets_0_2.parquet").exists()
    assert not offset_file.exists()


def test_offset_tracks_persisted_chunks_across_interrupt_and_resume(isolated_env, monkeypatch: pytest.MonkeyPatch):
    data_dir, offset_file = isolated_env
    monkeypatch.setattr(markets_mod, "CHUNK_SIZE", 3)

    # Run 1: fetches 4 markets (2 + 2), persists markets 0..2, buffers market 3, then interrupts
    client1 = StubPolymarketClient(
        pages=[
            (_make_markets([0, 1]), 2),
            (_make_markets([2, 3]), 4),
        ],
        fail_after=2,
        exc=KeyboardInterrupt(),
    )
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client1)

    with pytest.raises(KeyboardInterrupt):
        PolymarketMarketsIndexer().run()

    assert client1.closed is True
    assert offset_file.exists()
    assert int(offset_file.read_text().strip()) == 3
    assert _read_all_saved_ids(data_dir) == ["0", "1", "2"]

    # Run 2: resumes at offset 3 and fetches markets 3 and 4 without losing market 3
    client2 = StubPolymarketClient(
        pages=[
            (_make_markets([3, 4]), 5),
            ([], -1),
        ]
    )
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client2)

    PolymarketMarketsIndexer().run()

    assert client2.requested_offsets == [3]
    assert _read_all_saved_ids(data_dir) == ["0", "1", "2", "3", "4"]
    assert not offset_file.exists()


def test_offset_not_advanced_before_first_chunk_is_persisted(isolated_env, monkeypatch: pytest.MonkeyPatch):
    data_dir, offset_file = isolated_env
    monkeypatch.setattr(markets_mod, "CHUNK_SIZE", 10)

    # Page 1 buffers 2 markets (< CHUNK_SIZE), then page 2 crashes before any write
    client1 = StubPolymarketClient(
        pages=[(_make_markets([0, 1]), 2)],
        fail_after=1,
        exc=RuntimeError("transient error"),
    )
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client1)

    with pytest.raises(RuntimeError, match="transient error"):
        PolymarketMarketsIndexer().run()

    assert not offset_file.exists()

    # Retry starts from 0 and persists all 3 markets cleanly
    client2 = StubPolymarketClient(pages=[(_make_markets([0, 1, 2]), 3)])
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client2)

    PolymarketMarketsIndexer().run()

    assert client2.requested_offsets == [0]
    assert _read_all_saved_ids(data_dir) == ["0", "1", "2"]
    assert not offset_file.exists()


def test_atomic_parquet_write_leaves_no_corrupt_file_or_tmp_on_failure(isolated_env, monkeypatch: pytest.MonkeyPatch):
    data_dir, offset_file = isolated_env
    monkeypatch.setattr(markets_mod, "CHUNK_SIZE", 2)

    original_to_parquet = pd.DataFrame.to_parquet

    def failing_to_parquet(self, path, *args, **kwargs):
        Path(path).write_bytes(b"corrupt partial parquet")
        raise OSError("disk full")

    client = StubPolymarketClient(pages=[(_make_markets([0, 1]), 2)])
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", failing_to_parquet)

    with pytest.raises(OSError, match="disk full"):
        PolymarketMarketsIndexer().run()

    monkeypatch.setattr(pd.DataFrame, "to_parquet", original_to_parquet)

    assert list(data_dir.glob("*.parquet")) == []
    assert list(data_dir.glob("*.tmp")) == []
    assert not offset_file.exists()


def test_stalled_next_offset_stops_instead_of_looping(isolated_env, monkeypatch: pytest.MonkeyPatch):
    data_dir, offset_file = isolated_env
    offset_file.parent.mkdir(parents=True, exist_ok=True)
    offset_file.write_text("10")

    def stalled_iter(limit: int = 500, offset: int = 0):
        yield (_make_markets([10]), 10)
        raise AssertionError("Indexer continued iterating despite non-advancing offset")

    class StalledClient(StubPolymarketClient):
        def iter_markets(self, limit: int = 500, offset: int = 0):
            self.requested_offsets.append(offset)
            return stalled_iter(limit=limit, offset=offset)

    client = StalledClient(pages=[])
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client)

    PolymarketMarketsIndexer().run()

    assert client.closed is True
    assert _read_all_saved_ids(data_dir) == ["10"]
    assert not offset_file.exists()


def test_normal_multi_chunk_and_empty_backfill(isolated_env, monkeypatch: pytest.MonkeyPatch):
    data_dir, offset_file = isolated_env
    monkeypatch.setattr(markets_mod, "CHUNK_SIZE", 3)

    client = StubPolymarketClient(
        pages=[
            (_make_markets([0, 1, 2, 3, 4]), 5),
            ([], -1),
        ]
    )
    monkeypatch.setattr(markets_mod, "PolymarketClient", lambda: client)

    PolymarketMarketsIndexer().run()

    assert client.closed is True
    assert (data_dir / "markets_0_3.parquet").exists()
    assert (data_dir / "markets_3_5.parquet").exists()
    assert _read_all_saved_ids(data_dir) == ["0", "1", "2", "3", "4"]
    assert not offset_file.exists()
