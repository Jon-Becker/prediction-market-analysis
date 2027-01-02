"""Indexer for Polymarket markets data."""

import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.common.indexer import Indexer
from src.indexers.polymarket.client import PolymarketClient

DATA_DIR = Path("data/polymarket/markets")
OFFSET_FILE = Path("data/polymarket/.backfill_offset")
CHUNK_SIZE = 10000


def _write_parquet_atomic(df: pd.DataFrame, chunk_path: Path) -> None:
    tmp_path = chunk_path.with_name(f".{chunk_path.name}.tmp")
    try:
        df.to_parquet(tmp_path)
        os.replace(tmp_path, chunk_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_offset_atomic(offset_file: Path, offset: int) -> None:
    tmp_path = offset_file.with_name(f".{offset_file.name}.tmp")
    try:
        tmp_path.write_text(str(offset))
        os.replace(tmp_path, offset_file)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


class PolymarketMarketsIndexer(Indexer):
    """Fetches and stores Polymarket markets data."""

    def __init__(self):
        super().__init__(
            name="polymarket_markets",
            description="Backfills Polymarket markets data to parquet files",
        )

    def run(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        OFFSET_FILE.parent.mkdir(parents=True, exist_ok=True)

        offset = 0
        if OFFSET_FILE.exists():
            try:
                parsed = int(OFFSET_FILE.read_text().strip())
                if parsed > 0:
                    offset = parsed
                    print(f"Resuming from offset: {offset}")
            except (ValueError, TypeError):
                offset = 0

        all_markets = []
        total = offset
        persisted_offset = offset
        current_offset = offset

        with PolymarketClient() as client:
            for markets, next_offset in client.iter_markets(offset=offset):
                if markets:
                    fetched_at = datetime.utcnow()
                    for market in markets:
                        record = asdict(market)
                        record["_fetched_at"] = fetched_at
                        all_markets.append(record)

                    total += len(markets)
                    print(f"Fetched {len(markets)} markets (total: {total})")

                    # Save in chunks
                    while len(all_markets) >= CHUNK_SIZE:
                        chunk = all_markets[:CHUNK_SIZE]
                        chunk_start = persisted_offset
                        chunk_end = chunk_start + CHUNK_SIZE
                        chunk_path = DATA_DIR / f"markets_{chunk_start}_{chunk_end}.parquet"
                        _write_parquet_atomic(pd.DataFrame(chunk), chunk_path)
                        all_markets = all_markets[CHUNK_SIZE:]
                        persisted_offset = chunk_end
                        _write_offset_atomic(OFFSET_FILE, persisted_offset)

                if next_offset > current_offset:
                    current_offset = next_offset
                else:
                    break

        # Save remaining markets
        if all_markets:
            chunk_start = persisted_offset
            chunk_path = DATA_DIR / f"markets_{chunk_start}_{chunk_start + len(all_markets)}.parquet"
            _write_parquet_atomic(pd.DataFrame(all_markets), chunk_path)

        if OFFSET_FILE.exists():
            OFFSET_FILE.unlink()

        print(f"\nBackfill complete: {total} markets fetched")
