import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Union

import duckdb
import pandas as pd


class ParquetStorage:
    CHUNK_SIZE = 10000

    def __init__(self, data_dir: Union[Path, str] = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._existing_tickers: set[str] | None = None

    def _get_market_chunks(self) -> list[Path]:
        """Get all market chunk files sorted by start index."""
        chunks = list(self.data_dir.glob("markets_*_*.parquet"))
        chunks.sort(key=lambda p: int(p.stem.split("_")[1]))
        return chunks

    def _chunk_path(self, start: int, end: int) -> Path:
        return self.data_dir / f"markets_{start}_{end}.parquet"

    def _write_parquet_atomic(self, df: pd.DataFrame, path: Path) -> None:
        tmp_path = path.with_name(f".{path.name}.tmp")
        df.to_parquet(tmp_path)
        os.replace(tmp_path, path)

    def _load_existing_tickers(self) -> set[str]:
        """Load all existing tickers for deduplication."""
        if self._existing_tickers is not None:
            return self._existing_tickers
        self._existing_tickers = set()
        chunks = self._get_market_chunks()
        if chunks:
            chunk_paths = [str(c) for c in chunks]
            con = duckdb.connect()
            try:
                result = con.execute("SELECT DISTINCT ticker FROM read_parquet(?)", [chunk_paths]).fetchall()
            finally:
                con.close()
            self._existing_tickers = {row[0] for row in result}
        return self._existing_tickers

    def append_markets(self, markets: list) -> int:
        fetched_at = datetime.utcnow()
        existing = self._load_existing_tickers()

        # Filter out duplicates
        records = []
        for market in markets:
            if market.ticker not in existing:
                record = asdict(market)
                record["_fetched_at"] = fetched_at
                records.append(record)
                existing.add(market.ticker)

        if not records:
            return len(existing)

        new_df = pd.DataFrame(records)
        chunks = self._get_market_chunks()

        if not chunks:
            combined = new_df
            start = 0
            prev_chunk: Path | None = None
        else:
            last_chunk = chunks[-1]
            last_df = pd.read_parquet(last_chunk)
            combined = pd.concat([last_df, new_df], ignore_index=True)
            start = int(last_chunk.stem.split("_")[1])
            prev_chunk = last_chunk

        written_paths: set[Path] = set()
        for offset in range(0, len(combined), self.CHUNK_SIZE):
            part = combined.iloc[offset : offset + self.CHUNK_SIZE]
            chunk_start = start + offset
            chunk_path = self._chunk_path(chunk_start, chunk_start + len(part))
            self._write_parquet_atomic(part, chunk_path)
            written_paths.add(chunk_path)

        if prev_chunk is not None and prev_chunk not in written_paths and prev_chunk.exists():
            prev_chunk.unlink()

        return len(existing)
