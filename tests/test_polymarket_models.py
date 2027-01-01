"""Unit tests for Polymarket Market model parsing and serialization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.indexers.polymarket.models import Market


def test_json_fields_from_lists_serialize_to_valid_json():
    raw = {
        "id": "516710",
        "conditionId": "0xabc123",
        "question": "Will BTC close above $100k?",
        "slug": "will-btc-close-above-100k",
        "outcomes": ["Yes", "No"],
        "outcomePrices": ["0.65", "0.35"],
        "clobTokenIds": ["token_yes_1", "token_no_1"],
        "volume": "12345.67",
        "liquidity": 500.5,
        "active": True,
        "closed": False,
        "endDate": "2026-12-31T23:59:59Z",
        "createdAt": "2025-01-01T00:00:00Z",
        "marketMakerAddress": "0xfpmm",
    }

    market = Market.from_dict(raw)

    assert json.loads(market.outcomes) == ["Yes", "No"]
    assert json.loads(market.outcome_prices) == ["0.65", "0.35"]
    assert json.loads(market.clob_token_ids) == ["token_yes_1", "token_no_1"]
    assert market.volume == pytest.approx(12345.67)
    assert market.liquidity == pytest.approx(500.5)
    assert market.active is True
    assert market.closed is False
    assert market.market_maker_address == "0xfpmm"


def test_json_fields_from_tuples_and_numeric_prices_serialize_to_valid_json():
    raw = {
        "id": "1",
        "conditionId": "0x1",
        "outcomes": ("Yes", "No"),
        "outcomePrices": [1.0, 0.0],
        "clobTokenIds": ("tok_a", "tok_b"),
    }

    market = Market.from_dict(raw)

    assert json.loads(market.outcomes) == ["Yes", "No"]
    assert json.loads(market.outcome_prices) == [1.0, 0.0]
    assert json.loads(market.clob_token_ids) == ["tok_a", "tok_b"]


def test_json_fields_from_none_or_blank_string_default_to_empty_json_array():
    raw = {
        "id": "2",
        "conditionId": "0x2",
        "outcomes": None,
        "outcomePrices": "",
        "clobTokenIds": "   ",
    }

    market = Market.from_dict(raw)

    assert market.outcomes == "[]"
    assert market.outcome_prices == "[]"
    assert market.clob_token_ids == "[]"
    assert json.loads(market.outcomes) == []
    assert json.loads(market.outcome_prices) == []
    assert json.loads(market.clob_token_ids) == []


def test_json_fields_preserve_existing_json_strings():
    raw = {
        "id": "3",
        "conditionId": "0x3",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["0.25", "0.75"]',
        "clobTokenIds": '["123", "456"]',
    }

    market = Market.from_dict(raw)

    assert json.loads(market.outcomes) == ["Yes", "No"]
    assert json.loads(market.outcome_prices) == ["0.25", "0.75"]
    assert json.loads(market.clob_token_ids) == ["123", "456"]


@pytest.mark.parametrize(
    ("raw_ts", "expected"),
    [
        ("2025-01-15T10:20:30Z", datetime(2025, 1, 15, 10, 20, 30, tzinfo=timezone.utc)),
        ("2025-01-15T10:20:30z", datetime(2025, 1, 15, 10, 20, 30, tzinfo=timezone.utc)),
        ("2025-01-15T10:20:30.12Z", datetime(2025, 1, 15, 10, 20, 30, 120000, tzinfo=timezone.utc)),
        ("2025-01-15T10:20:30.123456789+00:00", datetime(2025, 1, 15, 10, 20, 30, 123456, tzinfo=timezone.utc)),
        ("2025-01-15T10:20:30+0000", datetime(2025, 1, 15, 10, 20, 30, tzinfo=timezone.utc)),
        ("  2025-01-15T10:20:30Z  ", datetime(2025, 1, 15, 10, 20, 30, tzinfo=timezone.utc)),
        ("2025-01-15", datetime(2025, 1, 15, 0, 0, 0)),
    ],
)
def test_parse_time_handles_valid_iso_variants(raw_ts: str, expected: datetime):
    market = Market.from_dict({"endDate": raw_ts, "createdAt": raw_ts})

    assert market.end_date == expected
    assert market.created_at == expected


def test_parse_time_accepts_datetime_instance_and_rejects_invalid_values():
    existing = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    market = Market.from_dict({"endDate": existing, "createdAt": "not-a-timestamp"})

    assert market.end_date == existing
    assert market.created_at is None

    for invalid in (None, "", "   ", 12345, "2025-99-99"):
        m = Market.from_dict({"endDate": invalid, "createdAt": invalid})
        assert m.end_date is None
        assert m.created_at is None


def test_explicit_none_metadata_defaults_cleanly():
    market = Market.from_dict(
        {
            "id": None,
            "conditionId": None,
            "question": None,
            "slug": None,
            "volume": None,
            "liquidity": None,
            "active": None,
            "closed": None,
        }
    )

    assert market.id == ""
    assert market.condition_id == ""
    assert market.question == ""
    assert market.slug == ""
    assert market.volume == 0.0
    assert market.liquidity == 0.0
    assert market.active is False
    assert market.closed is False

    numeric_id_market = Market.from_dict({"id": 0})
    assert numeric_id_market.id == "0"


def test_from_dict_roundtrips_through_parquet(tmp_path: Path):
    raw = {
        "id": "42",
        "conditionId": "0xdeadbeef",
        "question": "Test market?",
        "slug": "test-market",
        "outcomes": ["Yes", "No"],
        "outcomePrices": ["1", "0"],
        "clobTokenIds": ["tok1", "tok2"],
        "volume": "1000",
        "liquidity": "250",
        "active": False,
        "closed": True,
        "endDate": "2025-02-01T00:00:00.5Z",
        "createdAt": "2025-01-01T00:00:00.25Z",
    }

    market = Market.from_dict(raw)
    parquet_path = tmp_path / "markets.parquet"
    pd.DataFrame([market.__dict__]).to_parquet(parquet_path)
    loaded = pd.read_parquet(parquet_path).iloc[0]

    assert json.loads(loaded["outcomes"]) == ["Yes", "No"]
    assert json.loads(loaded["outcome_prices"]) == ["1", "0"]
    assert json.loads(loaded["clob_token_ids"]) == ["tok1", "tok2"]
