import json
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from dateutil.parser import isoparse


def _serialize_json_field(value) -> str:
    if value is None:
        return "[]"
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else "[]"
    return json.dumps(value)


def _parse_str(value) -> str:
    if value is None:
        return ""
    return str(value)


def _parse_time(val) -> Optional[datetime]:
    if isinstance(val, datetime):
        return val
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    if not stripped:
        return None
    try:
        return isoparse(stripped)
    except (ValueError, TypeError):
        return None


@dataclass
class Market:
    id: str
    condition_id: str
    question: str
    slug: str
    outcomes: str  # JSON string of outcomes
    outcome_prices: str  # JSON string of prices
    clob_token_ids: str  # JSON string of token IDs for each outcome
    volume: float
    liquidity: float
    active: bool
    closed: bool
    end_date: Optional[datetime]
    created_at: Optional[datetime]
    market_maker_address: Optional[str] = None  # FPMM address for legacy markets

    @classmethod
    def from_dict(cls, data: dict) -> "Market":
        return cls(
            id=_parse_str(data.get("id")),
            condition_id=_parse_str(data.get("conditionId")),
            question=_parse_str(data.get("question")),
            slug=_parse_str(data.get("slug")),
            outcomes=_serialize_json_field(data.get("outcomes")),
            outcome_prices=_serialize_json_field(data.get("outcomePrices")),
            clob_token_ids=_serialize_json_field(data.get("clobTokenIds")),
            volume=float(data.get("volume", 0) or 0),
            liquidity=float(data.get("liquidity", 0) or 0),
            active=bool(data.get("active", False)),
            closed=bool(data.get("closed", False)),
            end_date=_parse_time(data.get("endDate")),
            created_at=_parse_time(data.get("createdAt")),
            market_maker_address=data.get("marketMakerAddress"),
        )
