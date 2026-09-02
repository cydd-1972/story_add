from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def anchor_time_from_unit(unit: Any) -> str:
    metadata = getattr(unit, "metadata", {}) or {}
    raw = metadata.get("date_time") or metadata.get("start_time") or metadata.get("end_time")
    parsed = parse_date(raw)
    return parsed.isoformat() if parsed else "UNKNOWN"


def resolved_time_from_text(text: str, anchor_time: str) -> str:
    anchor = parse_date(anchor_time)
    if anchor is None:
        return "UNKNOWN"
    lowered = text.lower()
    if "day before yesterday" in lowered:
        return (anchor - timedelta(days=2)).isoformat()
    if "yesterday" in lowered:
        return (anchor - timedelta(days=1)).isoformat()
    if "tomorrow" in lowered:
        return (anchor + timedelta(days=1)).isoformat()
    if re.search(r"\btoday\b", lowered):
        return anchor.isoformat()
    match = re.search(r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", lowered)
    if match:
        return _previous_weekday(anchor, WEEKDAYS[match.group(1)]).isoformat()
    if "last week" in lowered:
        end = anchor - timedelta(days=anchor.weekday() + 1)
        start = end - timedelta(days=6)
        return f"{start.isoformat()}..{end.isoformat()}"
    if "next week" in lowered:
        start = anchor + timedelta(days=(7 - anchor.weekday()))
        end = start + timedelta(days=6)
        return f"{start.isoformat()}..{end.isoformat()}"
    if "next month" in lowered:
        year = anchor.year + (1 if anchor.month == 12 else 0)
        month = 1 if anchor.month == 12 else anchor.month + 1
        return f"{year:04d}-{month:02d}"
    if "last month" in lowered:
        year = anchor.year - (1 if anchor.month == 1 else 0)
        month = 12 if anchor.month == 1 else anchor.month - 1
        return f"{year:04d}-{month:02d}"
    return "UNKNOWN"


def parse_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() == "UNKNOWN":
        return None
    for candidate in (text, text[:10]):
        try:
            return datetime.fromisoformat(candidate).date()
        except ValueError:
            pass
    try:
        return parsedate_to_datetime(text).date()
    except (TypeError, ValueError):
        pass
    match = re.search(
        r"(\d{1,2})\s+"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r",?\s+(\d{4})",
        text,
        re.IGNORECASE,
    )
    if match:
        month = _month_number(match.group(2))
        return date(int(match.group(3)), month, int(match.group(1)))
    match = re.search(
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"\s+(\d{1,2}),?\s+(\d{4})",
        text,
        re.IGNORECASE,
    )
    if match:
        month = _month_number(match.group(1))
        return date(int(match.group(3)), month, int(match.group(2)))
    return None


def _previous_weekday(anchor: date, weekday: int) -> date:
    days = (anchor.weekday() - weekday) % 7
    if days == 0:
        days = 7
    return anchor - timedelta(days=days)


def _month_number(value: str) -> int:
    prefix = value.lower()[:3]
    return {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }[prefix]
