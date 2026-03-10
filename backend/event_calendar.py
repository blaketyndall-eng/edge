"""
Event Calendar
Tracks known scheduled events (Fed meetings, elections, OPEC, etc.) and
provides a timing boost to markets that are likely to resolve around those dates.

Why this matters: a market about "Will Fed raise rates in March?" priced at 2¢
should be re-evaluated the week before the March FOMC meeting — the probability
of resolution and news catalyst are both elevated. Without a calendar, the bot
treats this market identically 60 days out vs 3 days out.
"""

import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Optional
import requests

logger = logging.getLogger(__name__)

# ── Static known event types ────────────────────────────────────────────────────
# These are recurring scheduled events we know will generate resolution triggers.
# Mapped by keyword patterns that appear in market titles.

KNOWN_EVENT_PATTERNS = {
    "fomc_meeting": {
        "keywords": ["fed", "fomc", "federal reserve", "rate hike", "interest rate", "basis points"],
        "typical_interval_days": 42,  # ~6 weeks between meetings
        "boost_window_days": 7,       # Boost markets in the 7 days before event
        "boost": 0.8,                 # Score boost when inside window
    },
    "cpi_release": {
        "keywords": ["cpi", "inflation", "price index", "consumer price"],
        "typical_interval_days": 30,
        "boost_window_days": 3,
        "boost": 0.6,
    },
    "jobs_report": {
        "keywords": ["nonfarm", "jobs report", "unemployment rate", "payrolls"],
        "typical_interval_days": 30,
        "boost_window_days": 3,
        "boost": 0.5,
    },
    "opec_meeting": {
        "keywords": ["opec", "oil production", "crude output", "barrel"],
        "typical_interval_days": 60,
        "boost_window_days": 7,
        "boost": 0.6,
    },
    "earnings_season": {
        "keywords": ["earnings", "revenue", "quarterly", "eps", "profit"],
        "typical_interval_days": 90,
        "boost_window_days": 14,
        "boost": 0.4,
    },
    "election_day": {
        "keywords": ["election", "vote", "ballot", "candidate", "primary"],
        "typical_interval_days": 365,
        "boost_window_days": 14,
        "boost": 1.0,
    },
    "debt_ceiling": {
        "keywords": ["debt ceiling", "debt limit", "treasury default", "x-date"],
        "typical_interval_days": None,  # Ad hoc
        "boost_window_days": 21,
        "boost": 1.2,
    },
    "supreme_court": {
        "keywords": ["supreme court", "scotus", "ruling", "decision", "opinion"],
        "typical_interval_days": None,
        "boost_window_days": 7,
        "boost": 0.7,
    },
}

# ── Live event fetcher (Economic Calendar API) ──────────────────────────────────
# Uses the free Nasdaq Data Link / Stooq calendar as primary, falls back to static.

ECONOMIC_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


class EventCalendar:
    """
    Provides timing context for prediction markets.
    Checks if a market title matches known event types and whether we're
    inside the boost window for an upcoming event.
    """

    def __init__(self):
        self._upcoming: list[dict] = []   # List of upcoming events from live feed
        self._last_fetch = 0
        self._fetch_interval = 3600 * 4   # Refresh every 4 hours
        self._fetch_live_events()

    def _fetch_live_events(self):
        """Fetch this week's economic calendar events."""
        try:
            resp = requests.get(ECONOMIC_CALENDAR_URL, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            # Filter to high-impact events only
            self._upcoming = [
                e for e in data
                if e.get("impact", "").lower() in ("high", "medium")
            ]
            self._last_fetch = time.time()
            logger.info(f"Event calendar: loaded {len(self._upcoming)} upcoming events")
        except Exception as e:
            logger.debug(f"Event calendar fetch failed (using static): {e}")
            self._upcoming = []

    def _maybe_refresh(self):
        if time.time() - self._last_fetch > self._fetch_interval:
            self._fetch_live_events()

    def get_timing_boost(self, market_title: str, days_to_resolution: Optional[int]) -> dict:
        """
        Returns a timing boost score and matched event name for a market.

        Logic:
        1. Match market title against known event keyword patterns
        2. Check if any live calendar events match in the next boost_window_days
        3. If inside the boost window → return a score boost

        Returns: {"boost": float, "event_name": str, "days_to_event": int|None}
        """
        self._maybe_refresh()
        title_lower = market_title.lower()

        best_boost = 0.0
        matched_event = None
        days_to_event = None

        # Match against static known patterns
        for event_type, cfg in KNOWN_EVENT_PATTERNS.items():
            if not any(kw in title_lower for kw in cfg["keywords"]):
                continue

            # Found a keyword match — now check if we're in the boost window
            window = cfg["boost_window_days"]

            # Check live calendar for this event type
            event_found_in_calendar = False
            for ev in self._upcoming:
                ev_title = (ev.get("title") or ev.get("event") or "").lower()
                ev_date_str = ev.get("date") or ev.get("dateUtc", "")
                if not any(kw in ev_title for kw in cfg["keywords"]):
                    continue
                try:
                    ev_date = datetime.fromisoformat(ev_date_str.replace("Z", "+00:00"))
                    days_away = (ev_date - datetime.now(timezone.utc)).days
                    if 0 <= days_away <= window:
                        boost = cfg["boost"] * (1.0 - days_away / window)  # Linear decay
                        if boost > best_boost:
                            best_boost = boost
                            matched_event = f"{event_type} in {days_away}d"
                            days_to_event = days_away
                        event_found_in_calendar = True
                except Exception:
                    pass

            # If not in live calendar but days_to_resolution is small, still apply partial boost
            if not event_found_in_calendar and days_to_resolution is not None:
                if days_to_resolution <= window:
                    # We're in the probable resolution window but no live event found
                    boost = cfg["boost"] * 0.4  # Partial boost — less confident
                    if boost > best_boost:
                        best_boost = boost
                        matched_event = f"{event_type} (inferred from resolution date)"
                        days_to_event = days_to_resolution

        return {
            "boost": round(best_boost, 3),
            "event_name": matched_event,
            "days_to_event": days_to_event,
        }

    def get_upcoming_summary(self, days_ahead: int = 14) -> list[dict]:
        """Return upcoming high-impact events for the next N days."""
        self._maybe_refresh()
        results = []
        cutoff = datetime.now(timezone.utc) + timedelta(days=days_ahead)
        for ev in self._upcoming:
            try:
                ev_date = datetime.fromisoformat(
                    (ev.get("date") or ev.get("dateUtc", "")).replace("Z", "+00:00")
                )
                if datetime.now(timezone.utc) <= ev_date <= cutoff:
                    results.append({
                        "event": ev.get("title") or ev.get("event"),
                        "date": ev_date.strftime("%Y-%m-%d"),
                        "impact": ev.get("impact", ""),
                        "days_away": (ev_date - datetime.now(timezone.utc)).days,
                    })
            except Exception:
                pass
        return sorted(results, key=lambda x: x["days_away"])
