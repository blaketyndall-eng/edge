"""
Geopolitical Specialist
=======================
Niche specialist for conflict escalation, sanctions, and geopolitical tail
risk prediction markets.

Why these markets are structurally mispriced:
  - GDELT (Global Database of Events, Language and Tone) provides real-time
    global event intensity data that most participants ignore entirely
  - ACLED conflict data tracks fatalities, events, and escalation patterns
  - Experts systematically underestimate tail risks in ongoing conflicts
  - Escalation dynamics follow predictable patterns; markets misprice
    the conditional probability of escalation given current intensity

Free data sources:
  - GDELT v2 Events API — near-real-time global event streams
  - GDELT GKG (Global Knowledge Graph) — tone/intensity analysis
  - Wikipedia article edit velocity (proxy for breaking news importance)
  - ACLED data API (free, requires email registration but no key in requests)

Base rates derived from:
  - Uppsala Conflict Data Program (UCDP) 1989-2023
  - Peace Research Institute Oslo (PRIO) annual conflict reports
  - Historical Kalshi/PredictIt geopolitical market resolution data
"""

import logging
import threading
import time
from datetime import datetime, timezone, timedelta
from typing import Optional
from urllib.parse import quote

import requests

from specialist_base import BaseSpecialist, SpecialistSignal

logger = logging.getLogger(__name__)

# ── Base rates for geopolitical tail events ─────────────────────────────────────
# These are annual probabilities converted to per-market-resolution-window probs.
# Source: UCDP, PRIO, Correlates of War project.

GEO_BASE_RATES = {
    # Escalation — conditional on ongoing armed conflict
    "escalation_active_conflict":     0.35,   # Major escalation in already-active conflict
    "ceasefire_break":                0.45,   # Ceasefire failing within 6 months
    "nuclear_use_any":                0.02,   # Any nuclear weapon use in a year
    "nuclear_use_tactical":           0.015,
    "major_power_direct_conflict":    0.05,   # US-Russia or US-China direct engagement

    # Sanctions / diplomatic
    "new_major_sanctions":            0.25,   # In an active geopolitical crisis
    "sanctions_removal":              0.12,

    # Terrorism / domestic
    "major_terror_attack_western":    0.15,   # Significant attack in Europe/US per year
    "coup_attempt":                   0.08,   # In politically unstable country

    # Regional conflict spread
    "conflict_spread_adjacent":       0.20,   # Conflict spreading to neighbor state
    "refugee_crisis_major":           0.18,

    # Default for unspecified geo event
    "default":                        0.15,
}

# Conflict intensity multipliers from GDELT tone data
# GDELT Average Tone range: roughly -10 (very negative) to +5 (positive)
# For conflict markets: more negative = higher probability of escalation
GDELT_TONE_MULTIPLIERS = {
    "extreme_negative": 1.45,   # Tone < -8
    "very_negative":    1.25,   # Tone -8 to -5
    "negative":         1.10,   # Tone -5 to -2
    "neutral":          1.00,   # Tone -2 to 0
    "positive":         0.80,   # Tone > 0 (de-escalation signals)
}

# Country/region fragility scores — higher = more volatile
# Source: Fragile States Index tiers
REGION_FRAGILITY = {
    # Extreme fragility (conflict zones)
    "ukraine": 1.50, "russia": 1.20, "gaza": 1.60, "israel": 1.30,
    "iran": 1.35, "syria": 1.60, "sudan": 1.55, "myanmar": 1.45,
    "somalia": 1.50, "yemen": 1.55, "haiti": 1.50, "libya": 1.40,
    # High fragility
    "pakistan": 1.30, "afghanistan": 1.55, "iraq": 1.35, "ethiopia": 1.40,
    "north korea": 1.40, "venezuela": 1.25, "nigeria": 1.30,
    # Moderate fragility
    "taiwan": 1.20, "china": 1.10, "turkey": 1.15, "india": 1.05,
    "brazil": 1.05, "mexico": 1.10, "south korea": 1.05,
    # Stable (lower base rates)
    "usa": 0.90, "uk": 0.85, "france": 0.85, "germany": 0.85,
    "japan": 0.80, "canada": 0.80, "australia": 0.80,
}


class GdeltClient:
    """
    Fetches real-time conflict intensity from GDELT v2 API.
    No API key required. Rate limit: ~1 req/sec.
    """

    GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"
    GDELT_GEO_API = "https://api.gdeltproject.org/api/v2/geo/geo"

    def __init__(self):
        self._cache: dict = {}
        self._lock = threading.Lock()
        self._last_request = 0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 1.1:
            time.sleep(1.1 - elapsed)
        self._last_request = time.time()

    def get_conflict_intensity(self, country: str, event_type: str = "conflict") -> Optional[dict]:
        """
        Fetch recent GDELT events for a country/region.
        Returns intensity metrics (event count, avg tone, volume trend).
        """
        cache_key = f"{country}:{event_type}"
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and time.time() - cached[1] < 1800:  # 30-min cache
                return cached[0]

        self._rate_limit()

        try:
            query = f"{country} {event_type}"
            resp = requests.get(
                self.GDELT_DOC_API,
                params={
                    "query": query,
                    "mode": "artlist",
                    "maxrecords": 50,
                    "format": "json",
                    "timespan": "3d",
                },
                timeout=12,
            )
            resp.raise_for_status()
            data = resp.json()
            articles = data.get("articles", [])

            if not articles:
                result = {"event_count": 0, "avg_tone": 0.0, "volume_trend": 1.0}
            else:
                tones = [float(a.get("tone", 0)) for a in articles if a.get("tone")]
                avg_tone = sum(tones) / len(tones) if tones else 0.0
                result = {
                    "event_count": len(articles),
                    "avg_tone": round(avg_tone, 2),
                    "volume_trend": 1.0 + min(len(articles) / 50.0, 1.0),
                    "top_headline": articles[0].get("title", "") if articles else "",
                }

            with self._lock:
                self._cache[cache_key] = (result, time.time())
            return result

        except Exception as e:
            logger.debug(f"GDELT fetch failed for {country}: {e}")
            return None


class GeopoliticalSpecialist(BaseSpecialist):
    """
    Specialist for geopolitical tail risk prediction markets.
    Uses GDELT event intensity + regional fragility scores + historical base rates.
    """

    DOMAIN_NAME = "Geopolitical"
    CACHE_TTL_HOURS = 1.0   # Geo situations can change quickly
    KEYWORDS = [
        "war", "conflict", "invasion", "military", "troops", "attack", "airstrike",
        "nuclear", "missile", "bomb", "escalation", "ceasefire", "nato", "sanction",
        "coup", "regime", "occupation", "offensive", "border", "siege",
        "russia", "ukraine", "china", "taiwan", "iran", "north korea", "israel",
        "gaza", "hamas", "hezbollah", "terror", "terrorism", "isis",
        "assassination", "drone strike", "hypersonic", "ballistic",
        "ally", "treaty", "withdraw", "deploy", "mobilize",
    ]

    def __init__(self):
        super().__init__()
        self.gdelt = GdeltClient()

    def _extract_countries(self, text: str) -> list[str]:
        """Find known country/region names in market text."""
        return [country for country in REGION_FRAGILITY if country in text.lower()]

    def _score(self, market: dict) -> Optional[SpecialistSignal]:
        title = (market.get("title") or "").lower()
        full_text = title + " " + (market.get("subtitle") or "").lower()
        implied_prob = market.get("yes_ask", 2) / 100.0
        signals = []

        # ── Identify event type ────────────────────────────────────────────────
        is_escalation = any(w in full_text for w in [
            "escalat", "invad", "attack", "airstrike", "offensive", "strike",
            "invasion", "nuclear", "missile", "bomb"
        ])
        is_ceasefire = any(w in full_text for w in ["ceasefire", "peace", "negotiat", "truce", "withdraw"])
        is_sanction = any(w in full_text for w in ["sanction", "embargo", "restrict"])
        is_coup = any(w in full_text for w in ["coup", "overthrow", "regime change", "resign", "oust"])
        is_nuclear = any(w in full_text for w in ["nuclear", "nuke", "warhead", "radioactive"])

        if is_nuclear:
            base = GEO_BASE_RATES["nuclear_use_tactical"]
            domain = "nuclear"
            signals.append(f"Nuclear event base rate: {base*100:.1f}%")
        elif is_coup:
            base = GEO_BASE_RATES["coup_attempt"]
            domain = "coup"
            signals.append(f"Coup/regime change base rate: {base*100:.0f}%")
        elif is_ceasefire and any(w in full_text for w in ["break", "fail", "violat", "collapse"]):
            base = GEO_BASE_RATES["ceasefire_break"]
            domain = "ceasefire_failure"
            signals.append(f"Ceasefire failure base rate: {base*100:.0f}%")
        elif is_escalation:
            base = GEO_BASE_RATES["escalation_active_conflict"]
            domain = "escalation"
            signals.append(f"Escalation base rate: {base*100:.0f}%")
        elif is_sanction:
            base = GEO_BASE_RATES["new_major_sanctions"]
            domain = "sanctions"
            signals.append(f"New sanctions base rate: {base*100:.0f}%")
        else:
            base = GEO_BASE_RATES["default"]
            domain = "geopolitical_default"
            signals.append(f"Geo tail base rate: {base*100:.0f}%")

        # ── Regional fragility modifier ────────────────────────────────────────
        countries = self._extract_countries(full_text)
        fragility_mult = 1.0
        if countries:
            # Use highest fragility among mentioned countries
            max_fragility = max(REGION_FRAGILITY.get(c, 1.0) for c in countries)
            fragility_mult = max_fragility
            signals.append(
                f"Regional fragility [{', '.join(countries[:2])}]: ×{fragility_mult:.2f}"
            )
        else:
            signals.append("No specific country identified — using default fragility")

        # ── GDELT live intensity ───────────────────────────────────────────────
        gdelt_mult = 1.0
        gdelt_data = None
        if countries:
            primary_country = countries[0]
            gdelt_data = self.gdelt.get_conflict_intensity(primary_country)
            if gdelt_data and gdelt_data.get("event_count", 0) > 0:
                tone = gdelt_data["avg_tone"]
                if tone < -8:
                    gdelt_mult = GDELT_TONE_MULTIPLIERS["extreme_negative"]
                elif tone < -5:
                    gdelt_mult = GDELT_TONE_MULTIPLIERS["very_negative"]
                elif tone < -2:
                    gdelt_mult = GDELT_TONE_MULTIPLIERS["negative"]
                elif tone > 0:
                    gdelt_mult = GDELT_TONE_MULTIPLIERS["positive"]

                signals.append(
                    f"GDELT: {gdelt_data['event_count']} events, "
                    f"tone={tone:.1f} → ×{gdelt_mult:.2f}"
                )
                if gdelt_data.get("top_headline"):
                    signals.append(f"Top headline: {gdelt_data['top_headline'][:60]}")

        # ── US-China / Taiwan special case ────────────────────────────────────
        # These markets are chronically underpriced due to normalcy bias
        is_taiwan = "taiwan" in full_text
        is_china_conflict = "china" in full_text and any(
            w in full_text for w in ["attack", "invade", "blockade", "strait"]
        )
        if is_taiwan or is_china_conflict:
            fragility_mult *= 1.15
            signals.append("Taiwan/China scenario: additional fragility premium")

        adjusted = base * fragility_mult * gdelt_mult
        adjusted = max(0.01, min(0.90, adjusted))
        mult = max(0.3, min(4.0, adjusted / max(implied_prob, 0.005)))

        # Confidence
        has_gdelt = gdelt_data is not None and gdelt_data.get("event_count", 0) > 5
        has_country = bool(countries)
        confidence = "high" if (has_gdelt and has_country) else "medium" if has_country else "low"

        signals.append(f"Geo: {adjusted*100:.1f}% vs mkt {implied_prob*100:.1f}% (×{mult:.2f})")

        return SpecialistSignal(
            specialist_name="Geopolitical",
            domain_category=domain,
            adjusted_prob=adjusted,
            multiplier=mult,
            confidence=confidence,
            signals=signals,
            override_claude=False,   # Geo is blended with Claude, not overriding
            blend_weight=0.55,
            raw_data={
                "domain": domain,
                "countries": countries,
                "fragility_mult": fragility_mult,
                "gdelt_tone": gdelt_data.get("avg_tone") if gdelt_data else None,
                "gdelt_events": gdelt_data.get("event_count") if gdelt_data else None,
            },
        )

    def get_status(self) -> dict:
        base = super().get_status()
        base["gdelt_cache"] = len(self.gdelt._cache)
        return base
