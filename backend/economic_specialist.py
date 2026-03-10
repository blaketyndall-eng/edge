"""
Economic Data Specialist
========================
Niche specialist for macroeconomic prediction markets (Fed rates, CPI, jobs,
GDP, recession, debt ceiling). Uses FRED API + BLS data.

Why these markets are mispriced:
  - Participants anchor on narrative and recent news, not econometric models
  - Consensus forecasts (Bloomberg survey) are public and predictive
  - Fed dot-plot and forward guidance are systematically underweighted
  - Mean reversion in econ data is strong but crowd ignores it
  - Tail-risk markets (recession by Q3, CPI above X%) use wrong base rates

Free data sources:
  - FRED API (St. Louis Fed) — no key needed for basic series
  - BLS public data API — inflation, jobs, unemployment
  - Fed meeting calendar — fixed, published 1 year in advance
"""

import logging
import threading
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests

from specialist_base import BaseSpecialist, SpecialistSignal

logger = logging.getLogger(__name__)

# ── Base rates for economic tail events ────────────────────────────────────────
# These are P(event happens) given the market's question structure.
# Derived from FRED historical data 1990-2024.

ECON_BASE_RATES = {
    # Fed rate decisions — conditional on being at decision meeting
    "fed_hike_when_above_neutral":  0.25,   # Fed hiking when FFR already above 4%
    "fed_hike_when_below_neutral":  0.55,   # Fed hiking when FFR below 3%
    "fed_cut_when_above_neutral":   0.55,
    "fed_cut_when_below_neutral":   0.25,
    "fed_hold":                     0.65,   # Fed holds is most common outcome

    # CPI tail events — P(CPI misses consensus by +/- 0.3%)
    "cpi_surprise_high":            0.22,
    "cpi_surprise_low":             0.20,
    "cpi_in_line":                  0.58,

    # Jobs report tails — P(NFP misses consensus by >50k)
    "jobs_miss_large":              0.18,
    "jobs_beat_large":              0.19,

    # Recession — historically 1 recession per 8 years = ~12%/yr, ~3%/quarter
    "recession_next_quarter":       0.08,
    "recession_next_6_months":      0.14,
    "recession_next_12_months":     0.22,

    # Debt ceiling / default — conditional on being within 3 months of X-date
    "debt_default_x_date":          0.04,   # Very rare but not impossible
    "debt_ceiling_resolved":        0.92,

    # Oil/commodity shocks
    "oil_spike_20pct":              0.12,
    "oil_crash_20pct":              0.10,
}

# FRED series for context enrichment
FRED_SERIES = {
    "fed_funds_rate": "FEDFUNDS",
    "cpi_yoy": "CPIAUCSL",
    "unemployment": "UNRATE",
    "gdp_growth": "A191RL1Q225SBEA",
    "10yr_yield": "DGS10",
    "yield_curve": "T10Y2Y",  # 10Y-2Y spread (negative = inverted)
    "credit_spreads": "BAMLH0A0HYM2",
}

FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_BASE = "https://api.stlouisfed.org/fred/series/observations"


class FredClient:
    """Fetches FRED data without an API key via the public CSV endpoint."""

    def __init__(self):
        self._cache: dict = {}
        self._lock = threading.Lock()

    def get_latest(self, series_id: str) -> Optional[float]:
        """Return the most recent value for a FRED series."""
        with self._lock:
            cached = self._cache.get(series_id)
            if cached and time.time() - cached[1] < 3600 * 6:
                return cached[0]

        try:
            resp = requests.get(
                FRED_BASE,
                params={"id": series_id},
                timeout=10,
            )
            resp.raise_for_status()
            lines = [l.strip() for l in resp.text.strip().split("\n") if l.strip()]
            # Last non-empty line: "DATE,VALUE"
            for line in reversed(lines[1:]):  # Skip header
                parts = line.split(",")
                if len(parts) == 2 and parts[1] != ".":
                    try:
                        value = float(parts[1])
                        with self._lock:
                            self._cache[series_id] = (value, time.time())
                        return value
                    except ValueError:
                        continue
        except Exception as e:
            logger.debug(f"FRED fetch failed for {series_id}: {e}")

        return None

    def get_context(self) -> dict:
        """Fetch key macro context indicators."""
        return {
            k: self.get_latest(v)
            for k, v in FRED_SERIES.items()
        }


# ── FOMC Meeting Calendar ───────────────────────────────────────────────────────
# Published by the Fed 1 year in advance. We hardcode 2025-2026.
# Source: federalreserve.gov/monetarypolicy/fomccalendars.htm

FOMC_2025_2026 = [
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]

# BLS release calendar — first Friday of each month for jobs, ~2 weeks in for CPI
BLS_RELEASE_TYPES = {
    "jobs": "first_friday",   # NFP typically released first Friday of month
    "cpi": "mid_month_wed",   # CPI typically 2nd or 3rd Wednesday
    "pce": "end_of_month",
}


class EconomicSpecialist(BaseSpecialist):
    """
    Specialist for macroeconomic prediction markets.
    Grounds probability estimates in FRED data and historical base rates
    rather than news narrative.
    """

    DOMAIN_NAME = "Economic"
    CACHE_TTL_HOURS = 2.0   # Macro data moves faster than FDA
    KEYWORDS = [
        "fed", "fomc", "federal reserve", "rate hike", "rate cut", "interest rate",
        "basis points", "bps", "cpi", "inflation", "price index", "consumer price",
        "nonfarm", "jobs report", "unemployment", "payrolls", "gdp", "recession",
        "debt ceiling", "debt limit", "treasury default", "x-date", "deficit",
        "oil price", "crude", "opec", "yield curve", "inverted", "10-year",
        "tariff", "trade war", "bank failure", "fdic", "stagflation",
    ]

    def __init__(self):
        super().__init__()
        self.fred = FredClient()
        self._macro_context: dict = {}
        self._context_fetched = 0
        # Background context fetch
        threading.Thread(target=self._refresh_context, daemon=True).start()

    def _refresh_context(self):
        """Fetch and cache macro context."""
        try:
            self._macro_context = self.fred.get_context()
            self._context_fetched = time.time()
            logger.info(
                f"Economic: macro context loaded — "
                f"FFR={self._macro_context.get('fed_funds_rate')}, "
                f"unemployment={self._macro_context.get('unemployment')}, "
                f"yield_curve={self._macro_context.get('yield_curve')}"
            )
        except Exception as e:
            logger.debug(f"Macro context fetch failed: {e}")

    def _maybe_refresh(self):
        if time.time() - self._context_fetched > 3600 * 4:
            threading.Thread(target=self._refresh_context, daemon=True).start()

    def _days_to_fomc(self) -> Optional[int]:
        """Return days to the next FOMC meeting."""
        now = datetime.now(timezone.utc).date()
        for date_str in FOMC_2025_2026:
            meeting = datetime.fromisoformat(date_str).date()
            if meeting >= now:
                return (meeting - now).days
        return None

    def _score(self, market: dict) -> Optional[SpecialistSignal]:
        self._maybe_refresh()

        title = (market.get("title") or "").lower()
        full_text = title + " " + (market.get("subtitle") or "").lower()
        implied_prob = market.get("yes_ask", 2) / 100.0
        ctx = self._macro_context
        signals = []

        # ── Identify the question type ──────────────────────────────────────────
        is_fed = any(w in full_text for w in ["fed", "fomc", "federal reserve", "interest rate", "basis points", "bps"])
        is_cpi = any(w in full_text for w in ["cpi", "inflation", "price index", "consumer price"])
        is_jobs = any(w in full_text for w in ["nonfarm", "payroll", "jobs", "unemployment"])
        is_recession = any(w in full_text for w in ["recession", "contraction", "gdp", "negative growth"])
        is_debt = any(w in full_text for w in ["debt ceiling", "debt limit", "x-date", "default", "treasury"])
        is_oil = any(w in full_text for w in ["oil", "crude", "opec", "barrel"])

        if not any([is_fed, is_cpi, is_jobs, is_recession, is_debt, is_oil]):
            return None  # Not an economic market we can model

        # ── Fed rate decision markets ───────────────────────────────────────────
        if is_fed:
            ffr = ctx.get("fed_funds_rate") or 5.33  # Fallback to recent
            days_to_fomc = self._days_to_fomc()

            # Determine direction of question
            is_hike = any(w in full_text for w in ["hike", "raise", "increase", "higher"])
            is_cut = any(w in full_text for w in ["cut", "lower", "decrease", "reduce"])
            is_hold = any(w in full_text for w in ["hold", "pause", "unchanged", "same"])

            # Use FRED FFR + inverted yield curve as context
            yield_curve = ctx.get("yield_curve") or 0.0
            inverted = yield_curve < -0.20

            if is_hike:
                base = ECON_BASE_RATES["fed_hike_when_above_neutral" if ffr > 3.5 else "fed_hike_when_below_neutral"]
                if inverted:
                    base *= 0.70   # Inverted yield curve means Fed likely done hiking
                    signals.append(f"Yield curve inverted ({yield_curve:.2f}%): hike less likely")
                domain = "fed_hike"
            elif is_cut:
                base = ECON_BASE_RATES["fed_cut_when_above_neutral" if ffr > 3.5 else "fed_cut_when_below_neutral"]
                unemp = ctx.get("unemployment") or 4.0
                if unemp > 4.5:
                    base *= 1.20   # Rising unemployment increases cut probability
                    signals.append(f"Unemployment elevated ({unemp}%): cut more likely")
                domain = "fed_cut"
            else:
                base = ECON_BASE_RATES["fed_hold"]
                domain = "fed_hold"

            signals.append(f"FFR = {ffr:.2f}%, base rate [{domain}]: {base*100:.0f}%")

            if days_to_fomc is not None:
                if days_to_fomc <= 3:
                    signals.append(f"FOMC meeting in {days_to_fomc} days — imminent")
                elif days_to_fomc <= 14:
                    signals.append(f"FOMC meeting in {days_to_fomc} days")

            adjusted = base
            confidence = "high" if ctx.get("fed_funds_rate") else "medium"

        # ── CPI / inflation markets ──────────────────────────────────────────────
        elif is_cpi:
            # Determine if question is about surprise (beating/missing consensus)
            is_high = any(w in full_text for w in ["above", "exceed", "higher", "over", "beat"])
            is_low = any(w in full_text for w in ["below", "under", "lower", "miss"])

            cpi_current = ctx.get("cpi_yoy")
            signals.append(
                f"Current CPI YoY: {cpi_current:.1f}%" if cpi_current else "CPI data unavailable"
            )

            if is_high:
                base = ECON_BASE_RATES["cpi_surprise_high"]
                domain = "cpi_surprise_high"
            elif is_low:
                base = ECON_BASE_RATES["cpi_surprise_low"]
                domain = "cpi_surprise_low"
            else:
                base = ECON_BASE_RATES["cpi_in_line"]
                domain = "cpi_in_line"

            signals.append(f"Base rate [{domain}]: {base*100:.0f}%")
            adjusted = base
            confidence = "medium"

        # ── Jobs report markets ──────────────────────────────────────────────────
        elif is_jobs:
            unemp = ctx.get("unemployment") or 4.0
            is_miss = any(w in full_text for w in ["miss", "below", "under", "fewer", "less"])
            is_beat = any(w in full_text for w in ["beat", "above", "over", "exceed", "more"])

            if is_miss:
                base = ECON_BASE_RATES["jobs_miss_large"]
                domain = "jobs_miss"
            elif is_beat:
                base = ECON_BASE_RATES["jobs_beat_large"]
                domain = "jobs_beat"
            else:
                base = 0.50
                domain = "jobs_unknown"

            signals.append(f"Unemployment: {unemp}%, base rate [{domain}]: {base*100:.0f}%")
            adjusted = base
            confidence = "medium"

        # ── Recession markets ────────────────────────────────────────────────────
        elif is_recession:
            yield_curve = ctx.get("yield_curve") or 0.0
            unemp = ctx.get("unemployment") or 4.0

            # Sahm Rule approximation — unemployment rising fast is leading indicator
            # Yield curve inversion is 12-18 month leading indicator
            if "next quarter" in full_text or "this quarter" in full_text:
                base = ECON_BASE_RATES["recession_next_quarter"]
            elif any(w in full_text for w in ["6 month", "six month", "next 6"]):
                base = ECON_BASE_RATES["recession_next_6_months"]
            else:
                base = ECON_BASE_RATES["recession_next_12_months"]

            # Yield curve adjustment
            if yield_curve < -0.5:
                base *= 1.40
                signals.append(f"Yield curve deeply inverted ({yield_curve:.2f}%): recession risk elevated")
            elif yield_curve < -0.2:
                base *= 1.20
                signals.append(f"Yield curve inverted ({yield_curve:.2f}%)")
            elif yield_curve > 0.5:
                base *= 0.75
                signals.append(f"Yield curve positive ({yield_curve:.2f}%): recession less likely")

            if unemp > 5.0:
                base *= 1.25
                signals.append(f"Unemployment elevated ({unemp}%): recession risk up")

            signals.append(f"Recession base rate: {base*100:.0f}%")
            adjusted = min(0.95, base)
            confidence = "medium"
            domain = "recession"

        # ── Debt ceiling markets ─────────────────────────────────────────────────
        elif is_debt:
            is_default = any(w in full_text for w in ["default", "x-date", "fail to pay"])
            if is_default:
                base = ECON_BASE_RATES["debt_default_x_date"]
                signals.append(f"Debt default base rate: {base*100:.0f}% (historically rare)")
            else:
                base = ECON_BASE_RATES["debt_ceiling_resolved"]
                signals.append(f"Debt ceiling resolution base rate: {base*100:.0f}%")
            adjusted = base
            confidence = "medium"
            domain = "debt_ceiling"

        # ── Oil/commodity markets ────────────────────────────────────────────────
        else:  # is_oil
            is_up = any(w in full_text for w in ["above", "exceed", "spike", "rally", "higher"])
            if is_up:
                base = ECON_BASE_RATES["oil_spike_20pct"]
            else:
                base = ECON_BASE_RATES["oil_crash_20pct"]
            signals.append(f"Oil tail base rate: {base*100:.0f}%")
            adjusted = base
            confidence = "low"
            domain = "oil"

        adjusted = max(0.03, min(0.97, adjusted))
        mult = max(0.3, min(4.0, adjusted / max(implied_prob, 0.005)))
        signals.append(f"Economic: {adjusted*100:.1f}% vs mkt {implied_prob*100:.1f}% (×{mult:.2f})")

        return SpecialistSignal(
            specialist_name="Economic",
            domain_category=domain,
            adjusted_prob=adjusted,
            multiplier=mult,
            confidence=confidence,
            signals=signals,
            override_claude=(confidence == "high"),
            blend_weight=0.65,
            raw_data={
                "domain": domain,
                "ffr": ctx.get("fed_funds_rate"),
                "unemployment": ctx.get("unemployment"),
                "yield_curve": ctx.get("yield_curve"),
                "cpi": ctx.get("cpi_yoy"),
            },
        )

    def get_status(self) -> dict:
        base = super().get_status()
        base["macro_context_age_hours"] = round(
            (time.time() - self._context_fetched) / 3600, 1
        )
        base["fred_cache"] = len(self.fred._cache)
        return base
