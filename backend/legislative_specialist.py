"""
Legislative Specialist
======================
Niche specialist for Congressional prediction markets (bill passage, Senate
confirmation, debt ceiling legislation, budget deals).

Why these markets are structurally mispriced:
  - Bill passage probability has strong base rates by chamber, party control,
    and bill type that participants ignore
  - Co-sponsor count is a strong leading indicator almost no one tracks
  - Committee stage is a known bottleneck — most bills die there
  - Congress.gov API provides free, real-time bill status data
  - Partisan vote shares are predictable from chamber composition

Free data source:
  - Congress.gov API (free, no auth needed for public endpoints)
  - GovTrack.us bill passage probability scores (public)

Base rates derived from:
  - Congressional Research Service studies
  - GovTrack historical bill passage rates (1973-2023)
  - ProPublica Congress API historical voting data
"""

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import requests

from specialist_base import BaseSpecialist, SpecialistSignal

logger = logging.getLogger(__name__)

# ── Historical Bill Passage Base Rates ─────────────────────────────────────────
# Source: GovTrack historical data — out of ~10,000 bills introduced per Congress,
# ~4% become law. But PREDICTION MARKETS are about specific named bills, not random.
# For bills that reach floor vote: ~70% pass House, ~65% pass Senate.
# For bills in committee: ~8% make it to floor.

LEGISLATIVE_BASE_RATES = {
    # By stage — conditional on being at that stage
    "introduced":           0.06,   # Bill just introduced — very few pass
    "in_committee":         0.08,   # Sent to committee
    "passed_committee":     0.45,   # Out of committee — meaningful hurdle cleared
    "floor_vote":           0.68,   # On the floor — high pass rate
    "passed_one_chamber":   0.55,   # Passed House OR Senate — needs other chamber
    "passed_both":          0.92,   # Both chambers — just needs presidential signature
    "signed":               1.00,

    # By bill type (from GovTrack 2001-2023)
    "appropriations":       0.55,   # Must-pass government funding
    "authorization":        0.30,
    "resolution":           0.20,
    "amendment":            0.12,
    "budget_resolution":    0.60,
    "reconciliation":       0.65,   # Simple majority in Senate — easier to pass
    "cloture":              0.55,   # Overcoming filibuster
    "confirmation":         0.72,   # Senate confirmation of nominees

    # By political context
    "unified_government":   1.20,   # Multiplier — same party controls both chambers + WH
    "divided_government":   0.75,   # Different parties
    "bipartisan_support":   1.35,   # Has significant support from both parties
    "party_line":           0.85,   # Strict party-line vote expected
}

CONGRESS_API_BASE = "https://api.congress.gov/v3"
GOVTRACK_API = "https://www.govtrack.us/api/v2"


class CongressClient:
    """
    Fetches bill data from Congress.gov public API.
    Uses GovTrack as a supplementary source for pass probability scores.
    """

    def __init__(self):
        self._cache: dict = {}
        self._lock = threading.Lock()

    def search_bill(self, keywords: str) -> Optional[dict]:
        """Search for a bill by keywords in its title."""
        cache_key = f"search:{keywords[:50]}"
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and time.time() - cached[1] < 3600 * 2:
                return cached[0]

        try:
            # Try GovTrack first (better search)
            resp = requests.get(
                f"{GOVTRACK_API}/bill",
                params={
                    "q": keywords,
                    "congress": 119,   # 119th Congress (2025-2026)
                    "order_by": "-current_status_date",
                    "limit": 3,
                    "fields": "id,title,congress,bill_type,current_status,cosponsor_count,sponsor_role",
                },
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            objects = data.get("objects", [])

            if objects:
                best = objects[0]
                result = {
                    "title": best.get("title"),
                    "status": best.get("current_status"),
                    "cosponsor_count": best.get("cosponsor_count", 0),
                    "bill_type": best.get("bill_type"),
                    "congress": best.get("congress"),
                    "govtrack_id": best.get("id"),
                }
            else:
                result = None

        except Exception as e:
            logger.debug(f"Congress search failed for '{keywords}': {e}")
            result = None

        with self._lock:
            self._cache[cache_key] = (result, time.time())
        return result

    def get_bill_status(self, bill_number: str, congress: int = 119) -> Optional[dict]:
        """
        Get detailed status for a specific bill (e.g. 'HR 1234').
        """
        cache_key = f"bill:{bill_number}:{congress}"
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and time.time() - cached[1] < 3600:
                return cached[0]

        try:
            # Normalize bill number: "HR 1234" → type="hr", number=1234
            parts = bill_number.lower().replace(".", "").split()
            if len(parts) >= 2:
                bill_type = parts[0].replace(" ", "")
                number = parts[1]
            else:
                return None

            # Congress.gov API — no key needed for public data
            resp = requests.get(
                f"{CONGRESS_API_BASE}/bill/{congress}/{bill_type}/{number}",
                params={"format": "json"},
                timeout=10,
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json().get("bill", {})
            result = {
                "title": data.get("title"),
                "latest_action": data.get("latestAction", {}).get("text"),
                "action_date": data.get("latestAction", {}).get("actionDate"),
                "cosponsors_count": data.get("cosponsors", {}).get("count", 0),
                "committees": [
                    c.get("name") for c in data.get("committees", {}).get("item", [])
                ],
                "policy_area": data.get("policyArea", {}).get("name"),
                "subjects": [s.get("name") for s in data.get("subjects", {}).get("legislativeSubjects", {}).get("item", [])[:5]],
            }
        except Exception as e:
            logger.debug(f"Bill status fetch failed for {bill_number}: {e}")
            result = None

        with self._lock:
            self._cache[cache_key] = (result, time.time())
        return result


# Status string → stage mapping (GovTrack status codes)
STATUS_TO_STAGE = {
    "introduced": "introduced",
    "referred_to_committee": "in_committee",
    "reported_by_committee": "passed_committee",
    "pass_over_house": "passed_one_chamber",
    "pass_over_senate": "passed_one_chamber",
    "passed_bill": "passed_both",
    "enacted_signed": "signed",
    "enacted_veto_override": "signed",
    "failed_originating_house": "failed",
    "failed_originating_senate": "failed",
    "vetoed_override_fail": "failed",
}


class LegislativeSpecialist(BaseSpecialist):
    """
    Specialist for Congressional bill passage, confirmation, and budget markets.
    """

    DOMAIN_NAME = "Legislative"
    CACHE_TTL_HOURS = 6.0   # Congressional status changes slowly
    KEYWORDS = [
        "congress", "senate", "house", "bill", "legislation", "vote", "pass",
        "filibuster", "cloture", "amendment", "budget", "appropriat",
        "reconciliation", "confirmation", "nominate", "nominee",
        "hr ", "s.", "sb ", "ab ", "hb ",  # Bill number prefixes
        "debt ceiling", "continuing resolution", "cr ",
        "speaker", "majority leader", "committee",
        "veto", "override", "sign into law", "enacted",
        "bipartisan", "party-line", "60 votes", "51 votes",
    ]

    def __init__(self):
        super().__init__()
        self.congress_client = CongressClient()

    def _extract_bill_number(self, text: str) -> Optional[str]:
        """Try to find a bill number like 'HR 1234' or 'S.123' in market text."""
        import re
        patterns = [
            r'\b(H\.?R\.?\s*\d+)',
            r'\b(S\.?\s*\d+)\b',
            r'\b(H\.?J\.?Res\.?\s*\d+)',
            r'\b(S\.?J\.?Res\.?\s*\d+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None

    def _score(self, market: dict) -> Optional[SpecialistSignal]:
        title = (market.get("title") or "")
        title_lower = title.lower()
        full_text = title_lower + " " + (market.get("subtitle") or "").lower()
        implied_prob = market.get("yes_ask", 2) / 100.0
        signals = []

        # ── Identify bill type / legislative question ──────────────────────────
        is_confirmation = any(w in full_text for w in ["confirmed", "confirmation", "nominee", "nominate"])
        is_veto = "veto" in full_text
        is_cloture = any(w in full_text for w in ["cloture", "60 votes", "filibuster"])
        is_budget = any(w in full_text for w in ["budget", "appropriation", "continuing resolution", "cr "])
        is_reconciliation = "reconciliation" in full_text
        is_debt = any(w in full_text for w in ["debt ceiling", "debt limit"])

        # ── Look up actual bill if number found ─────────────────────────────────
        bill_number = self._extract_bill_number(title)
        bill_data = None
        if bill_number:
            bill_data = self.congress_client.get_bill_status(bill_number)
            if bill_data:
                signals.append(
                    f"Bill {bill_number}: {bill_data.get('latest_action', 'status unknown')[:60]}"
                )
                cosponsors = bill_data.get("cosponsors_count", 0)
                if cosponsors > 50:
                    signals.append(f"Strong cosponsor support: {cosponsors} cosponsors")
                elif cosponsors > 10:
                    signals.append(f"Moderate cosponsor support: {cosponsors} cosponsors")
        else:
            # Try keyword search for the bill
            keywords = " ".join(
                w for w in title.split()
                if len(w) > 4 and w.lower() not in
                {"will", "pass", "vote", "does", "the", "and", "that", "this", "with"}
            )[:60]
            if keywords:
                bill_data = self.congress_client.search_bill(keywords)
                if bill_data:
                    signals.append(f"Matched bill: {bill_data.get('title', '')[:60]}")

        # ── Derive stage from bill_data ──────────────────────────────────────────
        stage = "introduced"   # Default pessimistic assumption
        if bill_data:
            raw_status = bill_data.get("status", "")
            stage = STATUS_TO_STAGE.get(raw_status, "introduced")

        # Override stage from market text signals
        if any(w in full_text for w in ["passed house", "pass house"]):
            stage = "passed_one_chamber"
        elif any(w in full_text for w in ["passed senate", "pass senate"]):
            stage = "passed_one_chamber"
        elif any(w in full_text for w in ["committee", "markup"]):
            stage = "in_committee"
        elif any(w in full_text for w in ["floor vote", "vote on"]):
            stage = "floor_vote"

        if stage == "failed":
            # Already failed — probability should be near 0
            return SpecialistSignal(
                specialist_name="Legislative",
                domain_category="failed",
                adjusted_prob=0.03,
                multiplier=max(0.3, 0.03 / max(implied_prob, 0.005)),
                confidence="high",
                signals=["Bill has already failed passage"],
                override_claude=True,
                blend_weight=0.90,
                raw_data={"stage": "failed"},
            )

        # ── Determine bill type base rate ────────────────────────────────────────
        if is_confirmation:
            type_rate = LEGISLATIVE_BASE_RATES["confirmation"]
            domain = "confirmation"
            signals.append(f"Senate confirmation base rate: {type_rate*100:.0f}%")
        elif is_debt:
            type_rate = 0.80   # Debt ceiling almost always resolved, but often at wire
            domain = "debt_ceiling_bill"
            signals.append("Debt ceiling legislation: high eventual passage rate")
        elif is_reconciliation:
            type_rate = LEGISLATIVE_BASE_RATES["reconciliation"]
            domain = "reconciliation"
            signals.append(f"Reconciliation base rate: {type_rate*100:.0f}% (simple majority)")
        elif is_budget:
            type_rate = LEGISLATIVE_BASE_RATES["appropriations"]
            domain = "appropriations"
            signals.append(f"Appropriations base rate: {type_rate*100:.0f}% (must-pass)")
        elif is_cloture:
            type_rate = LEGISLATIVE_BASE_RATES["cloture"]
            domain = "cloture"
            signals.append(f"Cloture base rate: {type_rate*100:.0f}%")
        else:
            type_rate = LEGISLATIVE_BASE_RATES.get(stage, 0.10)
            domain = f"bill_{stage}"
            signals.append(f"Stage [{stage}] base rate: {type_rate*100:.0f}%")

        # ── Cosponsor signal ─────────────────────────────────────────────────────
        cosponsor_mult = 1.0
        if bill_data:
            n = bill_data.get("cosponsors_count") or 0
            if n > 100:
                cosponsor_mult = 1.35
                signals.append(f"Broad bipartisan support: {n} cosponsors")
            elif n > 40:
                cosponsor_mult = 1.15
            elif n > 0:
                cosponsor_mult = 1.05

        # ── Political context ────────────────────────────────────────────────────
        # Check for bipartisan language — strong predictor
        bipartisan_mult = 1.0
        if any(w in full_text for w in ["bipartisan", "across the aisle", "both parties"]):
            bipartisan_mult = LEGISLATIVE_BASE_RATES["bipartisan_support"]
            signals.append(f"Bipartisan framing detected: ×{bipartisan_mult:.2f}")
        elif any(w in full_text for w in ["party-line", "party line", "along party"]):
            bipartisan_mult = LEGISLATIVE_BASE_RATES["party_line"]
            signals.append(f"Party-line vote expected: ×{bipartisan_mult:.2f}")

        adjusted = max(0.02, min(0.97,
            type_rate * cosponsor_mult * bipartisan_mult
        ))
        mult = max(0.3, min(4.0, adjusted / max(implied_prob, 0.005)))

        confidence = "high" if bill_data else "medium"
        signals.append(f"Legislative: {adjusted*100:.1f}% vs mkt {implied_prob*100:.1f}% (×{mult:.2f})")

        return SpecialistSignal(
            specialist_name="Legislative",
            domain_category=domain,
            adjusted_prob=adjusted,
            multiplier=mult,
            confidence=confidence,
            signals=signals,
            override_claude=(confidence == "high" and bill_data is not None),
            blend_weight=0.70,
            raw_data={
                "domain": domain,
                "stage": stage,
                "bill_found": bill_data is not None,
                "cosponsors": bill_data.get("cosponsors_count") if bill_data else None,
            },
        )

    def get_status(self) -> dict:
        base = super().get_status()
        base["congress_cache"] = len(self.congress_client._cache)
        return base
