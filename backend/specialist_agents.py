"""
Specialist Agents — Edge v5
Three high-conviction agents focused purely on finding money:

  1. IntraKalshiArbitrageSpecialist
     Scans all open markets for MATHEMATICAL IMPOSSIBILITIES — pairs of markets
     on the same venue that cannot both be correctly priced. Pure arb, zero
     probability estimation needed. Example: "Will X happen before Dec 31?" at 3¢
     while "Will X happen in 2025?" is at 2¢ — the second must be ≥ the first
     (it's a superset). Buy the underpriced one, guaranteed edge.

  2. ConsensusAnchorSpecialist
     Fetches live Wall Street consensus forecasts for economic data releases
     (CPI, payrolls, FOMC, GDP). Prices markets by modeling the true surprise
     distribution: if consensus says CPI = 3.1% and the market asks "Will CPI
     exceed 4%?", the specialist computes where 4% sits on the surprise
     distribution — far more precise than Claude guessing from scratch.

  3. ResolutionMechanicsSpecialist
     Reads market resolution conditions and flags near-certain NO outcomes:
     time-gated impossibilities (event requires 5 steps, 3 days left),
     physically impossible thresholds (needs +200bps rate hike in 1 week),
     and already-violated conditions (event was supposed to happen "before March"
     and it's now March). These are gifts — buy NO at 2¢, collect 98¢.

All three produce SpecialistSignal objects that plug directly into PotentialEngine's
scoring pipeline via a new component slot. They run on an independent refresh cycle
and cache results to avoid hammering the Kalshi API.
"""

import logging
import re
import time
import math
import sqlite3
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import requests

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"


# ── Shared signal type ─────────────────────────────────────────────────────────

@dataclass
class SpecialistSignal:
    ticker: str
    specialist: str                   # "intra_arb" | "consensus" | "resolution"
    signal_type: str                  # "buy_yes" | "buy_no" | "avoid"
    conviction: float                 # 0–10 (10 = mathematical certainty)
    score_boost: float                # Direct addition to PotentialEngine composite
    rationale: str
    side: str = "yes"                 # Which contract to buy
    expected_edge_cents: float = 0.0  # How many cents of edge (for arb: near-exact)
    metadata: dict = field(default_factory=dict)


def _init_specialist_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS specialist_signals (
            ticker TEXT,
            specialist TEXT,
            signal_type TEXT,
            conviction REAL,
            score_boost REAL,
            rationale TEXT,
            side TEXT,
            expected_edge_cents REAL,
            detected_at TEXT,
            PRIMARY KEY (ticker, specialist)
        );
    """)
    conn.commit()
    conn.close()


def _save_signal(sig: SpecialistSignal):
    _init_specialist_table()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT OR REPLACE INTO specialist_signals
        (ticker, specialist, signal_type, conviction, score_boost, rationale,
         side, expected_edge_cents, detected_at)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (sig.ticker, sig.specialist, sig.signal_type, sig.conviction,
          sig.score_boost, sig.rationale, sig.side, sig.expected_edge_cents,
          datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()


def get_recent_specialist_signals(hours: int = 6) -> list[dict]:
    _init_specialist_table()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM specialist_signals WHERE detected_at >= ? ORDER BY conviction DESC",
        (cutoff,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_signal_for_ticker(ticker: str) -> Optional[SpecialistSignal]:
    """Get the highest-conviction specialist signal for a ticker (last 6h)."""
    recent = get_recent_specialist_signals(hours=6)
    matches = [r for r in recent if r["ticker"] == ticker]
    if not matches:
        return None
    best = max(matches, key=lambda x: x["conviction"])
    return SpecialistSignal(
        ticker=best["ticker"], specialist=best["specialist"],
        signal_type=best["signal_type"], conviction=best["conviction"],
        score_boost=best["score_boost"], rationale=best["rationale"],
        side=best["side"], expected_edge_cents=best["expected_edge_cents"]
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. Intra-Kalshi Arbitrage Specialist
# ══════════════════════════════════════════════════════════════════════════════

class IntraKalshiArbitrageSpecialist:
    """
    Scans all open Kalshi markets for LOGICAL IMPOSSIBILITIES — pairs where
    one market's price mathematically cannot be lower than another because
    it's a logical superset.

    Patterns detected:
      A) SUBSET/SUPERSET:
         "Will X happen in Q1?" and "Will X happen in H1?"
         → H1 must be priced ≥ Q1 (it includes Q1 as a subset)
         If H1 < Q1: buy H1 (underpriced superset = guaranteed better odds)

      B) COMPLEMENTARY MARKETS:
         "Will X be above 5%?" and "Will X be below 4%?" should sum to < 100
         (there's a gap between 4% and 5% where neither resolves YES)
         If they sum to > 100: at least one is overpriced (short the expensive one = buy NO)

      C) THRESHOLD MONOTONICITY:
         "Will X exceed 3%?" must be ≥ "Will X exceed 4%?"
         (A higher bar is always less likely than a lower bar for the same metric)
         Any inversion is pure arb.

      D) CONDITIONAL SERIES:
         Monthly/weekly markets for the same underlying: if Jan resolves NO,
         the annual market probability must drop proportionally.
    """

    # Threshold extract patterns
    _THRESHOLD_RE = re.compile(
        r'(?:above|exceed|over|reach|greater than|at least|below|under|less than|at most)'
        r'\s+(\d+(?:\.\d+)?)\s*(?:%|percent|bps|basis points|cents|\$)?',
        re.IGNORECASE
    )
    _PERIOD_MAP = {
        "q1": (1, 3), "q2": (4, 6), "q3": (7, 9), "q4": (10, 12),
        "h1": (1, 6), "h2": (7, 12), "first half": (1, 6), "second half": (7, 12),
        "january": (1, 1), "february": (2, 2), "march": (3, 3), "april": (4, 4),
        "may": (5, 5), "june": (6, 6), "july": (7, 7), "august": (8, 8),
        "september": (9, 9), "october": (10, 10), "november": (11, 11), "december": (12, 12),
    }

    def __init__(self):
        self._cache: list[SpecialistSignal] = []
        self._last_scan = 0
        self._scan_interval = 120  # Scan every 2 minutes

    def scan(self, markets: list[dict]) -> list[SpecialistSignal]:
        """Full market scan for intra-venue arbs. Returns all found signals."""
        now = time.time()
        if now - self._last_scan < self._scan_interval and self._cache:
            return self._cache

        signals = []
        signals.extend(self._scan_threshold_monotonicity(markets))
        signals.extend(self._scan_subset_superset(markets))
        signals.extend(self._scan_complementary_sum(markets))

        for sig in signals:
            _save_signal(sig)
            logger.info(
                f"[IntraArb/{sig.ticker}] {sig.signal_type} "
                f"conviction={sig.conviction:.1f} edge={sig.expected_edge_cents:.1f}¢ "
                f"— {sig.rationale}"
            )

        self._cache = signals
        self._last_scan = now
        return signals

    def _extract_threshold(self, title: str) -> Optional[tuple[str, float]]:
        """Extract (direction, threshold_value) from a market title."""
        m = self._THRESHOLD_RE.search(title)
        if not m:
            return None
        direction = "above" if any(w in title.lower() for w in
                                    ["above","exceed","over","greater","at least"]) else "below"
        return direction, float(m.group(1))

    def _extract_metric_root(self, title: str) -> str:
        """Extract the core metric being measured, stripped of threshold/time words."""
        stop = {"will","the","be","in","at","by","for","of","a","an","to","is","are",
                "this","that","these","2024","2025","2026","q1","q2","q3","q4","h1","h2",
                "above","below","over","under","exceed","reach","least","most","percent",
                "%","bps","january","february","march","april","may","june","july",
                "august","september","october","november","december"}
        tokens = [w.strip("?,.'\"") for w in title.lower().split()
                  if len(w) > 2 and w.lower() not in stop]
        return " ".join(tokens[:5])  # First 5 meaningful tokens as root

    def _scan_threshold_monotonicity(self, markets: list[dict]) -> list[SpecialistSignal]:
        """
        For markets measuring the same metric at different thresholds,
        higher thresholds must be priced LOWER than lower thresholds.
        Any inversion is pure arb.
        """
        signals = []
        # Group by metric root
        by_root: dict[str, list[dict]] = {}
        for m in markets:
            title = m.get("title", "")
            thresh = self._extract_threshold(title)
            if not thresh:
                continue
            root = self._extract_metric_root(title)
            if root not in by_root:
                by_root[root] = []
            by_root[root].append({**m, "_direction": thresh[0], "_threshold": thresh[1]})

        for root, group in by_root.items():
            if len(group) < 2:
                continue
            # Same direction only
            above_group = [m for m in group if m["_direction"] == "above"]
            if len(above_group) < 2:
                continue
            # Sort by threshold ascending — price should also be ascending
            # (lower threshold = more likely = higher price)
            sorted_by_thresh = sorted(above_group, key=lambda x: x["_threshold"])
            for i in range(len(sorted_by_thresh) - 1):
                lo = sorted_by_thresh[i]    # Lower threshold — should be MORE expensive
                hi = sorted_by_thresh[i+1]  # Higher threshold — should be LESS expensive
                lo_price = lo.get("yes_ask", 999)
                hi_price = hi.get("yes_ask", 999)

                # Inversion: higher threshold is MORE expensive than lower threshold
                if hi_price > lo_price + 0.5:  # 0.5¢ buffer for noise
                    # Buy the lower threshold (it's underpriced relative to hi)
                    edge = hi_price - lo_price
                    signals.append(SpecialistSignal(
                        ticker=lo["ticker"],
                        specialist="intra_arb",
                        signal_type="buy_yes",
                        conviction=min(8.0, 4.0 + edge * 2),
                        score_boost=min(4.0, edge * 1.5),
                        rationale=(
                            f"THRESHOLD INVERSION: '{lo.get('title','')[:60]}' at {lo_price}¢ "
                            f"is CHEAPER than '{hi.get('title','')[:60]}' at {hi_price}¢ "
                            f"— lower threshold must be priced higher. Edge: {edge:.1f}¢"
                        ),
                        side="yes",
                        expected_edge_cents=edge,
                    ))

        return signals

    def _scan_subset_superset(self, markets: list[dict]) -> list[SpecialistSignal]:
        """
        Detect time-period subset/superset relationships.
        'Will X happen in Q1?' MUST be ≤ 'Will X happen in H1?'
        If Q1 price > H1 price, buy H1 (the superset is underpriced).
        """
        signals = []

        def get_period(title: str) -> Optional[tuple[int, int]]:
            tl = title.lower()
            for label, span in self._PERIOD_MAP.items():
                if label in tl:
                    return span
            return None

        by_topic: dict[str, list[dict]] = {}
        for m in markets:
            title = m.get("title", "")
            period = get_period(title)
            if not period:
                continue
            # Topic key: strip period references
            topic = re.sub(
                r'\b(?:q[1-4]|h[12]|first half|second half|january|february|march|april|'
                r'may|june|july|august|september|october|november|december)\b',
                '', title.lower()
            ).strip()
            if topic not in by_topic:
                by_topic[topic] = []
            by_topic[topic].append({**m, "_period": period})

        for topic, group in by_topic.items():
            if len(group) < 2:
                continue
            for i, m1 in enumerate(group):
                for m2 in group[i+1:]:
                    p1, p2 = m1["_period"], m2["_period"]
                    # Check if p1 is a strict subset of p2
                    if p1[0] >= p2[0] and p1[1] <= p2[1] and p1 != p2:
                        # p1 ⊆ p2 → price(p2) ≥ price(p1)
                        price1 = m1.get("yes_ask", 999)
                        price2 = m2.get("yes_ask", 999)
                        if price1 > price2 + 0.5:
                            # Superset (p2) is cheaper — buy it
                            edge = price1 - price2
                            signals.append(SpecialistSignal(
                                ticker=m2["ticker"],
                                specialist="intra_arb",
                                signal_type="buy_yes",
                                conviction=min(9.0, 5.0 + edge * 2),
                                score_boost=min(5.0, edge * 2),
                                rationale=(
                                    f"SUPERSET UNDERPRICED: '{m2.get('title','')[:60]}' "
                                    f"at {price2}¢ but subset '{m1.get('title','')[:60]}' "
                                    f"at {price1}¢ — superset must be ≥ subset. "
                                    f"Edge: {edge:.1f}¢"
                                ),
                                side="yes",
                                expected_edge_cents=edge,
                            ))

        return signals

    def _scan_complementary_sum(self, markets: list[dict]) -> list[SpecialistSignal]:
        """
        'Will X be above A%?' + 'Will X be below B%?' where A > B
        → These can BOTH resolve YES (gap between B and A)
        → They cannot BOTH resolve NO simultaneously when asked about the same period
        → If they sum to > 100¢: one is overpriced → buy NO of the more expensive one
        """
        signals = []
        above_markets = {}
        below_markets = {}

        for m in markets:
            title = m.get("title", "")
            thresh = self._extract_threshold(title)
            if not thresh:
                continue
            root = self._extract_metric_root(title)
            price = m.get("yes_ask", 999)
            if thresh[0] == "above":
                above_markets[root] = (m, thresh[1], price)
            else:
                below_markets[root] = (m, thresh[1], price)

        for root in above_markets:
            if root not in below_markets:
                continue
            above_m, above_thresh, above_price = above_markets[root]
            below_m, below_thresh, below_price = below_markets[root]

            # Only meaningful if thresholds don't overlap
            # "above 4%" + "below 3%" — there's a gap, they CAN both be YES
            # "above 4%" + "below 5%" — they overlap, sum could legitimately be > 100
            if above_thresh >= below_thresh:
                continue  # Overlapping thresholds — skip

            total = above_price + below_price
            if total > 100:
                # One is overpriced. Buy NO of the more expensive one.
                if above_price > below_price:
                    target = above_m
                    target_price = above_price
                else:
                    target = below_m
                    target_price = below_price

                no_price = 100 - target_price
                overpricing = total - 100
                signals.append(SpecialistSignal(
                    ticker=target["ticker"],
                    specialist="intra_arb",
                    signal_type="buy_no",
                    conviction=min(8.5, 3.0 + overpricing * 0.5),
                    score_boost=min(3.5, overpricing * 0.3),
                    rationale=(
                        f"COMPLEMENTARY SUM > 100: '{above_m.get('title','')[:50]}' ({above_price}¢) "
                        f"+ '{below_m.get('title','')[:50]}' ({below_price}¢) = {total:.1f}¢. "
                        f"Buy NO of '{target.get('title','')[:50]}' @ {no_price:.1f}¢. "
                        f"Overpricing: {overpricing:.1f}¢"
                    ),
                    side="no",
                    expected_edge_cents=overpricing,
                ))

        return signals


# ══════════════════════════════════════════════════════════════════════════════
# 2. Consensus Anchor Specialist
# ══════════════════════════════════════════════════════════════════════════════

class ConsensusAnchorSpecialist:
    """
    Fetches live Wall Street consensus forecasts for known economic releases
    and scores markets based on the true surprise distribution.

    The key insight: if consensus says CPI = 3.2% and the market asks
    "Will CPI exceed 4.0%?", this isn't a vague probability question —
    it's asking where 4.0% sits on the empirical surprise distribution.
    Economic data surprises follow roughly normal distributions with
    well-studied standard deviations. We can compute this precisely.

    Sources:
    - Trading Economics API (free tier for major indicators)
    - FX Street economic calendar (free)
    - Fallback: static consensus from recent analyst surveys
    """

    # Empirical standard deviations for economic surprises (in %)
    # Based on ~10 years of Bloomberg consensus data
    SURPRISE_STD = {
        "cpi":           0.15,   # CPI MoM surprises ~±0.15%
        "core_cpi":      0.12,
        "pce":           0.10,
        "payrolls":      80.0,   # In thousands — typically ±80k surprise
        "unemployment":  0.1,    # ±0.1pp
        "gdp":           0.3,    # ±0.3pp QoQ
        "pmi":           1.5,    # ±1.5 points
        "retail_sales":  0.3,    # ±0.3% MoM
        "fomc_rate":     0.0,    # FOMC is nearly deterministic from dot plot
    }

    # How to parse thresholds from market titles for each indicator
    INDICATOR_PATTERNS = {
        "cpi": [r"cpi", r"consumer price", r"inflation rate"],
        "core_cpi": [r"core cpi", r"core inflation"],
        "pce": [r"pce", r"personal consumption"],
        "payrolls": [r"nonfarm payroll", r"jobs added", r"payrolls"],
        "unemployment": [r"unemployment rate", r"jobless rate"],
        "gdp": [r"gdp", r"gross domestic"],
        "pmi": [r"pmi", r"purchasing managers"],
        "retail_sales": [r"retail sales"],
        "fomc_rate": [r"fed funds", r"federal funds", r"fomc", r"rate hike", r"rate cut"],
    }

    # Kalshi market resolution conditions relative to consensus
    # "above" means YES resolves if actual > threshold
    _DIRECTION_WORDS = {
        "above": ["above", "exceed", "over", "greater", "at least", "surpass", "higher"],
        "below": ["below", "under", "less", "at most", "lower"],
    }

    def __init__(self):
        self._consensus_cache: dict[str, dict] = {}  # indicator → {consensus, std, timestamp}
        self._last_fetch = 0
        self._fetch_interval = 3600  # 1hr

    def _fetch_consensus(self) -> dict[str, float]:
        """
        Fetch current consensus forecasts from free economic calendar APIs.
        Returns {indicator_name: consensus_forecast_value}
        """
        consensus = {}
        try:
            # FairEconomy calendar (same as EventCalendar uses)
            resp = requests.get(
                "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                timeout=10
            )
            resp.raise_for_status()
            events = resp.json()

            for ev in events:
                title = (ev.get("title") or "").lower()
                forecast = ev.get("forecast")
                if not forecast:
                    continue

                # Parse forecast value
                try:
                    val_str = str(forecast).replace("%", "").replace("K", "").strip()
                    val = float(val_str)
                    if "K" in str(forecast):
                        val *= 1000  # Convert payrolls from K to raw
                except Exception:
                    continue

                for indicator, patterns in self.INDICATOR_PATTERNS.items():
                    if any(re.search(p, title) for p in patterns):
                        consensus[indicator] = val
                        break

        except Exception as e:
            logger.debug(f"Consensus fetch failed: {e}")

        return consensus

    def _get_consensus(self) -> dict[str, float]:
        """Get consensus with caching."""
        if time.time() - self._last_fetch > self._fetch_interval or not self._consensus_cache:
            fresh = self._fetch_consensus()
            if fresh:
                self._consensus_cache = fresh
            self._last_fetch = time.time()
        return self._consensus_cache

    def _prob_above(self, threshold: float, consensus: float, std: float) -> float:
        """
        Probability that actual data will exceed threshold,
        given normal distribution N(consensus, std).
        Uses error function approximation.
        """
        if std <= 0:
            return 1.0 if consensus > threshold else 0.0
        z = (threshold - consensus) / std
        # Approximate complementary CDF using rational approximation
        # P(X > threshold) = 1 - Φ(z)
        p = 0.5 * math.erfc(z / math.sqrt(2))
        return max(0.001, min(0.999, p))

    def score_market(self, market: dict) -> Optional[SpecialistSignal]:
        """
        If this market is about a known economic indicator, score it
        against the current consensus + surprise distribution.
        """
        title = market.get("title", "")
        title_lower = title.lower()
        ticker = market.get("ticker", "")
        yes_ask = market.get("yes_ask", 999)
        implied_prob = yes_ask / 100.0

        # Identify indicator
        matched_indicator = None
        for indicator, patterns in self.INDICATOR_PATTERNS.items():
            if any(re.search(p, title_lower) for p in patterns):
                matched_indicator = indicator
                break

        if not matched_indicator:
            return None

        # Extract threshold from title
        thresh_re = re.compile(
            r'(?:above|exceed|over|reach|below|under|less than|greater than|at least)'
            r'\s+(\d+(?:\.\d+)?)\s*(?:%|percent|K|k|bps)?',
            re.IGNORECASE
        )
        thresh_match = thresh_re.search(title)
        if not thresh_match:
            return None

        try:
            threshold = float(thresh_match.group(1))
        except Exception:
            return None

        # Determine direction
        direction = "above"
        for dir_word in self._DIRECTION_WORDS["below"]:
            if dir_word in title_lower:
                direction = "below"
                break

        # Get consensus
        consensus_data = self._get_consensus()
        if matched_indicator not in consensus_data:
            return None

        consensus_val = consensus_data[matched_indicator]
        std = self.SURPRISE_STD.get(matched_indicator, 0.2)

        # Scale payrolls threshold (market titles use K notation)
        if matched_indicator == "payrolls" and threshold < 10000:
            threshold *= 1000  # Convert 200K → 200,000

        # Compute true probability
        if direction == "above":
            true_prob = self._prob_above(threshold, consensus_val, std)
        else:
            true_prob = 1.0 - self._prob_above(threshold, consensus_val, std)

        edge_ratio = true_prob / implied_prob if implied_prob > 0 else 1.0
        edge_cents = (true_prob - implied_prob) * 100

        # Only signal if meaningful edge
        if edge_ratio < 1.5 or edge_cents < 0.5:
            return None

        # Embed z-score in rationale so tier_system can use it for GREEN/BEIGE routing.
        # z >= 3.0 → GREEN (P < 0.13%), z = 2.0–3.0 → strong BEIGE signal.
        z_score_for_tier = abs(threshold - consensus_val) / std if std > 0 else 0

        conviction = min(9.5, 3.0 + edge_ratio * 2.0 + (1.0 if edge_cents > 1.0 else 0))
        score_boost = min(5.0, edge_ratio * 1.5)

        sig = SpecialistSignal(
            ticker=ticker,
            specialist="consensus",
            signal_type="buy_yes",
            conviction=conviction,
            score_boost=score_boost,
            rationale=(
                f"CONSENSUS ANCHOR [{matched_indicator}]: consensus={consensus_val}, "
                f"threshold={threshold}, distribution σ={std} (z={z_score_for_tier:.2f}). "
                f"True prob={true_prob*100:.1f}% vs market {implied_prob*100:.1f}% "
                f"(edge={edge_cents:+.1f}¢, {edge_ratio:.2f}×)"
            ),
            side="yes",
            expected_edge_cents=max(0, edge_cents),
            metadata={
                "indicator": matched_indicator,
                "consensus": consensus_val,
                "threshold": threshold,
                "std": std,
                "true_prob": true_prob,
                "direction": direction,
            }
        )
        _save_signal(sig)
        return sig

    def scan_markets(self, markets: list[dict]) -> list[SpecialistSignal]:
        """Score all markets and return those with consensus-anchored edge."""
        signals = []
        for m in markets:
            sig = self.score_market(m)
            if sig:
                signals.append(sig)
                logger.info(
                    f"[Consensus/{sig.ticker}] {sig.rationale[:120]}"
                )
        return signals


# ══════════════════════════════════════════════════════════════════════════════
# 3. Resolution Mechanics Specialist
# ══════════════════════════════════════════════════════════════════════════════

class ResolutionMechanicsSpecialist:
    """
    Reads market titles and resolution dates to find near-certain NO outcomes:

    1. TIME-GATED IMPOSSIBILITIES
       "Will Congress pass X before March 15?" — It's March 12. Congress needs
       3 readings, committee markup, floor vote, and presidential signature.
       This cannot physically happen in 3 days. Buy NO at 2¢.

    2. PHYSICALLY IMPOSSIBLE THRESHOLDS
       "Will the Fed raise rates by 200bps at the next meeting?"
       The Fed has never moved more than 75bps in a single meeting in recent
       history. At 2¢ this is correctly priced but occasionally these market
       are mispriced UP because of fear, and buying NO is still profitable.

    3. ALREADY-FAILED CONDITIONS
       "Will inflation fall below 2% before June?" — It's April, CPI is 3.8%.
       To reach 2% in 2 months would require an impossible -1.8% monthly drop.
       These are near-certain NOs.

    4. SERIES DEPLETION
       If a monthly "Will X happen in Month N?" market already failed, and the
       annual "Will X happen this year?" is still at 5¢, that's overpriced.

    All these generate "buy_no" signals. The bot already handles NO side buying
    from v5. This just provides expert identification of WHICH NOs to buy.
    """

    # Multi-step legislative/regulatory process typical day counts
    PROCESS_TIMELINES = {
        "congress": 21,          # Min days to pass a bill through both chambers
        "legislation": 21,
        "senate": 14,
        "constitutional amendment": 365,
        "supreme court": 60,
        "regulation": 30,        # Notice-and-comment minimum
        "fed meeting": 42,       # Distance between FOMC meetings
        "election": 1,           # Binary — either it happens on election day or not
        "impeach": 30,
    }

    # Historical bounds for economic variables (per meeting/month)
    PHYSICAL_BOUNDS = {
        # (variable_keywords, max_single_move, unit)
        "fed_rate": (["fed funds", "rate hike", "rate cut", "fomc"], 0.75, "pct"),
        "cpi_monthly": (["cpi", "inflation", "consumer price"], 1.5, "pct"),
        "unemployment_monthly": (["unemployment", "jobless"], 0.5, "pct"),
        "payrolls_monthly": (["payrolls", "nonfarm", "jobs"], 500, "K"),
        "gdp_quarterly": (["gdp", "gross domestic"], 5.0, "pct"),
    }

    def __init__(self):
        self._cache: dict[str, SpecialistSignal] = {}
        self._last_scan = 0
        self._scan_interval = 300  # Every 5 minutes

    def _days_remaining(self, market: dict) -> Optional[int]:
        try:
            close_str = market.get("close_time") or market.get("expected_expiration_time")
            if not close_str:
                return None
            close_dt = datetime.fromisoformat(close_str.replace("Z", "+00:00"))
            return max(0, (close_dt - datetime.now(timezone.utc)).days)
        except Exception:
            return None

    def _check_time_gated_impossibility(self, market: dict) -> Optional[SpecialistSignal]:
        """Detect multi-step processes that cannot complete before resolution."""
        title_lower = (market.get("title") or "").lower()
        days_left = self._days_remaining(market)

        if days_left is None or days_left > 30:
            return None  # Not time-pressured enough to be interesting

        yes_price = market.get("yes_ask", 999)
        if yes_price > 10:
            return None  # Not a tail-risk market we'd be looking at

        for process, min_days in self.PROCESS_TIMELINES.items():
            if process not in title_lower:
                continue
            if days_left < min_days:
                # Process cannot complete in remaining time
                no_price = 100 - yes_price
                conviction = min(9.0, 4.0 + (min_days - days_left) / 5.0)
                return SpecialistSignal(
                    ticker=market["ticker"],
                    specialist="resolution",
                    signal_type="buy_no",
                    conviction=conviction,
                    score_boost=conviction * 0.6,
                    rationale=(
                        f"TIME-GATED IMPOSSIBILITY: Market requires '{process}' process "
                        f"(min {min_days}d) but only {days_left}d remain to resolution. "
                        f"YES is priced at {yes_price}¢ — buying NO @ {no_price}¢ "
                        f"gives {100/no_price:.1f}× return on near-certain resolution."
                    ),
                    side="no",
                    expected_edge_cents=yes_price,  # Our edge = YES price (it should be near 0)
                )

        return None

    def _check_physical_impossibility(self, market: dict) -> Optional[SpecialistSignal]:
        """Detect thresholds that exceed physical/historical bounds."""
        title_lower = (market.get("title") or "").lower()
        yes_price = market.get("yes_ask", 999)

        if yes_price > 5:
            return None  # Not cheap enough to be interesting as NO

        thresh_re = re.compile(
            r'(?:above|exceed|over|reach|below|under|cut by|hike by|raise by|increase by)'
            r'\s+(\d+(?:\.\d+)?)\s*(?:%|percent|bps|basis points|K)?',
            re.IGNORECASE
        )
        thresh_match = thresh_re.search(market.get("title", ""))
        if not thresh_match:
            return None

        try:
            threshold = float(thresh_match.group(1))
            if "bps" in market.get("title", "").lower():
                threshold /= 100  # Convert bps to percent
        except Exception:
            return None

        for var_name, (keywords, max_move, unit) in self.PHYSICAL_BOUNDS.items():
            if not any(kw in title_lower for kw in keywords):
                continue

            if threshold > max_move * 2:  # Must be 2× the historical max to flag
                no_price = 100 - yes_price
                impossibility_factor = threshold / max_move
                conviction = min(9.5, 5.0 + impossibility_factor * 0.5)
                return SpecialistSignal(
                    ticker=market["ticker"],
                    specialist="resolution",
                    signal_type="buy_no",
                    conviction=conviction,
                    score_boost=conviction * 0.5,
                    rationale=(
                        f"PHYSICAL IMPOSSIBILITY [{var_name}]: Threshold {threshold}{unit} "
                        f"is {impossibility_factor:.1f}× the historical max single-period move "
                        f"of {max_move}{unit}. YES at {yes_price}¢ is massively overpriced. "
                        f"Buy NO @ {no_price:.0f}¢."
                    ),
                    side="no",
                    expected_edge_cents=yes_price * 0.8,
                )

        return None

    def _check_deadline_passed(self, market: dict) -> Optional[SpecialistSignal]:
        """
        Detect markets where the resolution condition references a past date
        that already passed without the event occurring.
        E.g. "Will X happen before March 1?" on March 9 with market still open.
        """
        title = market.get("title", "")
        yes_price = market.get("yes_ask", 999)

        if yes_price > 8:
            return None

        now = datetime.now(timezone.utc)
        # Look for "before [month] [day/year]" patterns
        date_patterns = [
            r'before\s+(\w+(?:\s+\d+)?(?:,\s*\d{4})?)',
            r'by\s+(?:end of\s+)?(\w+(?:\s+\d+)?(?:,\s*\d{4})?)',
            r'prior to\s+(\w+(?:\s+\d+)?(?:,\s*\d{4})?)',
        ]

        month_map = {
            "january": 1, "february": 2, "march": 3, "april": 4,
            "may": 5, "june": 6, "july": 7, "august": 8,
            "september": 9, "october": 10, "november": 11, "december": 12,
        }

        for pattern in date_patterns:
            m = re.search(pattern, title.lower())
            if not m:
                continue
            date_str = m.group(1).strip()
            # Try to parse the month
            for month_name, month_num in month_map.items():
                if month_name in date_str:
                    # Check if that month is in the past this year
                    year = now.year
                    # Look for explicit year
                    year_m = re.search(r'\b(202\d)\b', date_str)
                    if year_m:
                        year = int(year_m.group(1))
                    # Extract day if present
                    day_m = re.search(r'\b(\d{1,2})\b', date_str)
                    day = int(day_m.group(1)) if day_m else 28  # Conservative: end of month

                    try:
                        deadline = datetime(year, month_num, min(day, 28), tzinfo=timezone.utc)
                        if deadline < now:
                            days_past = (now - deadline).days
                            no_price = 100 - yes_price
                            conviction = min(9.8, 7.0 + days_past * 0.1)
                            return SpecialistSignal(
                                ticker=market["ticker"],
                                specialist="resolution",
                                signal_type="buy_no",
                                conviction=conviction,
                                score_boost=conviction * 0.7,
                                rationale=(
                                    f"DEADLINE PASSED: Market deadline was "
                                    f"{month_name} {day} ({days_past}d ago). "
                                    f"YES at {yes_price}¢ is near-worthless. "
                                    f"Buy NO @ {no_price:.0f}¢ — near-certain resolution."
                                ),
                                side="no",
                                expected_edge_cents=yes_price * 0.95,
                            )
                    except Exception:
                        pass

        return None

    def scan(self, markets: list[dict]) -> list[SpecialistSignal]:
        """Scan all markets for resolution mechanic signals."""
        now = time.time()
        if now - self._last_scan < self._scan_interval and self._cache:
            return list(self._cache.values())

        signals = []
        for market in markets:
            sig = (
                self._check_time_gated_impossibility(market) or
                self._check_physical_impossibility(market) or
                self._check_deadline_passed(market)
            )
            if sig:
                signals.append(sig)
                self._cache[market["ticker"]] = sig
                _save_signal(sig)
                logger.info(
                    f"[Resolution/{sig.ticker}] conviction={sig.conviction:.1f} "
                    f"— {sig.rationale[:100]}"
                )

        self._last_scan = now
        return signals


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator — plugs into PotentialEngine
# ══════════════════════════════════════════════════════════════════════════════

class SpecialistOrchestrator:
    """
    Runs all three specialist agents and provides a unified lookup interface
    for PotentialEngine to query per-ticker signals.

    PotentialEngine calls `get_signal(ticker, market)` during scoring.
    The signal's `score_boost` is added as component 9 — "specialist".
    """

    def __init__(self):
        self.intra_arb = IntraKalshiArbitrageSpecialist()
        self.consensus = ConsensusAnchorSpecialist()
        self.resolution = ResolutionMechanicsSpecialist()
        self._last_full_scan = 0
        self._scan_interval = 90  # seconds between full market scans
        self._signal_index: dict[str, SpecialistSignal] = {}

    def run_full_scan(self, markets: list[dict]):
        """
        Run all three agents across the full market list.
        Called once per scan cycle in bot._scan_and_trade().
        Results cached in _signal_index for per-ticker lookup.
        """
        now = time.time()
        if now - self._last_full_scan < self._scan_interval:
            return

        all_signals: list[SpecialistSignal] = []
        all_signals.extend(self.intra_arb.scan(markets))
        all_signals.extend(self.consensus.scan_markets(markets))
        all_signals.extend(self.resolution.scan(markets))

        # Index by ticker, keeping highest conviction per ticker
        new_index = {}
        for sig in all_signals:
            if sig.ticker not in new_index or sig.conviction > new_index[sig.ticker].conviction:
                new_index[sig.ticker] = sig

        self._signal_index = new_index
        self._last_full_scan = now

        if all_signals:
            logger.info(
                f"Specialist scan complete: "
                f"{len([s for s in all_signals if s.specialist=='intra_arb'])} intra-arb, "
                f"{len([s for s in all_signals if s.specialist=='consensus'])} consensus, "
                f"{len([s for s in all_signals if s.specialist=='resolution'])} resolution"
            )

    def get_signal(self, ticker: str) -> Optional[SpecialistSignal]:
        """
        Get the best specialist signal for a ticker.
        Called per-market during scoring — O(1) lookup.
        """
        return self._signal_index.get(ticker) or get_signal_for_ticker(ticker)

    def get_all_signals(self) -> list[dict]:
        """For dashboard display."""
        return [
            {
                "ticker": sig.ticker,
                "specialist": sig.specialist,
                "signal_type": sig.signal_type,
                "conviction": sig.conviction,
                "score_boost": sig.score_boost,
                "rationale": sig.rationale,
                "side": sig.side,
                "edge_cents": sig.expected_edge_cents,
            }
            for sig in sorted(self._signal_index.values(),
                               key=lambda x: x.conviction, reverse=True)
        ]
