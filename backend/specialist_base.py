"""
Specialist Base & Registry
==========================
Abstract interface all niche specialists implement, plus the SpecialistRegistry
that PotentialEngine queries exactly once per market scoring.

Design principles:
  - Each specialist is responsible for ONE domain it knows deeply
  - Specialists return a SpecialistSignal (normalized struct) regardless of domain
  - PotentialEngine consumes SpecialistSignal without caring which specialist fired
  - Specialists are additive: multiple can fire on one market (e.g. FDA + Economic)
  - The registry handles routing, caching, and graceful failure isolation

Flow per market:
  PotentialEngine.score_market()
    → registry.query(market)
    → [specialist1.score(market), specialist2.score(market), ...]  (parallel-safe)
    → best signal (highest confidence) wins the multiplier override
    → all signals appended to the dashboard signal list
"""

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SpecialistSignal:
    """
    Normalized output from any specialist. PotentialEngine only sees this struct.
    """
    specialist_name: str            # e.g. "FDA", "Economic", "Geopolitical"
    domain_category: str            # Fine-grained category within specialist
    adjusted_prob: float            # Specialist's probability estimate (0–1)
    multiplier: float               # adjusted_prob / implied_prob
    confidence: str                 # "low" | "medium" | "high"
    signals: list = field(default_factory=list)   # Human-readable explanation list
    data_age_hours: float = 0.0     # How fresh is the underlying data?
    override_claude: bool = False   # If True, replace Claude's multiplier entirely
                                    # If False, blend with Claude's estimate
    blend_weight: float = 0.7       # When not overriding: weight given to specialist
                                    # vs Claude (specialist * blend + claude * (1-blend))
    raw_data: dict = field(default_factory=dict)  # Raw domain data for dashboard

    @property
    def is_strong(self) -> bool:
        return self.confidence == "high" and self.multiplier >= 1.5

    def blend_with_claude(self, claude_multiplier: float) -> float:
        """
        Combine specialist estimate with Claude's.
        High confidence specialists dominate; low confidence specialists advise.
        """
        w = self.blend_weight if self.confidence != "high" else 0.85
        return round(w * self.multiplier + (1 - w) * claude_multiplier, 3)


class BaseSpecialist(ABC):
    """
    Abstract base all specialists inherit from.

    Required to implement:
      - DOMAIN_NAME: str class attribute
      - KEYWORDS: list[str] class attribute (fast pre-filter)
      - _score(market) → Optional[SpecialistSignal]

    Gets for free:
      - is_relevant(market): keyword pre-filter before calling _score
      - score(market): public method with caching + error isolation
      - record_outcome(ticker, outcome, our_estimate, market_implied): calibration hook
    """

    DOMAIN_NAME: str = "base"
    KEYWORDS: list = []
    CACHE_TTL_HOURS: float = 4.0

    def __init__(self):
        self._cache: dict[str, tuple] = {}   # ticker -> (signal, timestamp)
        self._lock = threading.Lock()
        logger.info(f"Specialist [{self.DOMAIN_NAME}] initialized")

    def is_relevant(self, market: dict) -> bool:
        """Fast keyword pre-filter. Override for more complex matching."""
        text = (
            (market.get("title") or "") + " " +
            (market.get("subtitle") or "") + " " +
            (market.get("rules_primary") or "")
        ).lower()
        return any(kw in text for kw in self.KEYWORDS)

    def score(self, market: dict) -> Optional[SpecialistSignal]:
        """
        Public scoring method with caching and error isolation.
        Never raises — returns None on any failure.
        """
        if not self.is_relevant(market):
            return None

        ticker = market.get("ticker", "")
        ttl = self.CACHE_TTL_HOURS * 3600

        with self._lock:
            cached = self._cache.get(ticker)
            if cached and time.time() - cached[1] < ttl:
                return cached[0]

        try:
            signal = self._score(market)
        except Exception as e:
            logger.warning(f"Specialist [{self.DOMAIN_NAME}] error on {ticker}: {e}")
            return None

        if signal:
            with self._lock:
                self._cache[ticker] = (signal, time.time())
            logger.info(
                f"[{self.DOMAIN_NAME}] {ticker}: "
                f"prob={signal.adjusted_prob*100:.1f}% mult={signal.multiplier:.2f}x "
                f"conf={signal.confidence}"
            )

        return signal

    def invalidate_cache(self, ticker: str = None):
        """Invalidate cache for a ticker (or all if None)."""
        with self._lock:
            if ticker:
                self._cache.pop(ticker, None)
            else:
                self._cache.clear()

    @abstractmethod
    def _score(self, market: dict) -> Optional[SpecialistSignal]:
        """Domain-specific scoring. Implement in each specialist."""
        ...

    def record_outcome(self, ticker: str, outcome: int,
                       our_estimate: float, market_implied: float):
        """
        Called when a position this specialist scored gets resolved.
        Override to implement domain-specific calibration tracking.
        outcome: 1 = YES resolved, 0 = NO resolved
        """
        pass

    def get_status(self) -> dict:
        """Return status info for the dashboard."""
        return {
            "name": self.DOMAIN_NAME,
            "cached_markets": len(self._cache),
            "keywords": len(self.KEYWORDS),
        }


# ── Specialist Registry ─────────────────────────────────────────────────────────

class SpecialistRegistry:
    """
    Central router. PotentialEngine calls registry.query(market) and gets back
    the best available specialist signal without knowing which specialist fired.

    Multiple specialists can fire on one market (e.g. a drug approval market
    during an economic-data-heavy week could get both FDA and Economic signals).
    The registry returns them ordered by confidence, with the primary signal
    (highest confidence) and a list of supporting signals.
    """

    def __init__(self):
        self._specialists: list[BaseSpecialist] = []
        self._lock = threading.Lock()

    def register(self, specialist: BaseSpecialist):
        """Register a specialist with the registry."""
        with self._lock:
            self._specialists.append(specialist)
        logger.info(
            f"SpecialistRegistry: registered [{specialist.DOMAIN_NAME}] "
            f"({len(specialist.KEYWORDS)} keywords)"
        )

    def query(self, market: dict) -> dict:
        """
        Query all specialists for a market.

        Returns:
          {
            "primary": SpecialistSignal | None,    # Highest-confidence signal
            "all": list[SpecialistSignal],          # All firing specialists
            "multiplier_override": float | None,    # Use this instead of Claude's
            "extra_signals": list[str],             # All specialist signal strings
          }
        """
        with self._lock:
            specialists = list(self._specialists)

        signals = []
        for spec in specialists:
            sig = spec.score(market)
            if sig:
                signals.append(sig)

        if not signals:
            return {
                "primary": None,
                "all": [],
                "multiplier_override": None,
                "extra_signals": [],
            }

        # Sort by confidence then multiplier
        conf_rank = {"high": 3, "medium": 2, "low": 1}
        signals.sort(key=lambda s: (conf_rank.get(s.confidence, 0), s.multiplier), reverse=True)

        primary = signals[0]
        extra_signals = []
        for sig in signals:
            extra_signals.extend(sig.signals)

        # Determine multiplier override strategy
        if primary.override_claude and primary.confidence == "high":
            mult_override = primary.multiplier
        else:
            mult_override = None   # PotentialEngine will blend

        return {
            "primary": primary,
            "all": signals,
            "multiplier_override": mult_override,
            "extra_signals": extra_signals,
        }

    def notify_outcome(self, ticker: str, edge_category: str,
                       outcome: int, our_estimate: float, market_implied: float):
        """Broadcast outcome to all specialists for calibration."""
        with self._lock:
            specialists = list(self._specialists)
        for spec in specialists:
            try:
                spec.record_outcome(ticker, outcome, our_estimate, market_implied)
            except Exception:
                pass

    def get_status(self) -> list[dict]:
        with self._lock:
            return [s.get_status() for s in self._specialists]
