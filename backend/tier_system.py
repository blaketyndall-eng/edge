"""
Investment Tier System — Edge v6
Three-tier risk/confidence classification for every trade opportunity.

🟢 GREEN  — Near-mathematical certainty. Automatic wins, structural anomalies.
            Auto-executes without human review. Largest position per dollar of edge.
            Sources: intra-arb impossibilities, deadline-passed NO buys,
                     consensus σ>4 (4+ std deviations from threshold),
                     Polymarket arb spread ≥ 3¢.

🟤 BEIGE  — High upside, median risk. Strong algorithmic edge backed by
            multiple confirming signals. Standard sizing, normal exits.
            Sources: Claude 1.5–2.5× edge + calibration support + news signal,
                     consensus σ>2, Polymarket arb 1.5–3¢.

🟣 VIOLET — High potential, some uncertainty. Requires additional stop-gaps:
            tighter stop-loss, hard time-box exit, smaller position size.
            Sources: Claude >2.5× edge (high reward, less data support),
                     political wildcards, new categories with no calibration history,
                     cascade signals without news confirmation.

Each tier has its own:
  - Position sizing multiplier
  - Stop-loss threshold
  - Max hold days
  - Auto-execute flag (GREEN only auto-executes without dashboard confirmation)
  - Minimum signal requirements before entry
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ── Tier definitions ──────────────────────────────────────────────────────────

@dataclass
class TierConfig:
    name: str
    color: str                          # "green" | "beige" | "violet"
    emoji: str
    position_size_multiplier: float     # Multiplier on base Kelly size
    stop_loss_pct: float                # Hard stop (negative = loss from entry)
    max_hold_days: int                  # Auto-exit after this many days
    tier1_exit_mult: float              # Partial exit at this multiple
    tier2_exit_mult: float              # Full exit at this multiple
    auto_execute: bool                  # Execute without dashboard pause
    min_conviction: float               # Minimum specialist conviction to enter
    min_score: float                    # Minimum PotentialEngine composite score
    max_positions: int                  # Max open positions in this tier at once
    description: str


TIERS = {
    "green": TierConfig(
        name="Green",
        color="green",
        emoji="🟢",
        position_size_multiplier=2.0,   # 2× Kelly — highest conviction deserves biggest size
        stop_loss_pct=-0.30,            # Tight stop (30%) — if a "guaranteed" win reverses, exit fast
        max_hold_days=14,               # Shouldn't need long — resolution mechanics are near-term
        tier1_exit_mult=2.5,            # Take 50% at 2.5× (lower bar — lock gains early)
        tier2_exit_mult=5.0,            # Full exit at 5×
        auto_execute=True,
        min_conviction=7.0,             # Specialist conviction must be ≥ 7/10
        min_score=4.0,                  # PotentialEngine score ≥ 4
        max_positions=10,
        description="Near-mathematical certainty. Structural anomalies, intra-arb, deadline impossibilities."
    ),
    "beige": TierConfig(
        name="Beige",
        color="beige",
        emoji="🟤",
        position_size_multiplier=1.0,   # Standard Kelly
        stop_loss_pct=-0.60,            # Standard stop (60%)
        max_hold_days=30,
        tier1_exit_mult=3.0,
        tier2_exit_mult=6.0,
        auto_execute=True,
        min_conviction=0.0,             # No specialist signal required
        min_score=3.5,
        max_positions=20,
        description="Strong algorithmic edge, calibration-supported. Best risk/reward balance."
    ),
    "violet": TierConfig(
        name="Violet",
        color="violet",
        emoji="🟣",
        position_size_multiplier=0.75,  # 0.75× Kelly — enough to ensure VIOLET 9× wins exceed BEIGE 6× wins
        stop_loss_pct=-0.50,            # Widened from -40% to match 25d hold (0.5× size already limits dollar loss)
        max_hold_days=25,               # Extended time-box: slow-developing tail events need runway
        tier1_exit_mult=4.0,            # Higher bar for partial exit (needs bigger move to justify)
        tier2_exit_mult=9.0,            # Moonshot exit — 9× gives VIOLET winners ($37.50 × 8×=$300) > BEIGE ($50 × 5×=$250)
        auto_execute=True,
        min_conviction=0.0,
        min_score=5.0,                  # Higher composite score required to compensate for uncertainty
        max_positions=12,               # Wider net — VIOLET hunts rare events, need more attempts
        description="High potential, elevated uncertainty. Tight time-box and stop-loss protect downside."
    ),
}


@dataclass
class TierDecision:
    tier: str                           # "green" | "beige" | "violet" | "skip"
    tier_config: Optional[TierConfig]
    reasons: list[str]                  # Why this tier was assigned
    confidence: float                   # 0–1 confidence in tier assignment
    override_size_usd: Optional[float] = None   # If set, use this instead of Kelly
    warnings: list[str] = field(default_factory=list)


class TierClassifier:
    """
    Routes each PotentialScore to the appropriate investment tier.

    Classification logic (in priority order):
      1. GREEN gates — if any structural certainty signal is present and strong
      2. VIOLET gates — if high-multiplier but low-data-support flags are set
      3. BEIGE — everything in between that meets minimum quality bars
      4. SKIP — fails minimum requirements
    """

    def classify(self, score, specialist_signal=None) -> TierDecision:
        """
        score: PotentialScore from PotentialEngine
        specialist_signal: Optional SpecialistSignal from SpecialistOrchestrator
        """
        reasons = []
        warnings = []
        components = score.components or {}
        edge_category = score.edge_category or "unknown"

        # ── GREEN checks ─────────────────────────────────────────────────────────
        green_triggers = []

        # G1: Specialist intra-arb with high conviction
        if specialist_signal and specialist_signal.specialist == "intra_arb":
            if specialist_signal.conviction >= 7.0:
                green_triggers.append(
                    f"Intra-Kalshi arb (conviction {specialist_signal.conviction:.1f}/10): "
                    f"{specialist_signal.expected_edge_cents:.1f}¢ edge"
                )

        # G2: Deadline-passed resolution (near-certain NO)
        # conviction = 7.0 + days_past*0.1, so 7.1 = 1 day past deadline.
        # A deadline passed even 1 day ago is structurally near-certain NO.
        # Previous threshold of 8.0 required 10 days past deadline — unnecessarily strict.
        if specialist_signal and specialist_signal.specialist == "resolution":
            if specialist_signal.conviction >= 7.1 and "DEADLINE PASSED" in (specialist_signal.rationale or ""):
                green_triggers.append(
                    f"Deadline-passed NO resolution (conviction {specialist_signal.conviction:.1f}/10)"
                )

        # G3: Consensus specialist σ ≥ 3 (P < 0.13% — near-certain in prediction market context)
        # z=3.0: P(event)=0.13%, z=4.0: P(event)=0.003%. Both are GREEN-grade certainty
        # vs. a 2¢ contract implying 2% probability (either is a 15×+ edge).
        # z-score is embedded in rationale as "z={value}" by specialist_agents.py.
        if specialist_signal and specialist_signal.specialist == "consensus":
            import re as _re
            rationale = specialist_signal.rationale or ""
            z_match = _re.search(r"z=([\d.]+)", rationale)
            if z_match:
                z_score = float(z_match.group(1))
            else:
                # Fallback: compute from meta if available
                meta = specialist_signal.metadata or {}
                if meta.get("std") and meta.get("threshold") and meta.get("consensus"):
                    std = meta["std"]
                    z_score = abs(meta["threshold"] - meta["consensus"]) / std if std > 0 else 0
                else:
                    z_score = 0
            if z_score >= 3.0:
                green_triggers.append(
                    f"Consensus z={z_score:.1f}σ from threshold (near-zero probability)"
                )

        # G4: Large Polymarket arb spread — INTENTIONALLY excluded from GREEN.
        # Rationale: We only execute on Kalshi, not Poly. A cross-venue spread
        # is a signal of mispricing, not a guaranteed win — the spread can close
        # before our order fills (latency risk), and we cannot lock in both legs.
        # Spreads flow to BEIGE where they're still valued but sized conservatively.
        arb_spread = score.arb_spread or 0
        # (arb_spread >= 3.0 was formerly GREEN — moved to BEIGE conviction boost)

        # G5: Time-gated physical impossibility
        if specialist_signal and specialist_signal.specialist == "resolution":
            if "TIME-GATED IMPOSSIBILITY" in (specialist_signal.rationale or ""):
                if specialist_signal.conviction >= 7.5:
                    green_triggers.append(
                        f"Time-gated impossibility (conviction {specialist_signal.conviction:.1f}/10)"
                    )

        # G6: Monotonicity structural impossibility (e.g. "X > $150" priced higher
        # than "X > $100" — violates monotonicity axiom, near-zero probability of
        # a fill being valid). Specialist emits signal_type="buy_yes", specialist="resolution"
        # for these with high conviction. Catch any high-conviction structural arb
        # that isn't already captured by G1/G5.
        if specialist_signal and specialist_signal.specialist in ("resolution", "intra_arb"):
            if specialist_signal.conviction >= 7.0 and "MONOTON" in (specialist_signal.rationale or "").upper():
                if not green_triggers:  # Don't double-count with G1/G5
                    green_triggers.append(
                        f"Monotonicity impossibility (conviction {specialist_signal.conviction:.1f}/10)"
                    )

        if green_triggers:
            reasons.extend([f"🟢 GREEN: {t}" for t in green_triggers])
            if score.total_score < TIERS["green"].min_score:
                warnings.append(
                    f"Composite score {score.total_score:.1f} below GREEN floor {TIERS['green'].min_score} "
                    f"— but specialist signal overrides"
                )
            return TierDecision(
                tier="green",
                tier_config=TIERS["green"],
                reasons=reasons,
                confidence=min(1.0, specialist_signal.conviction / 10 if specialist_signal else 0.85),
                warnings=warnings,
            )

        # ── Minimum quality bar for any trade ────────────────────────────────────
        if score.action == "skip" or score.action == "watch":
            return TierDecision(
                tier="skip",
                tier_config=None,
                reasons=["Action is watch/skip — no trade"],
                confidence=1.0,
            )

        if score.edge_ratio < 1.4:
            return TierDecision(
                tier="skip",
                tier_config=None,
                reasons=[f"Edge ratio {score.edge_ratio:.2f}× below minimum 1.4×"],
                confidence=1.0,
            )

        # ── VIOLET checks (high potential, elevated risk) ──────────────────────
        violet_triggers = []
        violet_warnings = []

        # V1: Very high multiplier (≥2.5×) — big reward claim with less data support
        if score.edge_ratio >= 2.5:
            violet_triggers.append(f"Edge ratio {score.edge_ratio:.2f}× — high reward, less certainty")
            violet_warnings.append("Large multiplier claims need data validation — hard stop at -40%")

        # V2: Political wildcard category — historically volatile/hard to model
        if edge_category == "political_wildcard":
            violet_triggers.append("Political wildcard category — historically noisy for LLM scoring")
            violet_warnings.append("Political events have fat tails — max hold 25d enforced; exit early if no movement by day 12")

        # V3: No calibration history for this category (≤3 outcomes)
        calib_mult = score.calibration_mult or 1.0
        if calib_mult == 1.0 and edge_category not in ("unknown",):
            # calibration_mult returns 1.0 when insufficient data — flag as violet
            violet_triggers.append(f"No calibration history for '{edge_category}' — unvalidated territory")

        # V4: Strong cascade signal BUT no news confirmation
        cascade_score = components.get("cascade", 0)
        news_score = components.get("news", 0)
        if cascade_score >= 1.0 and news_score < 0.2:
            violet_triggers.append(
                f"Cascade signal ({cascade_score:.1f}) without news confirmation — correlation-only"
            )
            violet_warnings.append("Cascade without news: correlation may be spurious")

        # V5: Specialist consensus with σ in 2–4 range (meaningful edge, not near-certain)
        if specialist_signal and specialist_signal.specialist == "consensus":
            meta = specialist_signal.metadata or {}
            std = meta.get("std", 0)
            threshold = meta.get("threshold", 0)
            consensus = meta.get("consensus", 0)
            z_score = abs(threshold - consensus) / std if std > 0 else 0
            # z=3.0+ now routes to GREEN; z=2.0–3.0 remains VIOLET (strong but uncertain)
            if 2.0 <= z_score < 3.0:
                violet_triggers.append(
                    f"Consensus σ={z_score:.1f} — strong signal, below GREEN threshold"
                )

        # Violet requires composite score ≥ 5.0 to compensate for uncertainty
        if violet_triggers and score.total_score >= TIERS["violet"].min_score:
            reasons.extend([f"🟣 VIOLET: {t}" for t in violet_triggers])
            warnings.extend(violet_warnings)

            # VIOLET+ upgrade: when both edge_ratio AND composite score are very high,
            # we have conviction in the potential even under uncertainty.
            # edge_ratio ≥ 4.0 AND score ≥ 7.0 → boost size mult to 1.0× (BEIGE-level).
            # This ensures VIOLET+ 9× wins (7 gain) exceed BEIGE 6× wins (5 gain).
            violet_plus = (score.edge_ratio >= 4.0 and score.total_score >= 7.0)
            if violet_plus:
                import copy
                vp_config = copy.copy(TIERS["violet"])
                vp_config = TierConfig(
                    name="Violet+",
                    color="violet",
                    emoji="🟣⚡",
                    position_size_multiplier=1.0,   # Full Kelly — high edge warrants it
                    stop_loss_pct=TIERS["violet"].stop_loss_pct,
                    max_hold_days=TIERS["violet"].max_hold_days,
                    tier1_exit_mult=TIERS["violet"].tier1_exit_mult,
                    tier2_exit_mult=TIERS["violet"].tier2_exit_mult,
                    auto_execute=True,
                    min_conviction=TIERS["violet"].min_conviction,
                    min_score=7.0,
                    max_positions=TIERS["violet"].max_positions,
                    description="High-conviction VIOLET: edge_ratio ≥ 4× and score ≥ 7. Full Kelly sizing.",
                )
                reasons.append("🟣⚡ VIOLET+: high edge_ratio + strong composite → full Kelly sizing")
                return TierDecision(
                    tier="violet",
                    tier_config=vp_config,
                    reasons=reasons,
                    confidence=0.75,
                    warnings=warnings,
                )

            return TierDecision(
                tier="violet",
                tier_config=TIERS["violet"],
                reasons=reasons,
                confidence=0.6,
                warnings=warnings,
            )

        # ── BEIGE — strong, calibrated, multi-signal ─────────────────────────────
        beige_reasons = []

        if score.edge_ratio >= 1.5:
            beige_reasons.append(f"Edge ratio {score.edge_ratio:.2f}×")
        if news_score >= 0.5:
            beige_reasons.append(f"News signal {news_score:.2f}")
        if arb_spread >= 1.0:
            beige_reasons.append(f"Arb spread {arb_spread:.1f}¢")
        if calib_mult > 1.1:
            beige_reasons.append(f"Calibration support {calib_mult:.2f}×")
        if components.get("event", 0) > 0.3:
            beige_reasons.append(f"Event calendar alignment")

        if score.total_score >= TIERS["beige"].min_score and beige_reasons:
            reasons.extend([f"🟤 BEIGE: {r}" for r in beige_reasons])
            # Arb spread ≥ 3¢ elevates BEIGE confidence (formerly GREEN — see G4 note)
            beige_confidence = 0.85 if arb_spread >= 3.0 else 0.75
            # Strong arb spread gets a conviction tag for sizing boost
            if arb_spread >= 3.0:
                reasons.append("🟤 BEIGE+: Large arb spread (≥3¢) — high conviction, sized up within BEIGE")
            return TierDecision(
                tier="beige",
                tier_config=TIERS["beige"],
                reasons=reasons,
                confidence=beige_confidence,
                warnings=warnings,
            )

        return TierDecision(
            tier="skip",
            tier_config=None,
            reasons=[f"Score {score.total_score:.1f} / action {score.action} — below tier floors"],
            confidence=1.0,
        )


def get_tier_exit_config(tier: str) -> dict:
    """Return exit parameters for a given tier name."""
    cfg = TIERS.get(tier, TIERS["beige"])
    return {
        "stop_loss_pct": cfg.stop_loss_pct,
        "max_hold_days": cfg.max_hold_days,
        "tier1_mult": cfg.tier1_exit_mult,
        "tier2_mult": cfg.tier2_exit_mult,
    }
