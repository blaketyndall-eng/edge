"""
Edge Engine v2
Upgraded with:
  - Claude semantic scoring
  - Price drift detection (falling knife vs. stable neglect)
  - Volume velocity scoring
  - Exit signal generation
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class EdgeEstimate:
    ticker: str
    title: str
    implied_prob: float
    estimated_true_prob: float
    edge_ratio: float
    kelly_fraction: float
    recommended_usd: float
    reasons: list
    days_to_resolution: int
    volume_usd: float
    yes_ask_cents: float
    spread_pct: float
    edge_category: str = "unknown"
    claude_rationale: str = ""
    drift_24h: float = 0.0
    drift_7d: float = 0.0
    volume_velocity: float = 1.0
    book_pressure: float = 0.5
    intraday_z: float = 0.0
    freshness_hours: float = 999.0
    liquidity_decay: float = 1.0
    skip: bool = False


@dataclass
class ExitSignal:
    ticker: str
    action: str          # "take_profit" | "take_profit_partial" | "stop_loss" | "double_down" | "hold"
    reason: str
    current_price: float
    entry_price: float
    pnl_pct: float
    sell_fraction: float = 1.0   # Fraction of position to sell (tiered exits)


class EdgeEngine:
    def __init__(self, config: dict, claude_scorer=None, memory=None):
        self.cfg = config
        self.rules = config.get("edge_rules", {})
        self.fund_cfg = config.get("funds", {})
        self.scanner_cfg = config.get("scanner", {})
        self.claude_scorer = claude_scorer
        self.memory = memory

        # Exit thresholds (configurable via config.yaml exits: block)
        exits = config.get("exits", {})
        self.tier1_mult   = exits.get("tier1_mult",   3.0)   # Sell 50% at 3×
        self.tier2_mult   = exits.get("tier2_mult",   6.0)   # Sell rest at 6×
        self.stop_loss    = exits.get("stop_loss_pct", -0.60) # Hard stop at -60%
        self.max_hold_days= exits.get("max_hold_days", 7)     # Force exit within 7d of resolution

    def _days_to_resolution(self, market: dict) -> Optional[int]:
        try:
            close_str = market.get("close_time") or market.get("expected_expiration_time")
            if not close_str:
                return None
            close_dt = datetime.fromisoformat(close_str.replace("Z", "+00:00"))
            return max(0, (close_dt - datetime.now(timezone.utc)).days)
        except Exception:
            return None

    def _spread_pct(self, market: dict) -> float:
        yes_ask = market.get("yes_ask", 50)
        yes_bid = market.get("yes_bid", 0)
        mid = (yes_ask + yes_bid) / 2
        if mid == 0:
            return 1.0
        return (yes_ask - yes_bid) / mid

    def _heuristic_estimate(self, market: dict, implied_prob: float):
        multiplier = 1.0
        reasons = []
        volume_usd = (market.get("volume") or 0) / 100.0

        if volume_usd < 1000:
            m = self.rules.get("neglected_market_bonus", 1.5)
            multiplier *= m
            reasons.append(f"Thin market (${volume_usd:.0f} vol)")

        days = self._days_to_resolution(market)
        if days is not None and 1 <= days <= 7:
            m = self.rules.get("approaching_trigger_bonus", 1.6)
            multiplier *= m
            reasons.append(f"Resolves in {days}d")

        spread = self._spread_pct(market)
        if spread > 0.5:
            m = self.rules.get("high_spread_penalty", 0.5)
            multiplier *= m
            reasons.append(f"Wide spread {spread*100:.0f}% (penalty)")

        text = ((market.get("title") or "") + " " + (market.get("subtitle") or "")).lower()
        cascade_kw = ["war","conflict","sanction","invasion","coup","nuclear",
                      "default","recession","fed","crisis","collapse","bank"]
        if any(k in text for k in cascade_kw):
            m = self.rules.get("cascade_event_bonus", 1.3)
            multiplier *= m
            reasons.append("Cascade/macro event")

        return multiplier, reasons

    def _drift_signals(self, ticker: str):
        if not self.memory:
            return {"drift_24h": 0, "drift_7d": 0, "volume_velocity": 1.0,
                    "book_pressure": 0.5, "intraday_z": 0.0,
                    "freshness_hours": 999.0, "liquidity_decay": 1.0}, [], 1.0

        intel = self.memory.get_volume_intelligence(ticker)
        reasons = []
        multiplier = 1.0

        d24 = intel.get("drift_24h", 0)
        vel = intel.get("volume_velocity", 1.0)
        pressure = intel.get("book_pressure", 0.5)      # >0.5 = ask-heavy = supply pressure
        intraday_z = intel.get("intraday_z", 0.0)
        freshness_h = intel.get("freshness_hours", 999.0)
        liq_decay = intel.get("liquidity_decay", 1.0)

        # ── Price drift ────────────────────────────────────────────────────
        if d24 < -0.5:
            multiplier *= 0.7
            reasons.append(f"Falling knife: -{abs(d24):.1f}¢ in 24h (caution)")
        elif abs(d24) < 0.2 and vel < 0.5:
            multiplier *= 1.3
            reasons.append("Stable neglect: flat price, low activity")

        # ── Volume velocity ────────────────────────────────────────────────
        if vel > 3.0:
            multiplier *= 1.4
            reasons.append(f"Volume spike: {vel:.1f}× recent vs prior 24h")
        elif vel > 1.5:
            multiplier *= 1.15
            reasons.append(f"Volume uptick: {vel:.1f}×")

        # ── Book pressure (bid/ask size imbalance) ─────────────────────────
        # High ask_size relative to bid_size means sellers dominating YES side.
        # For our strategy (buying YES), heavy ask supply = easier fill, less slippage.
        # Very low ask_size (< 0.3) = crowded YES buyers = we're late to the trade.
        if pressure > 0.70:
            multiplier *= 1.15
            reasons.append(f"Ask-heavy book ({pressure*100:.0f}% ask depth) — supply available")
        elif pressure < 0.30:
            multiplier *= 0.85
            reasons.append(f"Bid-heavy book ({(1-pressure)*100:.0f}% bid depth) — YES buyers crowded")

        # ── Intraday volume anomaly ────────────────────────────────────────
        # Unusual volume THIS HOUR (z > 2) = someone is acting on fresh info.
        # Either a catalyst just dropped, or a well-informed participant noticed
        # the same mispricing. Both are positive signals for us.
        if intraday_z >= 2.5:
            multiplier *= 1.35
            reasons.append(f"Intraday volume anomaly: z={intraday_z:.1f}σ this hour")
        elif intraday_z >= 1.5:
            multiplier *= 1.15
            reasons.append(f"Above-normal hourly volume: z={intraday_z:.1f}σ")

        # ── Market freshness ───────────────────────────────────────────────
        # Brand-new markets (< 48h since first snapshot) have had minimal
        # eyeballs on them. Mispricing is deepest in the first 48h.
        if freshness_h < 24:
            multiplier *= 1.4
            reasons.append(f"Fresh market: {freshness_h:.0f}h old — minimal price discovery")
        elif freshness_h < 48:
            multiplier *= 1.2
            reasons.append(f"Young market: {freshness_h:.0f}h old — still being discovered")

        # ── Liquidity decay warning ────────────────────────────────────────
        # If 48h volume is falling sharply vs prior 48h, the book is drying up.
        # Penalize: hard to exit if liquidity collapses before resolution.
        if liq_decay < 0.4:
            multiplier *= 0.80
            reasons.append(f"Liquidity decay: volume down {(1-liq_decay)*100:.0f}% vs prior period")
        elif liq_decay < 0.65:
            multiplier *= 0.90
            reasons.append(f"Volume thinning: {liq_decay:.1f}× recent vs prior")

        return intel, reasons, multiplier

    def kelly_size(self, true_prob: float, price_cents: float, bankroll: float,
                   tier_exit_mult: float = None, slippage_scale: float = None) -> float:
        """
        Resolution-payout Kelly sizing.

        We use the full resolution payout (100c / entry) not the exit multiple,
        because:
          - On losers (80%+ of positions) we hold to resolution: price → 0
          - On winners we exit early (tier1/tier2), but that is the BEST case,
            not the baseline — sizing should be conservative, not optimistic
          - Exit-adjusted Kelly (payout = tier2_mult - 1) yields kelly < 0 for
            all BEIGE/VIOLET positions at our probability cap (true_prob ≤ 12%),
            because the breakeven probability for a 6× exit is 14.3% and for
            8× exit is 11.1% — above our cap. This would force every position
            to min_position_usd, destroying the Kelly-proportional sizing.

        Resolution Kelly at 5–12% true prob produces $2–50 positions on a $2500
        bankroll, which scales meaningfully with conviction and is honest.

        tier_exit_mult parameter retained for API compatibility but not used.
        """
        p = true_prob
        q = 1 - p

        # Resolution payout: if YES resolves, contract pays 100c; we bought at price_cents
        payout_ratio = (100.0 - price_cents) / price_cents
        if payout_ratio <= 0:
            return 0

        kelly_full = (payout_ratio * p - q) / payout_ratio
        kelly_multiplier = self.fund_cfg.get("kelly_multiplier",
                           self.scanner_cfg.get("kelly_multiplier", 0.25))
        kelly_fraction = max(0, kelly_full * kelly_multiplier)
        max_pct = self.fund_cfg.get("max_position_pct", 0.02)
        kelly_fraction = min(kelly_fraction, max_pct)

        # Slippage-aware scaling: wide spreads mean a larger fraction of our
        # entry cost is immediately lost to the bid/ask gap. Scale position size
        # down linearly as spread grows beyond the threshold.
        # spread_scale=1.0 → no adjustment; spread_scale=0.3 → 30% of normal size.
        # This is separate from the heuristic spread penalty that gates *entry* —
        # this reduces *sizing* so we deploy less capital into illiquid fills.
        if slippage_scale is not None and 0 < slippage_scale < 1.0:
            kelly_fraction *= slippage_scale

        usd = bankroll * kelly_fraction

        # Market depth cap: if position > 15% of avg daily volume, we can't exit
        # without self-impact. Scale down proportionally.
        avg_daily_vol = getattr(self, "_last_avg_daily_vol", None)
        if avg_daily_vol and avg_daily_vol > 0:
            max_depth_ratio = self.scanner_cfg.get("max_depth_ratio", 0.15)
            max_by_depth = avg_daily_vol * max_depth_ratio
            if usd > max_by_depth:
                usd = max_by_depth
                kelly_fraction = usd / bankroll if bankroll > 0 else 0

        min_usd = self.fund_cfg.get("min_position_usd", 1.0)
        return max(usd, min_usd) if kelly_fraction > 0 else 0

    def evaluate_market(self, market: dict, bankroll: float) -> Optional[EdgeEstimate]:
        yes_ask = market.get("yes_ask", 999)
        ceiling = self.scanner_cfg.get("price_ceiling_cents", 3.0)
        floor = self.scanner_cfg.get("price_floor_cents", 0.5)
        if not (floor <= yes_ask <= ceiling):
            return None

        days = self._days_to_resolution(market)
        max_days = self.scanner_cfg.get("max_days_to_resolution", 90)
        min_days = self.scanner_cfg.get("min_days_to_resolution", 1)
        if days is None or not (min_days <= days <= max_days):
            return None

        volume_usd = (market.get("volume") or 0) / 100.0
        if volume_usd < self.scanner_cfg.get("min_volume_usd", 500):
            return None

        implied_prob = yes_ask / 100.0
        ticker = market.get("ticker", "")

        # Claude scoring
        claude_score = None
        edge_category = "unknown"
        claude_rationale = ""
        claude_multiplier = 1.0

        if self.claude_scorer:
            claude_score = self.claude_scorer.score_market(market)
            if claude_score:
                if claude_score.get("skip"):
                    return None
                edge_category = claude_score.get("edge_category", "unknown")
                claude_rationale = claude_score.get("rationale", "")
                claude_multiplier = float(claude_score.get("true_prob_multiplier", 1.0))

        heuristic_mult, heuristic_reasons = self._heuristic_estimate(market, implied_prob)
        drift_data, drift_reasons, drift_mult = self._drift_signals(ticker)

        if self.memory:
            self.memory.record_snapshot(
                ticker=ticker, yes_ask=yes_ask,
                yes_bid=market.get("yes_bid", 0), volume=volume_usd,
                yes_ask_size=market.get("yes_ask_size", 0),
                yes_bid_size=market.get("yes_bid_size", 0),
                open_interest=market.get("open_interest", 0),
            )

        if claude_score:
            combined_multiplier = claude_multiplier * drift_mult * (heuristic_mult ** 0.3)
        else:
            combined_multiplier = heuristic_mult * drift_mult

        # ── Prior shrinkage (fix for LLM overconfidence) ────────────────────────
        # LLMs systematically overestimate tail-risk probabilities. The per-category
        # bias correction fixes this AFTER enough resolutions. Before that, apply
        # a global shrinkage: compress multipliers toward 1.0 by 20% when fewer
        # than 10 resolutions exist in this category. This is a Bayesian prior —
        # "trust the market somewhat until we have our own evidence."
        # Formula: adjusted = 1.0 + (raw - 1.0) * credibility
        n_resolutions = 0
        if self.memory:
            try:
                from resolution_db import get_calibration_multiplier
                calib = get_calibration_multiplier(edge_category)
                # calib returns (mult, n_markets) or just mult — handle both
                n_resolutions = getattr(calib, '__len__', lambda: 0)()
            except Exception:
                pass
        credibility = min(1.0, n_resolutions / 10.0)  # 0→0.0 (fully shrunk), 10→1.0 (trust)
        if combined_multiplier > 1.0:
            combined_multiplier = 1.0 + (combined_multiplier - 1.0) * max(0.80, credibility)

        # Remove the 12% hard cap — it was arbitrary and broke Kelly in both directions.
        # Too low: caps a genuinely 25% mispriced market, undersizing the win.
        # Too high: still enters at 12% when true prob is 0.5%.
        # Kelly formula handles extreme estimates correctly: if prob is too high,
        # Kelly fraction still becomes tiny when edge_ratio < 1.5 gate blocks entry.
        # Soft cap at 35% — above this, something is wrong with the estimate.
        estimated_prob = min(implied_prob * combined_multiplier, 0.35)
        edge_ratio = estimated_prob / implied_prob if implied_prob > 0 else 0

        # ── Position-size vs market depth gate ──────────────────────────────────
        # If our position would represent >15% of recent daily volume, we can't
        # exit without moving the market. Scale size down or skip.
        avg_daily_vol = volume_usd / max(1, drift_data.get("freshness_hours", 24) / 24)
        depth_ratio_limit = self.scanner_cfg.get("max_depth_ratio", 0.15)
        # (actual size check happens after kelly_size; flag for caller)
        self._last_avg_daily_vol = avg_daily_vol  # stored for use in kelly_size below

        min_edge = 1.4 if (claude_score and edge_category in (
            "geopolitical_cascade", "economic_shock", "neglected_binary")) else 1.5

        if edge_ratio < min_edge:
            return None

        reasons = []
        if claude_score and claude_rationale:
            reasons.append(f"[Claude] {claude_rationale}")
        reasons.extend(heuristic_reasons)
        reasons.extend(drift_reasons)

        if not reasons:
            return None

        spread = self._spread_pct(market)

        # Slippage-aware sizing: compute how much of the entry cost is spread.
        # At spread_pct=0.3 (30% spread), we're paying 30% of contract value just
        # to cross the bid/ask. Scale size proportionally below a threshold.
        # Threshold: 0.25 (25% spread) → no penalty. Above that, scale linearly
        # to a floor of 30% size at 100% spread.
        SPREAD_THRESHOLD = 0.25
        SPREAD_FLOOR = 0.30
        if spread <= SPREAD_THRESHOLD:
            slippage_scale = 1.0
        else:
            # Linear interpolation: 1.0 at threshold → SPREAD_FLOOR at 1.0
            excess = (spread - SPREAD_THRESHOLD) / (1.0 - SPREAD_THRESHOLD)
            slippage_scale = max(SPREAD_FLOOR, 1.0 - excess * (1.0 - SPREAD_FLOOR))

        usd = self.kelly_size(estimated_prob, yes_ask, bankroll, slippage_scale=slippage_scale)
        kelly_f = usd / bankroll if bankroll > 0 else 0

        return EdgeEstimate(
            ticker=ticker,
            title=market.get("title", "Unknown"),
            implied_prob=implied_prob,
            estimated_true_prob=estimated_prob,
            edge_ratio=edge_ratio,
            kelly_fraction=kelly_f,
            recommended_usd=usd,
            reasons=reasons,
            days_to_resolution=days,
            volume_usd=volume_usd,
            yes_ask_cents=yes_ask,
            spread_pct=spread,
            edge_category=edge_category,
            claude_rationale=claude_rationale,
            drift_24h=drift_data.get("drift_24h", 0),
            drift_7d=drift_data.get("drift_7d", 0),
            volume_velocity=drift_data.get("volume_velocity", 1.0),
            book_pressure=drift_data.get("book_pressure", 0.5),
            intraday_z=drift_data.get("intraday_z", 0.0),
            freshness_hours=drift_data.get("freshness_hours", 999.0),
            liquidity_decay=drift_data.get("liquidity_decay", 1.0),
        )

    def evaluate_exit(self, position: dict, current_price_cents: float, yes_bid: float = None) -> ExitSignal:
        """
        Tiered exit logic with days-remaining discount:
          Tier 1 (3×): Sell 50% — lock in gains, let rest ride
          Tier 2 (6×): Sell remaining — full exit
          Stop loss (-60%): Hard stop, no averaging down
          Max hold: Exit within max_hold_days of resolution regardless of price

        Days-remaining discount: as resolution approaches, lower the exit bars.
        A 3× gain with 2 days left is worth more certainty than with 20 days left.
        """
        entry = position.get("entry_price_cents", 1)
        ticker = position.get("ticker", "")
        pnl_pct = (current_price_cents - entry) / entry if entry > 0 else 0

        # Check if this position already had tier 1 taken (stored in position)
        tier1_taken = position.get("tier1_taken", False)

        # Days-remaining discount: compress exit thresholds as time runs out.
        # At max_hold_days remaining → full thresholds. At 1 day → 40% of thresholds.
        days_left = position.get("days_to_resolution")
        if days_left is not None and self.max_hold_days > 0:
            days_ratio = max(0.0, min(1.0, days_left / self.max_hold_days))
            # Discount: lerp from 0.4× (1 day left) to 1.0× (max_hold_days+)
            time_discount = 0.4 + 0.6 * days_ratio
        else:
            time_discount = 1.0

        effective_tier1 = self.tier1_mult * time_discount
        effective_tier2 = self.tier2_mult * time_discount

        # ── Position aging penalty ──────────────────────────────────────────────
        # A stale position (aged >50% of max_hold_days with <+20% gain) is burning
        # time value. Lower exit thresholds to trigger earlier exit on deadwood.
        opened_at_str = position.get("opened_at")
        age_days = 0
        if opened_at_str and self.max_hold_days > 0:
            try:
                from datetime import datetime, timezone
                opened_dt = datetime.fromisoformat(opened_at_str.replace("Z", "+00:00"))
                age_days = (datetime.now(timezone.utc) - opened_dt).days
                age_ratio = age_days / self.max_hold_days
                if age_ratio >= 0.5 and pnl_pct < 0.20:
                    # Position is old and going nowhere — lower the bar to exit
                    aging_discount = max(0.65, 1.0 - (age_ratio - 0.5) * 0.7)
                    effective_tier1 *= aging_discount
                    effective_tier2 *= aging_discount
            except Exception:
                pass

        # ── Dead market exit ────────────────────────────────────────────────────
        # A position with <5% total price movement after 20+ days is dead.
        # The aging penalty lowers thresholds, but a truly flat market never
        # reaches tier1. Exit at bid to recycle capital into live opportunities.
        DEAD_MARKET_DAYS = 20
        DEAD_MARKET_MOVE_THRESHOLD = 0.05  # <5% total movement from entry
        if age_days >= DEAD_MARKET_DAYS and abs(pnl_pct) < DEAD_MARKET_MOVE_THRESHOLD:
            bid_price = yes_bid if yes_bid is not None else current_price_cents * 0.7
            bid_price = max(bid_price, 0.5)
            bid_pct = (bid_price - entry) / entry if entry > 0 else 0
            return ExitSignal(
                ticker=ticker, action="stop_loss",
                reason=(
                    f"Dead market: {age_days}d held, only {pnl_pct*100:+.1f}% movement. "
                    f"Exiting at bid {bid_price:.1f}¢ to recycle capital."
                ),
                current_price=bid_price, entry_price=entry,
                pnl_pct=bid_pct, sell_fraction=1.0,
            )

        # ── Invariant guard: tier2 must always exceed tier1 ────────────────────
        # Time discount + aging penalty can compound and push tier2 below tier1,
        # causing the bot to skip partial exits entirely (tier2 fires first at a
        # lower threshold than tier1). Enforce a minimum 0.5× gap.
        effective_tier2 = max(effective_tier2, effective_tier1 + 0.5)

        # ── Trailing stop on big winners ────────────────────────────────────────
        # Once a position has gained >100% (price doubled), we protect gains with
        # a trailing floor: if price retraces >40% from its peak, exit.
        # This locks in at least 60% of peak gains on movers, without triggering
        # early on normal volatility.
        #
        # peak_price is stored on the position dict by bot.py after each price update.
        peak_price = position.get("peak_price_cents")
        if peak_price and peak_price > entry * 2.0:  # Only arm once at >100% gain
            trailing_floor = peak_price * 0.60  # Exit if price drops 40% from peak
            if current_price_cents < trailing_floor:
                trail_pct = (current_price_cents - entry) / entry
                return ExitSignal(
                    ticker=ticker, action="take_profit",
                    reason=(
                        f"Trailing stop: price {current_price_cents:.1f}¢ dropped >40% from "
                        f"peak {peak_price:.1f}¢ — locking in {trail_pct*100:.0f}% gain"
                    ),
                    current_price=current_price_cents, entry_price=entry,
                    pnl_pct=trail_pct, sell_fraction=1.0,
                )

        # Hard stop loss — use bid-side price for honest P&L calculation.
        # The stop triggers on ask-side movement, but we exit at the bid.
        bid_price = yes_bid if yes_bid is not None else current_price_cents
        bid_pnl_pct = (bid_price - entry) / entry if entry > 0 else 0
        if pnl_pct <= self.stop_loss or bid_pnl_pct <= self.stop_loss:
            realistic_pct = min(pnl_pct, bid_pnl_pct)  # show the worse outcome
            return ExitSignal(
                ticker=ticker, action="stop_loss",
                reason=f"Hard stop: {realistic_pct*100:.0f}% loss (ask {current_price_cents}¢, bid {bid_price:.1f}¢, entry {entry}¢)",
                current_price=bid_price, entry_price=entry,
                pnl_pct=realistic_pct, sell_fraction=1.0
            )

        # Tier 2: full exit at effective_tier2×
        if pnl_pct >= (effective_tier2 - 1):
            return ExitSignal(
                ticker=ticker, action="take_profit",
                reason=f"Tier 2 exit: {pnl_pct*100:.0f}% gain — full exit at {current_price_cents}¢"
                       + (f" (time-discounted {effective_tier2:.1f}× target)" if time_discount < 0.95 else ""),
                current_price=current_price_cents, entry_price=entry,
                pnl_pct=pnl_pct, sell_fraction=1.0
            )

        # Tier 1: partial exit at effective_tier1× (only once per position)
        if not tier1_taken and pnl_pct >= (effective_tier1 - 1):
            return ExitSignal(
                ticker=ticker, action="take_profit_partial",
                reason=f"Tier 1 exit: {pnl_pct*100:.0f}% gain — selling 50% at {current_price_cents}¢"
                       + (f" (time-discounted {effective_tier1:.1f}× target)" if time_discount < 0.95 else ""),
                current_price=current_price_cents, entry_price=entry,
                pnl_pct=pnl_pct, sell_fraction=0.5
            )

        # Near resolution: two distinct cases
        #  1. Position has a meaningful gain (≥ tier1 threshold) → lock it in
        #  2. Position is underwater near expiry → exit to recover some capital
        #     rather than hold to 0c resolution
        if days_left is not None and days_left <= self.max_hold_days:
            if pnl_pct >= (effective_tier1 - 1):
                # At or above tier1 gain level with time running out — full exit
                return ExitSignal(
                    ticker=ticker, action="take_profit",
                    reason=f"Resolution in {days_left}d — taking {pnl_pct*100:.0f}% gain (≥tier1 target)",
                    current_price=current_price_cents, entry_price=entry,
                    pnl_pct=pnl_pct, sell_fraction=1.0
                )
            elif pnl_pct < -0.20 and days_left <= 3:
                # Losing position within 3 days of expiry — cut loss, recover bid price
                bid_exit = yes_bid if yes_bid is not None else current_price_cents * 0.6
                bid_exit = max(bid_exit, 0.5)
                bid_pct = (bid_exit - entry) / entry if entry > 0 else pnl_pct
                return ExitSignal(
                    ticker=ticker, action="stop_loss",
                    reason=f"Expiry in {days_left}d, down {pnl_pct*100:.0f}% — exit to recover {bid_exit:.1f}¢ vs 0¢ at resolution",
                    current_price=bid_exit, entry_price=entry,
                    pnl_pct=bid_pct, sell_fraction=1.0
                )

        return ExitSignal(
            ticker=ticker, action="hold",
            reason=f"Holding at {current_price_cents}¢ (entry {entry}¢, {pnl_pct*100:+.0f}%)",
            current_price=current_price_cents, entry_price=entry,
            pnl_pct=pnl_pct, sell_fraction=0.0
        )
