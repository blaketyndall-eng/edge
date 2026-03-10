"""
Potential Engine
The core decision brain of v3. Scores each market on POTENTIAL — not just
current edge, but future upside given the full intelligence web:

  Potential Score = f(
    base_kelly_edge,          # Current price vs estimated true prob
    cascade_proximity,        # How close is this to a recently-moved upstream node?
    news_recency_signal,      # Has relevant news broken in the last N hours?
    cross_market_arb,         # Is Polymarket pricing this higher?
    calibration_multiplier,   # What does history say about this category?
    resolution_timing,        # Is there a known trigger event approaching?
    drift_momentum,           # Is volume building or fading?
  )

  Moderated by intelligence web:
    - High news relevance → boost potential
    - Cascade upstream moved → strong boost
    - Cross-market arb confirmed → maximum boost (near-certain edge)
    - Historical category underpriced → multiplier from calibration DB
    - Falling knife pattern → suppress potential
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class PotentialScore:
    ticker: str
    title: str
    total_score: float                  # 0.0 - 10.0 composite score
    recommended_usd: float
    edge_ratio: float
    components: dict = field(default_factory=dict)  # Component scores for dashboard
    signals: list = field(default_factory=list)     # Human-readable signal list
    action: str = "watch"               # "buy", "strong_buy", "watch", "skip"
    yes_ask_cents: float = 0.0
    estimated_true_prob: float = 0.0
    implied_prob: float = 0.0
    edge_category: str = "unknown"
    cascade_path: str = ""
    arb_spread: float = 0.0
    calibration_mult: float = 1.0
    news_titles: list = field(default_factory=list)
    side: str = "yes"    # "yes" or "no" — which contract side to buy
    days_to_resolution: int = 0


class PotentialEngine:
    """
    Synthesizes all intelligence web signals into a single Potential Score
    per market, then recommends action and position size.
    """

    def __init__(self, config: dict, edge_engine, correlation_graph=None,
                 news_monitor_fn=None, polymarket_bridge=None, resolution_db=None,
                 event_calendar=None, specialist_registry=None):
        self.cfg = config
        self.edge_engine = edge_engine
        self.graph = correlation_graph
        self.get_recent_news = news_monitor_fn
        self.poly_bridge = polymarket_bridge
        self.resolution_db = resolution_db
        self.event_calendar = event_calendar
        self.specialist_registry = specialist_registry   # SpecialistRegistry — all domain specialists
        self.scanner_cfg = config.get("scanner", {})
        self.fund_cfg = config.get("funds", {})

    # Category keyword sets — broader than title word overlap, catches synonyms/context
    _CATEGORY_KEYWORDS = {
        "geopolitical_cascade": [
            "war","conflict","invasion","military","troops","sanction","nuclear",
            "missile","attack","coup","ceasefire","nato","treaty","airstrike",
            "escalation","offensive","border","ally","weapon","drone",
        ],
        "economic_shock": [
            "fed","federal reserve","rate","inflation","cpi","recession","gdp",
            "unemployment","default","debt","treasury","tariff","trade","bank",
            "failure","fdic","oil","supply","stagflation","yield","bond","dollar",
        ],
        "scientific_regulatory": [
            "fda","approval","drug","vaccine","trial","regulation","antitrust",
            "court","ruling","ban","legislation","sec","lawsuit","indictment",
            "policy","oversight","agency","permit","license",
        ],
        "political_wildcard": [
            "election","poll","candidate","impeach","resign","president",
            "prime minister","vote","congress","senate","parliament",
            "assassination","scandal","leak","cabinet","coalition","majority",
        ],
        "neglected_binary": [
            "announce","confirm","sign","launch","release","publish","declare",
            "reveal","disclose","report","record","milestone","achieve",
        ],
    }

    def _news_relevance_score(self, market_title: str, news_title: str, category: str) -> float:
        """
        Hybrid relevance: category keyword match + meaningful token overlap.
        More robust than pure word overlap — catches 'Fed holds rates' matching
        'Will the Federal Reserve raise rates?' without requiring exact word matches.
        """
        # 1. Category keyword hit in news headline
        keywords = self._CATEGORY_KEYWORDS.get(category, [])
        kw_hits = sum(1 for k in keywords if k in news_title)
        kw_score = min(kw_hits / max(len(keywords) * 0.15, 1), 1.0)  # Normalize

        # 2. Meaningful token overlap (tokens > 4 chars, avoid stop words)
        stop = {"will","that","this","with","from","have","been","were","they",
                "their","would","could","should","about","which","there","when"}
        m_tokens = {w for w in market_title.split() if len(w) > 4 and w not in stop}
        n_tokens = {w for w in news_title.split() if len(w) > 4 and w not in stop}
        if m_tokens:
            token_overlap = len(m_tokens & n_tokens) / len(m_tokens)
        else:
            token_overlap = 0.0

        # 3. Named entity proxy: capitalized words (country names, people, orgs)
        m_caps = {w.lower() for w in market_title.split() if w[0].isupper() and len(w) > 2}
        n_caps = {w.lower() for w in news_title.split() if w[0].isupper() and len(w) > 2}
        entity_overlap = len(m_caps & n_caps) / max(len(m_caps), 1) if m_caps else 0.0

        # Weighted composite — entity overlap weighted highest (specific), then tokens, then category kw
        return round(entity_overlap * 0.5 + token_overlap * 0.3 + kw_score * 0.2, 3)

    def score_market(self, market: dict, bankroll: float,
                     all_market_prices: dict[str, float] = None,
                     recent_movements: list[dict] = None) -> Optional[PotentialScore]:
        """
        Full potential scoring of a single market.
        Returns PotentialScore or None if market should be skipped.
        """
        ticker = market.get("ticker", "")
        yes_ask = market.get("yes_ask", 999)

        # Gate: must pass basic price filter
        ceiling = self.scanner_cfg.get("price_ceiling_cents", 3.0)
        floor = self.scanner_cfg.get("price_floor_cents", 0.5)
        if not (floor <= yes_ask <= ceiling):
            return None

        components = {}
        signals = []
        implied_prob = yes_ask / 100.0

        # ── 1. Base Edge Score (from EdgeEngine) ────────────────────────────────
        base_estimate = self.edge_engine.evaluate_market(market, bankroll)
        if base_estimate is None:
            base_edge_score = 0.0
            estimated_true_prob = implied_prob
            edge_ratio = 1.0
            edge_category = "unknown"
            claude_rationale = ""
        else:
            edge_ratio = base_estimate.edge_ratio
            estimated_true_prob = base_estimate.estimated_true_prob
            edge_category = base_estimate.edge_category
            claude_rationale = base_estimate.claude_rationale
            # Normalize edge ratio to 0-3 score
            base_edge_score = min((edge_ratio - 1.0) * 1.5, 3.0)
            if claude_rationale:
                signals.append(f"[Claude] {claude_rationale}")

        components["base_edge"] = round(base_edge_score, 2)

        # ── 1b. Specialist Registry Override ───────────────────────────────────
        # Query all domain specialists. If one fires with high confidence,
        # its probability estimate replaces Claude's. If medium confidence,
        # it's blended. All specialist signals are appended.
        specialist_score = 0.0
        specialist_result = None
        if self.specialist_registry:
            try:
                specialist_result = self.specialist_registry.query(market)
                primary = specialist_result.get("primary")
                if primary:
                    # Adjust estimated_true_prob with specialist signal
                    if specialist_result.get("multiplier_override"):
                        # High-confidence override: replace Claude's multiplier
                        new_mult = specialist_result["multiplier_override"]
                        estimated_true_prob = implied_prob * new_mult
                        edge_ratio = new_mult
                        signals.append(
                            f"[{primary.specialist_name} OVERRIDE] "
                            f"prob={primary.adjusted_prob*100:.1f}% "
                            f"(×{new_mult:.2f}x) conf={primary.confidence}"
                        )
                    else:
                        # Blend specialist with Claude
                        blended = primary.blend_with_claude(edge_ratio)
                        estimated_true_prob = implied_prob * blended
                        edge_ratio = blended
                        signals.append(
                            f"[{primary.specialist_name}] blended mult={blended:.2f}x"
                        )

                    # Specialist score component (0-2.0) based on multiplier delta
                    specialist_score = min((edge_ratio - 1.0) * 1.0, 2.0)
                    signals.extend(specialist_result.get("extra_signals", [])[:3])
            except Exception as e:
                logger.debug(f"Specialist registry error: {e}")

        components["specialist"] = round(specialist_score, 2)

        # ── 2. Calibration Multiplier ───────────────────────────────────────────
        calib_mult = 1.0
        calib_score = 0.0
        if self.resolution_db:
            calib_mult = self.resolution_db.get_calibration_multiplier(edge_category)
            if calib_mult > 1.2:
                calib_score = min((calib_mult - 1.0) * 2.0, 1.5)
                signals.append(f"Historical calibration: {edge_category} underpriced {(calib_mult-1)*100:.0f}% historically")
            elif calib_mult < 0.8:
                calib_score = -0.5
                signals.append(f"Historical calibration: {edge_category} tends to be OVERPRICED")

        components["calibration"] = round(calib_score, 2)
        # Cap at 15% — above this, the market is egregiously wrong, not sub-3¢ tail risk
        estimated_true_prob = min(estimated_true_prob * calib_mult, 0.15)

        # ── 3. Cascade Signal ───────────────────────────────────────────────────
        cascade_score = 0.0
        cascade_path = ""
        if self.graph and recent_movements and all_market_prices:
            for movement in recent_movements:
                mispricings = self.graph.get_downstream_mispricings(
                    movement["ticker"], movement["pct_change"], all_market_prices
                )
                for m in mispricings:
                    if m["ticker"] == ticker:
                        path_weight = m["path_weight"]
                        upstream_change = abs(m["upstream_change_pct"])
                        cascade_score = min(path_weight * (upstream_change / 20.0) * 2.0, 2.5)
                        cascade_path = m["cascade_path"]
                        signals.append(
                            f"CASCADE: {m['upstream_mover']} moved {m['upstream_change_pct']:+.0f}% "
                            f"→ suggests {ticker} {m['adjustment_pct']:+.0f}% repricing "
                            f"(path weight {path_weight:.2f})"
                        )
                        break

        components["cascade"] = round(cascade_score, 2)

        # ── 4. News Signal ──────────────────────────────────────────────────────
        news_score = 0.0
        news_titles = []
        if self.get_recent_news:
            try:
                import math as _math
                recent_news = self.get_recent_news(hours=4, category=edge_category)
                high_relevance = [n for n in recent_news if n.get("relevance_score", 0) >= 0.4]

                if high_relevance:
                    market_title_lower = (market.get("title") or "").lower()
                    now_ts = datetime.now(timezone.utc).timestamp()
                    for news in high_relevance[:15]:
                        score_val = self._news_relevance_score(
                            market_title_lower, news["title"].lower(), edge_category
                        )
                        if score_val > 0.15:
                            # Exponential freshness decay: half-life ~35 minutes
                            # age_hours=0 → mult=1.0; age_hours=1 → mult≈0.30; age_hours=2 → mult≈0.09
                            pub_ts = news.get("published_ts") or now_ts
                            age_hours = (now_ts - pub_ts) / 3600.0
                            freshness_mult = _math.exp(-2.0 * age_hours)
                            decayed_val = score_val * news.get("relevance_score", 0.5) * freshness_mult
                            news_score = min(news_score + decayed_val, 2.0)
                            if decayed_val > 0.05:
                                news_titles.append(news["title"])

                    if news_score > 0:
                        signals.append(f"Recent news ({len(news_titles)} articles): {news_titles[0][:80]}")
            except Exception as e:
                logger.debug(f"News signal error: {e}")

        components["news"] = round(news_score, 2)

        # ── 5. Cross-Market Arb Signal ──────────────────────────────────────────
        arb_score = 0.0
        arb_spread = 0.0
        arb_side_override = None  # Set if reverse arb demands NO side
        if self.poly_bridge:
            try:
                arbs = self.poly_bridge.get_stats()  # Quick stats check
                # Check recent arb DB for this ticker
                from polymarket_bridge import get_recent_arbs
                recent_arbs = get_recent_arbs(hours=6)
                for arb in recent_arbs:
                    if arb.get("kalshi_ticker") == ticker:
                        arb_spread = arb["spread_cents"]
                        arb_type = arb.get("arb_type", "buy_yes")
                        arb_score = min(arb_spread * 0.8, 3.0)  # Up to 3 pts for large spread
                        if arb_type == "buy_no":
                            # Reverse arb: Kalshi overpriced vs Poly → buy NO
                            arb_side_override = "no"
                            signals.append(
                                f"REVERSE ARB (buy NO): Kalshi {arb['kalshi_price']:.1f}¢ "
                                f"vs Poly {arb['poly_price']:.1f}¢ "
                                f"(Kalshi overpriced by {arb_spread:.1f}¢ — buy NO)"
                            )
                        else:
                            signals.append(
                                f"CROSS-MARKET ARB: Polymarket prices at {arb['poly_price']:.1f}¢ "
                                f"vs Kalshi {arb['kalshi_price']:.1f}¢ (+{arb_spread:.1f}¢ spread)"
                            )
                        break
            except Exception as e:
                logger.debug(f"Arb signal error: {e}")

        components["arb"] = round(arb_score, 2)

        # ── 6. Momentum / Drift Score ───────────────────────────────────────────
        drift_score = 0.0
        if base_estimate:
            vel = base_estimate.volume_velocity
            drift = base_estimate.drift_24h
            if vel > 2.0:
                drift_score = min((vel - 1.0) * 0.5, 1.0)
                signals.append(f"Volume momentum: {vel:.1f}× activity surge")
            if drift < -0.5:
                drift_score -= 0.5  # Penalize falling knives

        components["momentum"] = round(drift_score, 2)

        # ── 7. Resolution Timing Bonus ──────────────────────────────────────────
        timing_score = 0.0
        days = None
        if base_estimate:
            days = base_estimate.days_to_resolution
            if 1 <= days <= 3:
                timing_score = 1.0
                signals.append(f"Imminent resolution: {days} days")
            elif 4 <= days <= 14:
                timing_score = 0.5
            elif days > 60:
                timing_score = -0.3  # Opportunity cost penalty

        components["timing"] = round(timing_score, 2)

        # ── 8. Event Calendar Signal ────────────────────────────────────────────
        event_score = 0.0
        if self.event_calendar:
            try:
                cal = self.event_calendar.get_timing_boost(
                    market.get("title", ""), days
                )
                if cal["boost"] > 0:
                    event_score = min(cal["boost"], 1.5)
                    signals.append(
                        f"Event window: {cal['event_name']} "
                        f"({cal['days_to_event']}d away)"
                    )
            except Exception as e:
                logger.debug(f"Event calendar error: {e}")

        components["event"] = round(event_score, 2)


        # ── 9. Specialist side override ─────────────────────────────────────────────────
        # NOTE: specialist_score was already computed and written to
        # components["specialist"] in block 1b above (specialist_registry).
        # This block only extracts the trade-side override (yes/no) from the
        # same specialist_result. Do NOT reset specialist_score here.
        specialist_side_override = None
        if specialist_result:
            primary_sig = specialist_result.get("primary")
            if primary_sig and getattr(primary_sig, "side", None) in ("yes", "no"):
                specialist_side_override = primary_sig.side

        # ── Composite Score ─────────────────────────────────────────────────────
        total = (
            base_edge_score * 1.5 +     # Weighted heaviest
            cascade_score * 1.3 +
            arb_score * 1.4 +           # Near-certain edge, weight highly
            news_score * 0.8 +
            calib_score * 0.7 +
            drift_score * 0.6 +
            timing_score * 0.5 +
            event_score * 0.9 +         # Event calendar
            specialist_score * 2.0      # Specialist agents — highest weight, near-certain edge
        )
        total = max(0.0, round(total, 2))

        # Gate: must have some meaningful signal
        if total < 1.0 and arb_score == 0:
            return None

        # ── Action Decision ─────────────────────────────────────────────────────
        if arb_spread > 1.5 or total >= 6.0:
            action = "strong_buy"
        elif total >= 3.5:
            action = "buy"
        elif total >= 2.0:
            action = "watch"
        else:
            action = "skip"

        # ── Position Sizing (boosted by potential score) ────────────────────────
        base_usd = self.edge_engine.kelly_size(estimated_true_prob, yes_ask, bankroll) if base_estimate else 1.0
        potential_multiplier = 1.0 + (total / 10.0)  # Up to 2× Kelly for max potential
        if action == "strong_buy":
            potential_multiplier *= 1.5
        recommended_usd = min(
            base_usd * potential_multiplier,
            bankroll * self.fund_cfg.get("max_position_pct", 0.02) * 2  # Allow up to 2× max for strong buys
        )

        # Side override priority: specialist > arb > market default
        final_side = specialist_side_override or arb_side_override or market.get("side", "yes")

        # High-conviction NO signals (specialist or reverse arb) bypass normal score gate
        if ((specialist_side_override == "no" and specialist_score >= 3.0) or
                (arb_side_override == "no" and arb_score >= 2.0)):
            action = "strong_buy" if specialist_score >= 6.0 else "buy"

        return PotentialScore(
            ticker=ticker,
            title=market.get("title", "Unknown"),
            total_score=total,
            recommended_usd=round(recommended_usd, 2),
            edge_ratio=round(edge_ratio, 2),
            components=components,
            signals=signals,
            action=action,
            yes_ask_cents=yes_ask,
            estimated_true_prob=round(estimated_true_prob, 4),
            implied_prob=round(implied_prob, 4),
            edge_category=edge_category,
            cascade_path=cascade_path,
            arb_spread=arb_spread,
            calibration_mult=calib_mult,
            news_titles=news_titles,
            side=final_side,
            days_to_resolution=days or 0,
        )

    def rank_markets(self, markets: list[dict], bankroll: float,
                     all_market_prices: dict[str, float] = None,
                     recent_movements: list[dict] = None) -> list[PotentialScore]:
        """Score and rank all markets by potential. Returns sorted list."""
        scores = []
        for market in markets:
            try:
                score = self.score_market(market, bankroll, all_market_prices, recent_movements)
                if score and score.action != "skip":
                    scores.append(score)
            except Exception as e:
                logger.debug(f"Scoring error for {market.get('ticker')}: {e}")

        return sorted(scores, key=lambda s: s.total_score, reverse=True)
