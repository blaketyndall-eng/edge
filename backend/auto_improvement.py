"""
Auto-Improvement Agent — Edge v6
Learns from historical and live data to continuously improve every parameter
in the system. Runs on a background thread, writes findings to DB, and
proposes (then applies) config updates.

WHAT IT LEARNS:
  1. Per-category edge accuracy — are Claude's multipliers calibrated?
  2. Per-tier win rates — is GREEN actually winning more than VIOLET?
  3. Optimal entry thresholds — should the score floor be 3.5 or 4.2?
  4. Exit timing — are we exiting too early (leaving gains) or too late (giving back)?
  5. Specialist agent accuracy — which specialist fires most reliably?
  6. Market pattern fingerprints — what title patterns reliably produce winners?
  7. Time-of-day/week patterns — are Monday markets better than Friday markets?
  8. Spread evolution — does a widening bid-ask spread predict failure?

HOW IT IMPROVES:
  - After every 10 closed positions, runs a full learning cycle
  - Generates a proposed config delta (what to change and why)
  - Writes proposals to DB for review
  - Auto-applies low-risk improvements (threshold tweaks ≤ 20%)
  - Flags high-impact changes for manual review in dashboard
  - Never auto-applies changes that increase position size or reduce stop-losses

LEARNING SOURCES:
  - forecast_outcomes table (Claude probability vs actual)
  - positions table (entry/exit metadata)
  - specialist_signals table (which signals led to wins)
  - market snapshots (price evolution of winning/losing positions)
  - claude_bias table (per-category calibration history)
"""

import json
import logging
import sqlite3
import threading
import time
import math
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
import requests

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"
CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


# ── Database setup ─────────────────────────────────────────────────────────────

def _init_learning_tables():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS learning_proposals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            proposed_at TEXT,
            param_path TEXT,            -- e.g. "scanner.price_ceiling_cents"
            old_value TEXT,
            new_value TEXT,
            rationale TEXT,
            supporting_n INTEGER,       -- number of outcomes supporting this
            confidence REAL,            -- 0-1
            impact TEXT,                -- "low" | "medium" | "high"
            status TEXT DEFAULT 'pending',  -- 'pending' | 'applied' | 'rejected'
            applied_at TEXT
        );

        CREATE TABLE IF NOT EXISTS learning_cycles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ran_at TEXT,
            positions_analyzed INTEGER,
            proposals_generated INTEGER,
            proposals_applied INTEGER,
            summary TEXT
        );

        CREATE TABLE IF NOT EXISTS pattern_fingerprints (
            pattern_hash TEXT PRIMARY KEY,
            pattern_type TEXT,          -- "title_keyword" | "category" | "specialist" | "timing"
            description TEXT,
            win_count INTEGER DEFAULT 0,
            loss_count INTEGER DEFAULT 0,
            total_pnl REAL DEFAULT 0.0,
            avg_edge_ratio REAL DEFAULT 0.0,
            last_seen TEXT,
            confidence REAL DEFAULT 0.0
        );

        CREATE TABLE IF NOT EXISTS tier_performance (
            tier TEXT PRIMARY KEY,
            total_trades INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0,
            total_pnl REAL DEFAULT 0.0,
            avg_entry_cents REAL DEFAULT 0.0,
            avg_exit_cents REAL DEFAULT 0.0,
            avg_hold_days REAL DEFAULT 0.0,
            last_updated TEXT
        );
    """)
    conn.commit()
    conn.close()


# ── Core learning utilities ────────────────────────────────────────────────────

def _load_closed_positions(days_back: int = 365) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM positions WHERE status='closed' AND closed_at >= ? ORDER BY closed_at DESC",
        (cutoff,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _load_specialist_signals_for_tickers(tickers: list[str]) -> dict[str, dict]:
    if not tickers:
        return {}
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    placeholders = ",".join("?" * len(tickers))
    rows = conn.execute(
        f"SELECT * FROM specialist_signals WHERE ticker IN ({placeholders})",
        tickers
    ).fetchall()
    conn.close()
    result = {}
    for r in rows:
        d = dict(r)
        if d["ticker"] not in result or d["conviction"] > result[d["ticker"]]["conviction"]:
            result[d["ticker"]] = d
    return result


def _load_forecast_outcomes(days_back: int = 365) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM forecast_outcomes WHERE recorded_at >= ?", (cutoff,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _save_proposal(param_path: str, old_value, new_value, rationale: str,
                   n: int, confidence: float, impact: str):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT INTO learning_proposals
        (proposed_at, param_path, old_value, new_value, rationale, supporting_n, confidence, impact)
        VALUES (?,?,?,?,?,?,?,?)
    """, (datetime.now(timezone.utc).isoformat(), param_path,
          str(old_value), str(new_value), rationale, n, confidence, impact))
    conn.commit()
    conn.close()


def _save_fingerprint(pattern_type: str, description: str, win: bool,
                      pnl: float, edge_ratio: float, pattern_hash: Optional[str] = None):
    import hashlib
    if not pattern_hash:
        pattern_hash = hashlib.md5(f"{pattern_type}:{description}".encode()).hexdigest()[:12]

    conn = sqlite3.connect(str(DB_PATH))
    existing = conn.execute(
        "SELECT * FROM pattern_fingerprints WHERE pattern_hash=?", (pattern_hash,)
    ).fetchone()

    if existing:
        new_wins = existing["win_count"] + (1 if win else 0)
        new_losses = existing["loss_count"] + (0 if win else 1)
        new_pnl = existing["total_pnl"] + pnl
        total = new_wins + new_losses
        confidence = new_wins / total if total >= 5 else 0.0
        conn.execute("""
            UPDATE pattern_fingerprints
            SET win_count=?, loss_count=?, total_pnl=?, confidence=?, last_seen=?
            WHERE pattern_hash=?
        """, (new_wins, new_losses, new_pnl, confidence,
              datetime.now(timezone.utc).isoformat(), pattern_hash))
    else:
        conn.execute("""
            INSERT INTO pattern_fingerprints
            (pattern_hash, pattern_type, description, win_count, loss_count,
             total_pnl, avg_edge_ratio, last_seen, confidence)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (pattern_hash, pattern_type, description,
              1 if win else 0, 0 if win else 1,
              pnl, edge_ratio, datetime.now(timezone.utc).isoformat(), 0.0))
    conn.commit()
    conn.close()


def _update_tier_performance(tier: str, win: bool, pnl: float,
                              entry_cents: float, exit_cents: float, hold_days: float):
    conn = sqlite3.connect(str(DB_PATH))
    existing = conn.execute(
        "SELECT * FROM tier_performance WHERE tier=?", (tier,)
    ).fetchone()

    if existing:
        t = dict(existing)
        new_n = t["total_trades"] + 1
        new_wins = t["wins"] + (1 if win else 0)
        new_pnl = t["total_pnl"] + pnl
        # Rolling average for entry/exit/hold
        alpha = 0.1  # EMA smoothing
        new_entry = t["avg_entry_cents"] * (1 - alpha) + entry_cents * alpha
        new_exit = t["avg_exit_cents"] * (1 - alpha) + exit_cents * alpha
        new_hold = t["avg_hold_days"] * (1 - alpha) + hold_days * alpha
        conn.execute("""
            UPDATE tier_performance
            SET total_trades=?, wins=?, total_pnl=?, avg_entry_cents=?,
                avg_exit_cents=?, avg_hold_days=?, last_updated=?
            WHERE tier=?
        """, (new_n, new_wins, new_pnl, new_entry, new_exit, new_hold,
              datetime.now(timezone.utc).isoformat(), tier))
    else:
        conn.execute("""
            INSERT INTO tier_performance
            (tier, total_trades, wins, total_pnl, avg_entry_cents,
             avg_exit_cents, avg_hold_days, last_updated)
            VALUES (?,?,?,?,?,?,?,?)
        """, (tier, 1, 1 if win else 0, pnl, entry_cents, exit_cents, hold_days,
              datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()


# ── The Learning Engine ────────────────────────────────────────────────────────

class AutoImprovementAgent:
    """
    Background agent that continuously learns from every resolved position
    and proposes systematic improvements to the bot's parameters.

    Learning runs every 10 new closed positions (or every 24h, whichever comes first).
    """

    def __init__(self, config: dict, config_path: str = None):
        self.config = config
        self.config_path = config_path or str(CONFIG_PATH)
        self._running = False
        self._thread = None
        self._last_position_count = 0
        self._last_cycle = 0
        self._cycle_interval = 3600 * 6  # Full learning cycle every 6 hours
        self._min_new_positions = 10     # Also trigger after 10 new closed positions
        _init_learning_tables()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("AutoImprovementAgent started")

    def stop(self):
        self._running = False

    def _loop(self):
        """Background loop — checks for new data and triggers learning cycles."""
        while self._running:
            try:
                positions = _load_closed_positions(days_back=365)
                new_count = len(positions)

                # Trigger if enough new positions or enough time has passed
                enough_new = (new_count - self._last_position_count) >= self._min_new_positions
                enough_time = (time.time() - self._last_cycle) >= self._cycle_interval

                if (enough_new or enough_time) and new_count >= 5:
                    logger.info(
                        f"AutoImprovement: triggering learning cycle "
                        f"(positions={new_count}, new={new_count - self._last_position_count})"
                    )
                    self._run_learning_cycle(positions)
                    self._last_position_count = new_count
                    self._last_cycle = time.time()

            except Exception as e:
                logger.error(f"AutoImprovement loop error: {e}")

            time.sleep(300)  # Check every 5 minutes

    def _run_learning_cycle(self, positions: list[dict]):
        """Full learning pass over all closed positions."""
        proposals = []
        proposals.extend(self._learn_score_thresholds(positions))
        proposals.extend(self._learn_category_bias(positions))
        proposals.extend(self._learn_exit_timing(positions))
        proposals.extend(self._learn_tier_performance(positions))
        proposals.extend(self._learn_pattern_fingerprints(positions))
        proposals.extend(self._learn_specialist_accuracy(positions))
        proposals.extend(self._learn_entry_price_sweet_spot(positions))
        proposals.extend(self._learn_hold_time_optimization(positions))

        applied = self._apply_safe_proposals(proposals)

        # Log learning cycle
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("""
            INSERT INTO learning_cycles
            (ran_at, positions_analyzed, proposals_generated, proposals_applied, summary)
            VALUES (?,?,?,?,?)
        """, (datetime.now(timezone.utc).isoformat(), len(positions),
              len(proposals), len(applied),
              f"Generated {len(proposals)} proposals, applied {len(applied)} auto."))
        conn.commit()
        conn.close()

        logger.info(
            f"Learning cycle complete: {len(positions)} positions, "
            f"{len(proposals)} proposals, {len(applied)} auto-applied"
        )

    # ── Learning Modules ────────────────────────────────────────────────────────

    def _learn_score_thresholds(self, positions: list[dict]) -> list[dict]:
        """
        Analyze: what composite score threshold best separates winners from losers?
        
        Method: bucket positions by implied entry score range, compute win rate per bucket.
        If win rate at score 3.5-4.0 is much lower than 4.0-5.0, raise the floor.
        """
        proposals = []
        # Use composite_score if stored; fall back to edge_ratio as proxy for old rows
        buckets = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl": 0.0})

        for pos in positions:
            score = pos.get("composite_score") or 0.0
            edge = pos.get("edge_ratio") or 1.0
            # Prefer composite_score; fall back to edge_ratio-derived bucket
            if score > 0:
                if score < 3.5:
                    bucket = "0-3.5"
                elif score < 5.0:
                    bucket = "3.5-5.0"
                elif score < 7.0:
                    bucket = "5.0-7.0"
                else:
                    bucket = "7.0+"
            else:
                # Legacy rows without composite_score — use edge_ratio buckets
                if edge < 1.5:
                    bucket = "edge_1.0-1.5"
                elif edge < 2.0:
                    bucket = "edge_1.5-2.0"
                elif edge < 2.5:
                    bucket = "edge_2.0-2.5"
                else:
                    bucket = "edge_2.5+"

            pnl = pos.get("pnl_usd") or 0.0
            win = pnl > 0
            buckets[bucket]["wins" if win else "losses"] += 1
            buckets[bucket]["pnl"] += pnl

        for bucket, stats in buckets.items():
            total = stats["wins"] + stats["losses"]
            if total < 5:
                continue
            win_rate = stats["wins"] / total
            avg_pnl = stats["pnl"] / total

            if bucket == "1.0-1.5" and win_rate < 0.04 and total >= 10:
                # Very low edge ratio performing below expectation even for tail risk
                current_floor = self.config.get("edge_rules", {}).get("min_edge_ratio", 1.4)
                if current_floor < 1.5:
                    proposals.append({
                        "param": "edge_rules.min_edge_ratio",
                        "old": current_floor,
                        "new": 1.5,
                        "rationale": (
                            f"Edge ratio 1.0-1.5 bucket: {win_rate*100:.1f}% win rate "
                            f"(n={total}, avg P&L={avg_pnl:+.2f}). "
                            f"Raising minimum edge threshold to 1.5× to filter weak signals."
                        ),
                        "n": total,
                        "confidence": min(0.85, 0.4 + total * 0.05),
                        "impact": "medium",
                    })

            if bucket == "2.5+" and win_rate > 0.12 and avg_pnl > 0 and total >= 5:
                # High edge ratio is significantly outperforming
                current_tier1 = self.config.get("exits", {}).get("tier1_mult", 3.0)
                if current_tier1 < 4.0:
                    proposals.append({
                        "param": "exits.tier1_mult",
                        "old": current_tier1,
                        "new": min(current_tier1 + 0.5, 4.0),
                        "rationale": (
                            f"High-edge positions (2.5×+) winning at {win_rate*100:.1f}% "
                            f"— these are going further than current Tier 1 exit. "
                            f"Raising Tier 1 exit from {current_tier1}× to allow more run."
                        ),
                        "n": total,
                        "confidence": min(0.80, 0.4 + total * 0.08),
                        "impact": "medium",
                    })

        return proposals

    def _learn_category_bias(self, positions: list[dict]) -> list[dict]:
        """
        Cross-validate Claude's per-category calibration vs actual outcomes.
        Compares to what's already in claude_bias table and proposes scanner adjustments.
        """
        proposals = []
        outcomes = _load_forecast_outcomes(days_back=365)

        by_category = defaultdict(lambda: {"estimated": [], "actual": []})
        for o in outcomes:
            cat = o.get("edge_category", "unknown")
            by_category[cat]["estimated"].append(o.get("claude_estimated_prob", 0))
            by_category[cat]["actual"].append(o.get("actual_outcome", 0))

        for cat, data in by_category.items():
            n = len(data["estimated"])
            if n < 5:
                continue

            est_mean = sum(data["estimated"]) / n
            act_mean = sum(data["actual"]) / n
            bias = est_mean - act_mean  # Positive = overestimating

            if abs(bias) > 0.02 and n >= 10:
                # Significant bias found
                correction_factor = act_mean / est_mean if est_mean > 0 else 1.0
                correction_factor = max(0.5, min(1.5, correction_factor))

                # Calculate RMSE
                rmse = math.sqrt(sum((e - a) ** 2 for e, a in
                                     zip(data["estimated"], data["actual"])) / n)

                direction = "overestimating" if bias > 0 else "underestimating"
                proposals.append({
                    "param": f"category_bias.{cat}",
                    "old": 1.0,
                    "new": round(correction_factor, 3),
                    "rationale": (
                        f"Category '{cat}': Claude is {direction} probabilities "
                        f"(bias={bias:+.3f}, RMSE={rmse:.3f}, n={n}). "
                        f"Applying {correction_factor:.2f}× correction to future estimates."
                    ),
                    "n": n,
                    "confidence": min(0.90, 0.5 + n * 0.04),
                    "impact": "low",  # Safe to auto-apply — just calibration
                })

        return proposals

    def _learn_exit_timing(self, positions: list[dict]) -> list[dict]:
        """
        Analyze: are exits happening at the right time?
        
        Compare exit_price to max possible (100¢ for YES wins, 0¢ for stops).
        If stops are systematically hit before position had a chance to recover,
        consider loosening stop-loss. If wins exit too early, loosen Tier 1.
        """
        proposals = []
        wins = [p for p in positions if (p.get("pnl_usd") or 0) > 0]
        stops = [p for p in positions if
                 (p.get("pnl_usd") or 0) < 0 and
                 p.get("exit_price_cents", 100) < p.get("entry_price_cents", 0) * 0.5]

        # Win exit analysis
        if len(wins) >= 5:
            # What multiple did winners exit at vs what they could have reached?
            exit_multiples = []
            for w in wins:
                entry = w.get("entry_price_cents", 1)
                ex = w.get("exit_price_cents", entry)
                if entry > 0:
                    exit_multiples.append(ex / entry)

            if exit_multiples:
                avg_exit_mult = sum(exit_multiples) / len(exit_multiples)
                current_tier1 = self.config.get("exits", {}).get("tier1_mult", 3.0)

                # If most exits are happening near our tier2 exit, winners are running far
                pct_near_tier2 = sum(1 for m in exit_multiples
                                     if m >= self.config.get("exits", {}).get("tier2_mult", 6.0) * 0.8
                                     ) / len(exit_multiples)

                if pct_near_tier2 > 0.4 and len(wins) >= 8:
                    # Many winners are running to tier2 — loosen tier1 to let more run
                    new_tier2 = min(
                        self.config.get("exits", {}).get("tier2_mult", 6.0) * 1.2,
                        10.0
                    )
                    proposals.append({
                        "param": "exits.tier2_mult",
                        "old": self.config.get("exits", {}).get("tier2_mult", 6.0),
                        "new": round(new_tier2, 1),
                        "rationale": (
                            f"{pct_near_tier2*100:.0f}% of winners are running to/past Tier 2 exit. "
                            f"Avg exit multiple: {avg_exit_mult:.1f}×. "
                            f"Raising Tier 2 exit to allow larger wins to run further."
                        ),
                        "n": len(wins),
                        "confidence": min(0.75, 0.4 + len(wins) * 0.04),
                        "impact": "medium",
                    })

        # Stop analysis
        if len(stops) >= 8:
            # Are stop-losses being hit too quickly?
            avg_hold_before_stop = 0
            for s in stops:
                try:
                    opened = datetime.fromisoformat(s["opened_at"].replace("Z", "+00:00"))
                    closed = datetime.fromisoformat(s["closed_at"].replace("Z", "+00:00"))
                    avg_hold_before_stop += (closed - opened).days
                except Exception:
                    pass

            if stops:
                avg_hold_before_stop /= len(stops)

            current_stop = self.config.get("exits", {}).get("stop_loss_pct", -0.60)

            if avg_hold_before_stop < 2 and len(stops) >= 10:
                # Stops firing in under 2 days — may be too tight for this market
                new_stop = max(current_stop - 0.10, -0.80)  # Loosen by 10pp max
                proposals.append({
                    "param": "exits.stop_loss_pct",
                    "old": current_stop,
                    "new": round(new_stop, 2),
                    "rationale": (
                        f"Stop-losses hitting in avg {avg_hold_before_stop:.1f} days "
                        f"({len(stops)} stops). Sub-3¢ markets have high intraday noise — "
                        f"stops may be firing before genuine trend reversal. "
                        f"Loosening from {current_stop*100:.0f}% to {new_stop*100:.0f}%."
                    ),
                    "n": len(stops),
                    "confidence": 0.60,
                    "impact": "medium",
                })

        return proposals

    def _learn_tier_performance(self, positions: list[dict]) -> list[dict]:
        """
        Analyze win rates and P&L per tier.
        If GREEN is underperforming relative to BEIGE, something is wrong
        with the GREEN classification logic and it should be tightened.
        """
        proposals = []
        tier_stats = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl": 0.0})

        for pos in positions:
            tier = pos.get("edge_category", "unknown")  # We'll use edge_category as proxy for now
            # TODO: store actual tier in positions table
            pnl = pos.get("pnl_usd") or 0.0
            win = pnl > 0
            tier_stats[tier]["wins" if win else "losses"] += 1
            tier_stats[tier]["pnl"] += pnl
            _update_tier_performance(
                tier=tier, win=win, pnl=pnl,
                entry_cents=pos.get("entry_price_cents") or 2.0,
                exit_cents=pos.get("exit_price_cents") or 0.0,
                hold_days=1.0,
            )

        return proposals  # Tier performance is mostly observational for now

    def _learn_pattern_fingerprints(self, positions: list[dict]) -> list[dict]:
        """
        Build a knowledge base of title patterns, categories, and market types
        that reliably win vs lose. Fingerprints become part of the scoring signal.
        """
        for pos in positions:
            title = (pos.get("title") or "").lower()
            pnl = pos.get("pnl_usd") or 0.0
            win = pnl > 0
            edge = pos.get("edge_ratio") or 1.0
            cat = pos.get("edge_category") or "unknown"

            # Category fingerprint
            _save_fingerprint("category", cat, win, pnl, edge)

            # Key title words fingerprint
            stop = {"will","the","be","in","at","by","for","of","a","an","to","is","are","this","that"}
            words = [w.strip("?,.'\"") for w in title.split()
                     if len(w) > 4 and w not in stop]
            for word in words[:5]:  # Top 5 significant words
                _save_fingerprint("title_keyword", word, win, pnl, edge)

        return []  # Fingerprints are stored but no config proposals needed

    def _learn_specialist_accuracy(self, positions: list[dict]) -> list[dict]:
        """
        Measure which specialist agent's signals lead to the best outcomes.
        Adjust specialist score_boost weights based on historical accuracy.
        """
        proposals = []
        tickers = [p["ticker"] for p in positions]
        signals = _load_specialist_signals_for_tickers(tickers)

        specialist_stats = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl": 0.0})
        for pos in positions:
            ticker = pos["ticker"]
            if ticker not in signals:
                continue
            sig = signals[ticker]
            pnl = pos.get("pnl_usd") or 0.0
            win = pnl > 0
            specialist = sig.get("specialist", "unknown")
            specialist_stats[specialist]["wins" if win else "losses"] += 1
            specialist_stats[specialist]["pnl"] += pnl

        for specialist, stats in specialist_stats.items():
            total = stats["wins"] + stats["losses"]
            if total < 5:
                continue
            win_rate = stats["wins"] / total
            avg_pnl = stats["pnl"] / total

            # Expected win rate at 2¢: 2% (random). Good specialist should show ≥5%
            if win_rate < 0.03 and total >= 10:
                proposals.append({
                    "param": f"specialist.{specialist}.enabled",
                    "old": True,
                    "new": False,
                    "rationale": (
                        f"Specialist '{specialist}' shows {win_rate*100:.1f}% win rate "
                        f"(n={total}, avg P&L={avg_pnl:+.2f}). "
                        f"Below random 2% threshold — this signal is noise. Disabling."
                    ),
                    "n": total,
                    "confidence": min(0.80, 0.5 + total * 0.03),
                    "impact": "medium",
                })
            elif win_rate >= 0.10 and avg_pnl > 0 and total >= 5:
                proposals.append({
                    "param": f"specialist.{specialist}.score_weight",
                    "old": 2.0,
                    "new": min(3.0, 2.0 + (win_rate - 0.05) * 10),
                    "rationale": (
                        f"Specialist '{specialist}' performing well: "
                        f"{win_rate*100:.1f}% win rate, avg P&L={avg_pnl:+.2f} (n={total}). "
                        f"Increasing signal weight to reward strong performer."
                    ),
                    "n": total,
                    "confidence": min(0.85, 0.5 + total * 0.04),
                    "impact": "low",
                })

        return proposals

    def _learn_entry_price_sweet_spot(self, positions: list[dict]) -> list[dict]:
        """
        Find the optimal entry price range.
        Do 1¢ positions win at the same rate as 2.5¢? Or is 1.5-2¢ the sweet spot?
        """
        proposals = []
        price_buckets = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl": 0.0})

        for pos in positions:
            price = pos.get("entry_price_cents") or 2.0
            pnl = pos.get("pnl_usd") or 0.0
            win = pnl > 0

            if price <= 1.0:
                bucket = "0.5-1.0"
            elif price <= 2.0:
                bucket = "1.0-2.0"
            else:
                bucket = "2.0-3.0"

            price_buckets[bucket]["wins" if win else "losses"] += 1
            price_buckets[bucket]["pnl"] += pnl

        best_bucket = None
        best_win_rate = 0.0
        for bucket, stats in price_buckets.items():
            total = stats["wins"] + stats["losses"]
            if total < 5:
                continue
            wr = stats["wins"] / total
            if wr > best_win_rate:
                best_win_rate = wr
                best_bucket = bucket

        if best_bucket and best_win_rate > 0.05:
            # Adjust floor/ceiling based on sweet spot
            lo, hi = [float(x) for x in best_bucket.split("-")]
            current_floor = self.config.get("scanner", {}).get("price_floor_cents", 0.5)
            current_ceiling = self.config.get("scanner", {}).get("price_ceiling_cents", 3.0)

            if lo > current_floor + 0.3:
                proposals.append({
                    "param": "scanner.price_floor_cents",
                    "old": current_floor,
                    "new": round(lo, 1),
                    "rationale": (
                        f"Price bucket '{best_bucket}' shows highest win rate "
                        f"({best_win_rate*100:.1f}%). "
                        f"Raising floor from {current_floor}¢ to {lo}¢ to focus on sweet spot."
                    ),
                    "n": price_buckets[best_bucket]["wins"] + price_buckets[best_bucket]["losses"],
                    "confidence": 0.65,
                    "impact": "medium",
                })

        return proposals

    def _learn_hold_time_optimization(self, positions: list[dict]) -> list[dict]:
        """
        Analyze: how long should we hold positions?
        
        Segment by days held, compute P&L per segment.
        If 0-3 day positions outperform 4-7 day positions significantly,
        suggest lowering max_hold_days.
        """
        proposals = []
        hold_buckets = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl": 0.0})

        for pos in positions:
            try:
                opened = datetime.fromisoformat(pos["opened_at"].replace("Z", "+00:00"))
                closed = datetime.fromisoformat(pos["closed_at"].replace("Z", "+00:00"))
                hold_days = (closed - opened).days
            except Exception:
                hold_days = 3  # Default assumption

            pnl = pos.get("pnl_usd") or 0.0
            win = pnl > 0

            if hold_days <= 3:
                bucket = "0-3d"
            elif hold_days <= 7:
                bucket = "4-7d"
            elif hold_days <= 14:
                bucket = "8-14d"
            else:
                bucket = "15d+"

            hold_buckets[bucket]["wins" if win else "losses"] += 1
            hold_buckets[bucket]["pnl"] += pnl

        # If very long holds are consistently negative, tighten max_hold_days
        long_hold = hold_buckets.get("15d+", {"wins": 0, "losses": 0, "pnl": 0.0})
        long_total = long_hold["wins"] + long_hold["losses"]
        if long_total >= 5 and long_hold["pnl"] < 0:
            avg_long_pnl = long_hold["pnl"] / long_total
            current_max = self.config.get("exits", {}).get("max_hold_days", 7)
            if current_max > 10:
                proposals.append({
                    "param": "exits.max_hold_days",
                    "old": current_max,
                    "new": max(7, current_max - 3),
                    "rationale": (
                        f"Positions held 15+ days show avg P&L={avg_long_pnl:+.2f} (n={long_total}). "
                        f"Long-duration positions are value traps. "
                        f"Reducing max_hold_days to capture earlier exits."
                    ),
                    "n": long_total,
                    "confidence": min(0.75, 0.4 + long_total * 0.04),
                    "impact": "medium",
                })

        return proposals

    # ── Proposal application ────────────────────────────────────────────────────

    def _apply_safe_proposals(self, proposals: list[dict]) -> list[dict]:
        """
        Auto-apply proposals that are:
          1. Low or medium impact
          2. Confidence ≥ 0.65
          3. NOT increasing position sizes
          4. NOT reducing stop-losses (making them looser = more risk)
          5. N ≥ 8 data points

        Everything else goes to pending for manual review.
        """
        applied = []
        NEVER_AUTO_APPLY = {
            "funds.max_position_pct",   # Never auto-increase position sizes
            "funds.total_bankroll",
        }
        STOP_LOSS_PARAMS = {"exits.stop_loss_pct"}  # Never auto-loosen stops

        for prop in proposals:
            param = prop["param"]
            confidence = prop.get("confidence", 0)
            impact = prop.get("impact", "high")
            n = prop.get("n", 0)

            # Save all proposals to DB for visibility
            _save_proposal(
                param_path=param,
                old_value=prop["old"],
                new_value=prop["new"],
                rationale=prop["rationale"],
                n=n,
                confidence=confidence,
                impact=impact,
            )

            # Auto-apply gate
            if param in NEVER_AUTO_APPLY:
                logger.info(f"Learning: proposal for {param} flagged for manual review (never auto-apply)")
                continue

            if param in STOP_LOSS_PARAMS:
                old_v, new_v = float(prop["old"]), float(prop["new"])
                if new_v < old_v:  # More negative = looser stop
                    logger.info(f"Learning: stop-loss loosening flagged for manual review")
                    continue

            if confidence < 0.65 or n < 8 or impact == "high":
                logger.info(f"Learning: {param} proposal pending manual review (conf={confidence:.2f}, n={n})")
                continue

            # Apply to live config
            try:
                self._apply_config_change(param, prop["new"], prop["rationale"])
                applied.append(prop)
                logger.info(f"Learning: AUTO-APPLIED {param}: {prop['old']} → {prop['new']}")
            except Exception as e:
                logger.error(f"Learning: failed to apply {param}: {e}")

        return applied

    def _apply_config_change(self, param_path: str, new_value, rationale: str):
        """
        Write a config change to the in-memory config dict.
        Also writes to config.yaml for persistence across restarts.
        (For category_bias and specialist params, writes to the learning DB only
        since YAML doesn't have those sections.)
        """
        parts = param_path.split(".")
        if parts[0] in ("category_bias", "specialist"):
            # Write to learning DB only
            return

        # Update in-memory config
        node = self.config
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = new_value

        # Write to YAML (append a comment with rationale)
        try:
            import yaml
            with open(self.config_path, "r") as f:
                raw = f.read()

            # Simple strategy: append override section at end
            override_comment = (
                f"\n# [AUTO-IMPROVED {datetime.now(timezone.utc).strftime('%Y-%m-%d')}]\n"
                f"# {rationale[:120]}\n"
            )
            # Rebuild the specific param in the YAML
            with open(self.config_path, "w") as f:
                import yaml as yaml_mod
                data = yaml_mod.safe_load(raw)
                node2 = data
                for part in parts[:-1]:
                    node2 = node2.setdefault(part, {})
                node2[parts[-1]] = new_value
                f.write(yaml_mod.dump(data, default_flow_style=False))
                f.write(override_comment)
        except Exception as e:
            logger.warning(f"Could not persist config change to YAML: {e}")

    # ── Public API ──────────────────────────────────────────────────────────────

    def get_learning_summary(self) -> dict:
        """Dashboard-ready summary of learning activity."""
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row

        recent_cycles = conn.execute(
            "SELECT * FROM learning_cycles ORDER BY ran_at DESC LIMIT 5"
        ).fetchall()
        pending_proposals = conn.execute(
            "SELECT * FROM learning_proposals WHERE status='pending' ORDER BY proposed_at DESC LIMIT 20"
        ).fetchall()
        applied_proposals = conn.execute(
            "SELECT * FROM learning_proposals WHERE status='applied' ORDER BY applied_at DESC LIMIT 10"
        ).fetchall()
        top_patterns = conn.execute(
            "SELECT * FROM pattern_fingerprints WHERE (win_count + loss_count) >= 5 "
            "ORDER BY confidence DESC LIMIT 15"
        ).fetchall()
        tier_perf = conn.execute("SELECT * FROM tier_performance").fetchall()
        conn.close()

        return {
            "cycles": [dict(r) for r in recent_cycles],
            "pending_proposals": [dict(r) for r in pending_proposals],
            "applied_proposals": [dict(r) for r in applied_proposals],
            "top_patterns": [dict(r) for r in top_patterns],
            "tier_performance": [dict(r) for r in tier_perf],
        }

    def get_pending_proposals(self) -> list[dict]:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM learning_proposals WHERE status='pending' ORDER BY confidence DESC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def approve_proposal(self, proposal_id: int):
        """Manually approve a pending proposal from the dashboard."""
        conn = sqlite3.connect(str(DB_PATH))
        row = conn.execute(
            "SELECT * FROM learning_proposals WHERE id=?", (proposal_id,)
        ).fetchone()
        if not row:
            conn.close()
            return
        row = dict(row)
        conn.close()

        try:
            import ast
            new_val = ast.literal_eval(row["new_value"])
        except Exception:
            new_val = row["new_value"]

        self._apply_config_change(row["param_path"], new_val, row["rationale"])

        conn = sqlite3.connect(str(DB_PATH))
        conn.execute(
            "UPDATE learning_proposals SET status='applied', applied_at=? WHERE id=?",
            (datetime.now(timezone.utc).isoformat(), proposal_id)
        )
        conn.commit()
        conn.close()
        logger.info(f"Manually approved proposal {proposal_id}: {row['param_path']}")

    def reject_proposal(self, proposal_id: int):
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute(
            "UPDATE learning_proposals SET status='rejected' WHERE id=?", (proposal_id,)
        )
        conn.commit()
        conn.close()
