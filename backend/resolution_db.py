"""
Resolution Database
Tracks historical Kalshi market resolutions to calibrate edge multipliers.
Answers: "Do markets in category X systematically underprice YES outcomes?"
"""

import json
import logging
import sqlite3
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"


def _init_resolution_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS resolved_markets (
            ticker TEXT PRIMARY KEY,
            title TEXT,
            category TEXT,
            result TEXT,
            yes_price_30d REAL,
            yes_price_7d REAL,
            yes_price_1d REAL,
            final_price REAL,
            resolved_at TEXT,
            ingested_at TEXT
        );
        CREATE TABLE IF NOT EXISTS calibration_data (
            category TEXT PRIMARY KEY,
            total_markets INTEGER DEFAULT 0,
            yes_resolutions INTEGER DEFAULT 0,
            avg_implied_prob REAL DEFAULT 0,
            actual_yes_rate REAL DEFAULT 0,
            calibration_multiplier REAL DEFAULT 1.0,
            last_updated TEXT
        );
    """)
    conn.commit()
    conn.close()


def record_resolution(ticker: str, title: str, category: str, result: str,
                      price_history: dict):
    """Record a resolved market with its price history for calibration."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT OR REPLACE INTO resolved_markets
        (ticker, title, category, result, yes_price_30d, yes_price_7d, yes_price_1d,
         final_price, resolved_at, ingested_at)
        VALUES (?,?,?,?,?,?,?,?,?,?)
    """, (
        ticker, title, category, result,
        price_history.get("30d"), price_history.get("7d"), price_history.get("1d"),
        price_history.get("final"), datetime.now(timezone.utc).isoformat(),
        datetime.now(timezone.utc).isoformat()
    ))
    conn.commit()
    conn.close()
    _update_calibration(category)


def _update_calibration(category: str):
    """Recompute calibration multiplier for a category after a new resolution."""
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute("""
        SELECT result, yes_price_7d FROM resolved_markets
        WHERE category = ? AND yes_price_7d IS NOT NULL
    """, (category,)).fetchall()
    conn.close()

    if len(rows) < 5:  # Need at least 5 data points
        return

    total = len(rows)
    yes_count = sum(1 for r, _ in rows if r == "yes")
    avg_implied = sum(p for _, p in rows if p) / total

    actual_yes_rate = yes_count / total
    implied_yes_rate = avg_implied / 100.0  # Convert from cents to probability

    # Calibration multiplier: how much to adjust implied prob to match actual
    multiplier = (actual_yes_rate / implied_yes_rate) if implied_yes_rate > 0 else 1.0
    multiplier = max(0.5, min(multiplier, 5.0))  # Clamp to reasonable range

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT OR REPLACE INTO calibration_data
        (category, total_markets, yes_resolutions, avg_implied_prob,
         actual_yes_rate, calibration_multiplier, last_updated)
        VALUES (?,?,?,?,?,?,?)
    """, (category, total, yes_count, avg_implied, actual_yes_rate * 100,
          multiplier, datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()

    logger.info(
        f"Calibration [{category}]: {yes_count}/{total} YES, "
        f"implied={avg_implied:.1f}¢, actual={actual_yes_rate*100:.1f}%, "
        f"multiplier={multiplier:.2f}"
    )


def get_calibration_multiplier(category: str) -> float:
    """Return the data-driven calibration multiplier for a category."""
    conn = sqlite3.connect(str(DB_PATH))
    row = conn.execute(
        "SELECT calibration_multiplier, total_markets FROM calibration_data WHERE category = ?",
        (category,)
    ).fetchone()
    conn.close()

    if not row or row[1] < 5:
        return 1.0  # No data, use neutral multiplier

    return row[0]


def get_all_calibration() -> list[dict]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM calibration_data ORDER BY total_markets DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_resolution_history(category: str = None, limit: int = 100) -> list[dict]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    if category:
        rows = conn.execute(
            "SELECT * FROM resolved_markets WHERE category=? ORDER BY resolved_at DESC LIMIT ?",
            (category, limit)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM resolved_markets ORDER BY resolved_at DESC LIMIT ?", (limit,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


class ResolutionTracker:
    """
    Polls Kalshi for newly resolved markets and ingests them into the
    resolution database for calibration.
    """

    def __init__(self, kalshi_client, poll_interval: int = 3600):
        self.client = kalshi_client
        self.poll_interval = poll_interval
        self._running = False
        self._thread = None
        self.stats = {"checked": 0, "new_resolutions": 0}
        _init_resolution_table()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        # Bootstrap calibration from historical data on first start
        threading.Thread(target=self._bootstrap_history, daemon=True).start()
        logger.info("ResolutionTracker started")

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            try:
                self._check_resolutions()
            except Exception as e:
                logger.error(f"Resolution tracker error: {e}")
            time.sleep(self.poll_interval)

    def _bootstrap_history(self):
        """
        Pull bulk historical resolved markets from Kalshi on startup to seed
        calibration DB immediately rather than waiting weeks for live data.
        Runs once — skips if we already have 20+ resolutions.
        """
        conn = sqlite3.connect(str(DB_PATH))
        existing_count = conn.execute("SELECT COUNT(*) FROM resolved_markets").fetchone()[0]
        conn.close()

        if existing_count >= 20:
            logger.info(f"Bootstrap skipped — already have {existing_count} resolutions")
            return

        logger.info("Bootstrapping resolution DB from Kalshi history...")
        cursor = None
        total_ingested = 0

        # Pull up to 1000 historical settled markets across multiple pages
        for page in range(10):
            try:
                params = {"status": "settled", "limit": 100}
                if cursor:
                    params["cursor"] = cursor
                data = self.client._get("/markets", params=params)
                markets = data.get("markets", [])
                cursor = data.get("cursor")
                if not markets:
                    break

                conn = sqlite3.connect(str(DB_PATH))
                existing = {r[0] for r in conn.execute("SELECT ticker FROM resolved_markets").fetchall()}
                conn.close()

                for m in markets:
                    ticker = m.get("ticker", "")
                    if ticker in existing:
                        continue
                    result = m.get("result", "").lower()
                    if result not in ("yes", "no"):
                        continue
                    # For bootstrap, use final price as best proxy for implied prob
                    final_price = m.get("yes_ask") or m.get("last_price") or 0
                    if final_price > 10:   # Only sub-10c markets relevant to strategy
                        continue
                    text = ((m.get("title") or "") + " " + (m.get("subtitle") or "")).lower()
                    category = _classify_category(text)
                    price_history = {"final": final_price, "30d": final_price}
                    record_resolution(ticker, m.get("title", ""), category, result, price_history)
                    total_ingested += 1

                if not cursor:
                    break
                time.sleep(0.5)  # Rate limit
            except Exception as e:
                logger.warning(f"Bootstrap page {page} failed: {e}")
                break

        logger.info(f"Bootstrap complete: ingested {total_ingested} historical resolutions")

    def _check_resolutions(self):
        """Fetch recently resolved Kalshi markets and record them."""
        try:
            data = self.client._get("/markets", params={"status": "resolved", "limit": 100})
            markets = data.get("markets", [])
        except Exception as e:
            logger.warning(f"Could not fetch resolved markets: {e}")
            return

        conn = sqlite3.connect(str(DB_PATH))
        existing = {r[0] for r in conn.execute("SELECT ticker FROM resolved_markets").fetchall()}
        conn.close()

        for m in markets:
            ticker = m.get("ticker", "")
            if ticker in existing:
                continue

            result = m.get("result", "").lower()
            if result not in ("yes", "no"):
                continue

            # Get price history from our snapshots
            from market_memory import get_snapshots
            snaps = get_snapshots(ticker, hours_back=720)  # 30 days

            price_history = {}
            now = datetime.now(timezone.utc)

            for snap in snaps:
                snap_time = datetime.fromisoformat(snap["snapshot_time"])
                age_days = (now - snap_time).days
                if age_days >= 28:
                    price_history["30d"] = snap["yes_ask"]
                elif age_days >= 6:
                    price_history["7d"] = snap["yes_ask"]
                elif age_days >= 0:
                    price_history["1d"] = snap["yes_ask"]

            price_history["final"] = m.get("yes_ask", 0)

            # Classify category
            text = ((m.get("title") or "") + " " + (m.get("subtitle") or "")).lower()
            category = _classify_category(text)

            record_resolution(ticker, m.get("title", ""), category, result, price_history)
            self.stats["new_resolutions"] += 1
            logger.info(f"Recorded resolution: {ticker} → {result.upper()}")

        self.stats["checked"] += len(markets)


def _classify_category(text: str) -> str:
    categories = {
        "geopolitical_cascade": ["war", "conflict", "sanction", "invasion", "nuclear", "coup"],
        "economic_shock": ["fed", "inflation", "cpi", "recession", "default", "bank", "gdp"],
        "scientific_regulatory": ["fda", "approval", "drug", "vaccine", "trial", "ruling", "sec"],
        "political_wildcard": ["election", "impeach", "resign", "president", "candidate", "vote"],
        "neglected_binary": [],  # Default catchall
    }
    for cat, keywords in categories.items():
        if any(kw in text for kw in keywords):
            return cat
    return "neglected_binary"


# ── Calibration Feedback Loop ──────────────────────────────────────────────────

def _init_forecast_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS forecast_outcomes (
            ticker TEXT PRIMARY KEY,
            edge_category TEXT,
            claude_estimated_prob REAL,    -- Claude's adjusted_prob at entry
            implied_prob REAL,             -- Market implied prob at entry
            actual_outcome INTEGER,        -- 1=YES resolved, 0=NO resolved
            entry_price_cents REAL,
            exit_price_cents REAL,
            recorded_at TEXT
        );
        CREATE TABLE IF NOT EXISTS claude_bias (
            category TEXT PRIMARY KEY,
            n INTEGER DEFAULT 0,
            sum_error REAL DEFAULT 0,       -- sum(estimated - actual)
            sum_sq_error REAL DEFAULT 0,    -- for RMSE
            mean_error REAL DEFAULT 0,      -- positive = overestimating
            rmse REAL DEFAULT 0,
            bias_correction REAL DEFAULT 1.0,  -- multiply future estimates by this
            last_updated TEXT
        );
    """)
    conn.commit()
    conn.close()


def record_forecast_outcome(ticker: str, edge_category: str,
                             claude_estimated_prob: float, implied_prob: float,
                             actual_outcome: int,  # 1 or 0
                             entry_price: float, exit_price: float):
    """
    Record the outcome of a closed position vs Claude's estimate.
    Then update the running bias table for that category.
    """
    _init_forecast_table()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT OR REPLACE INTO forecast_outcomes
        (ticker, edge_category, claude_estimated_prob, implied_prob, actual_outcome,
         entry_price_cents, exit_price_cents, recorded_at)
        VALUES (?,?,?,?,?,?,?,?)
    """, (ticker, edge_category, claude_estimated_prob, implied_prob, actual_outcome,
          entry_price, exit_price, datetime.now(timezone.utc).isoformat()))
    conn.commit()

    # Recompute bias for this category from all outcomes
    rows = conn.execute("""
        SELECT claude_estimated_prob, actual_outcome
        FROM forecast_outcomes WHERE edge_category=?
    """, (edge_category,)).fetchall()

    if len(rows) >= 3:  # Need at least 3 data points
        errors = [r[0] - r[1] for r in rows]  # estimated - actual
        n = len(errors)
        mean_err = sum(errors) / n
        rmse = (sum(e**2 for e in errors) / n) ** 0.5
        # Bias correction: if mean_error > 0 we're overestimating, shrink future estimates
        # Correction factor = actual_rate / estimated_rate
        actual_rate = sum(r[1] for r in rows) / n
        estimated_rate = sum(r[0] for r in rows) / n
        correction = actual_rate / estimated_rate if estimated_rate > 0 else 1.0
        correction = max(0.3, min(2.0, correction))  # clamp to reasonable range

        conn.execute("""
            INSERT OR REPLACE INTO claude_bias
            (category, n, sum_error, sum_sq_error, mean_error, rmse, bias_correction, last_updated)
            VALUES (?,?,?,?,?,?,?,?)
        """, (edge_category, n, sum(errors), sum(e**2 for e in errors),
              mean_err, rmse, correction, datetime.now(timezone.utc).isoformat()))
        conn.commit()
        logger.info(
            f"Bias update [{edge_category}]: n={n}, mean_err={mean_err:+.3f}, "
            f"rmse={rmse:.3f}, correction={correction:.3f}"
        )

    conn.close()


def get_claude_bias_correction(category: str) -> float:
    """
    Return the bias correction multiplier for a category.
    >1.0 means Claude historically underestimates this category.
    <1.0 means Claude historically overestimates.
    Returns 1.0 if insufficient data.
    """
    _init_forecast_table()
    conn = sqlite3.connect(str(DB_PATH))
    row = conn.execute(
        "SELECT bias_correction, n FROM claude_bias WHERE category=?", (category,)
    ).fetchone()
    conn.close()
    if not row or row[1] < 3:
        return 1.0
    return row[0]


def get_all_bias_stats() -> list[dict]:
    _init_forecast_table()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM claude_bias ORDER BY n DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]
