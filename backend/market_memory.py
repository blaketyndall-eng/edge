"""
Market Memory
SQLite-backed store for:
  - Price/volume snapshots over time (for drift detection)
  - Open order tracking
  - Position state with thesis metadata
"""

import sqlite3
import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS price_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            yes_ask REAL,
            yes_bid REAL,
            volume REAL,
            snapshot_time TEXT NOT NULL,
            yes_ask_size REAL DEFAULT 0,
            yes_bid_size REAL DEFAULT 0,
            open_interest REAL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_snapshots_ticker_time
            ON price_snapshots(ticker, snapshot_time);

        CREATE TABLE IF NOT EXISTS open_orders (
            order_id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            side TEXT,
            count INTEGER,
            price_cents REAL,
            placed_at TEXT NOT NULL,
            status TEXT DEFAULT 'open',
            filled_count INTEGER DEFAULT 0,
            cancelled_at TEXT
        );

        CREATE TABLE IF NOT EXISTS positions (
            ticker TEXT PRIMARY KEY,
            title TEXT,
            entry_price_cents REAL,
            count INTEGER,
            usd_deployed REAL,
            implied_prob REAL,
            estimated_true_prob REAL,
            edge_ratio REAL,
            edge_category TEXT,
            reasons TEXT,
            days_to_resolution INTEGER,
            opened_at TEXT,
            status TEXT DEFAULT 'open',
            exit_price_cents REAL,
            closed_at TEXT,
            pnl_usd REAL,
            tier TEXT DEFAULT 'beige'
        );
        """)
    logger.info("Market memory DB initialized.")
    # Safe migrations for new columns
    try:
        with get_conn() as conn:
            conn.execute("ALTER TABLE positions ADD COLUMN tier TEXT DEFAULT 'beige'")
    except Exception:
        pass  # Column already exists
    try:
        with get_conn() as conn:
            conn.execute("ALTER TABLE positions ADD COLUMN tier1_taken INTEGER DEFAULT 0")
    except Exception:
        pass
    try:
        with get_conn() as conn:
            conn.execute("ALTER TABLE positions ADD COLUMN current_price_cents REAL DEFAULT 0")
    except Exception:
        pass
    try:
        with get_conn() as conn:
            conn.execute("ALTER TABLE positions ADD COLUMN composite_score REAL DEFAULT 0")
    except Exception:
        pass
    try:
        with get_conn() as conn:
            conn.execute("ALTER TABLE positions ADD COLUMN peak_price_cents REAL DEFAULT 0")
    except Exception:
        pass
    for col in ["yes_ask_size REAL DEFAULT 0",
                "yes_bid_size REAL DEFAULT 0",
                "open_interest REAL DEFAULT 0"]:
        try:
            with get_conn() as conn:
                conn.execute(f"ALTER TABLE price_snapshots ADD COLUMN {col}")
        except Exception:
            pass


# ── Price Snapshots ────────────────────────────────────────────────────────────

def record_snapshot(ticker: str, yes_ask: float, yes_bid: float, volume: float,
                    yes_ask_size: float = 0, yes_bid_size: float = 0,
                    open_interest: float = 0):
    """
    Record a price/volume snapshot.
    yes_ask_size / yes_bid_size: number of contracts available at best ask/bid.
    open_interest: total outstanding contracts (proxy for market maturity).
    """
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO price_snapshots
               (ticker, yes_ask, yes_bid, volume, snapshot_time,
                yes_ask_size, yes_bid_size, open_interest)
               VALUES (?,?,?,?,?,?,?,?)""",
            (ticker, yes_ask, yes_bid, volume, now,
             yes_ask_size, yes_bid_size, open_interest)
        )


def get_snapshots(ticker: str, hours_back: int = 168) -> list[dict]:
    """Return price snapshots for a ticker going back N hours."""
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours_back)).isoformat()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM price_snapshots WHERE ticker=? AND snapshot_time>=? ORDER BY snapshot_time ASC",
            (ticker, cutoff)
        ).fetchall()
    return [dict(r) for r in rows]


def get_price_drift(ticker: str) -> dict:
    """Thin wrapper — calls get_volume_intelligence for backward compat."""
    return get_volume_intelligence(ticker)


def get_volume_intelligence(ticker: str) -> dict:
    """
    Full volume/time intelligence for a market. Returns:

      drift_24h         : price change (cents) in last 24h
      drift_7d          : price change (cents) in last 7d
      volume_velocity   : last-24h volume / prior-24h volume (>1 = accelerating)
      book_pressure     : ask_size / (ask_size + bid_size) ratio
                          > 0.7 = sellers dominating (NO pressure — good for us)
                          < 0.3 = buyers dominating (YES pressure — crowded)
                          0.5 = balanced
      intraday_z        : z-score of current-hour volume vs same-hour average
                          > 2.0 = unusual activity this hour
      freshness_hours   : hours since first snapshot (proxy for market age)
                          < 48h = brand-new market, likely mispriced
      liquidity_decay   : estimated % of volume remaining at resolution
                          markets thin out as they age — signals exit urgency
    """
    import math
    snaps_7d = get_snapshots(ticker, hours_back=168)
    now = datetime.now(timezone.utc)
    cutoff_24h = (now - timedelta(hours=24)).isoformat()
    snaps_24h = [s for s in snaps_7d if s["snapshot_time"] >= cutoff_24h]
    snaps_prior_24h = [s for s in snaps_7d if s["snapshot_time"] < cutoff_24h]

    result = {
        "drift_24h": 0.0,
        "drift_7d": 0.0,
        "volume_velocity": 1.0,
        "book_pressure": 0.5,
        "intraday_z": 0.0,
        "freshness_hours": 999.0,
        "liquidity_decay": 1.0,
    }

    # ── Price drift ────────────────────────────────────────────────────────
    if len(snaps_7d) >= 2:
        result["drift_7d"] = (snaps_7d[-1]["yes_ask"] or 0) - (snaps_7d[0]["yes_ask"] or 0)
    if len(snaps_24h) >= 2:
        result["drift_24h"] = (snaps_24h[-1]["yes_ask"] or 0) - (snaps_24h[0]["yes_ask"] or 0)

    # ── Volume velocity ────────────────────────────────────────────────────
    vol_recent = sum(s["volume"] or 0 for s in snaps_24h)
    vol_prior = sum(s["volume"] or 0 for s in snaps_prior_24h)
    if vol_prior > 0:
        result["volume_velocity"] = vol_recent / vol_prior

    # ── Book pressure (bid/ask size imbalance) ─────────────────────────────
    # Uses the most recent snapshot that has size data
    sized_snaps = [s for s in reversed(snaps_7d)
                   if (s.get("yes_ask_size") or 0) + (s.get("yes_bid_size") or 0) > 0]
    if sized_snaps:
        latest = sized_snaps[0]
        ask_sz = latest.get("yes_ask_size") or 0
        bid_sz = latest.get("yes_bid_size") or 0
        total = ask_sz + bid_sz
        if total > 0:
            result["book_pressure"] = ask_sz / total  # >0.5 = supply-heavy = good for us

    # ── Intraday volume anomaly (z-score of current hour vs history) ───────
    current_hour = now.hour
    current_hour_vol = sum(
        s["volume"] or 0 for s in snaps_24h
        if datetime.fromisoformat(s["snapshot_time"]).hour == current_hour
    )
    # Build distribution of same-hour volumes across 7d history
    hourly_vols = []
    for s in snaps_7d:
        try:
            if datetime.fromisoformat(s["snapshot_time"]).hour == current_hour:
                hourly_vols.append(s["volume"] or 0)
        except Exception:
            pass
    if len(hourly_vols) >= 3:
        mean_hv = sum(hourly_vols) / len(hourly_vols)
        std_hv = math.sqrt(sum((v - mean_hv)**2 for v in hourly_vols) / len(hourly_vols))
        if std_hv > 0:
            result["intraday_z"] = (current_hour_vol - mean_hv) / std_hv

    # ── Market freshness ───────────────────────────────────────────────────
    if snaps_7d:
        try:
            oldest_snap = datetime.fromisoformat(snaps_7d[0]["snapshot_time"])
            result["freshness_hours"] = (now - oldest_snap).total_seconds() / 3600
        except Exception:
            pass

    # ── Liquidity decay (volume trend across 7d) ──────────────────────────
    # Compare last-48h volume to prior-48h volume.
    # Declining volume near resolution = exits get harder.
    cutoff_48h = (now - timedelta(hours=48)).isoformat()
    vol_last_48h = sum(s["volume"] or 0 for s in snaps_7d if s["snapshot_time"] >= cutoff_48h)
    vol_prior_48h = sum(s["volume"] or 0 for s in snaps_7d if s["snapshot_time"] < cutoff_48h)
    if vol_prior_48h > 0:
        result["liquidity_decay"] = vol_last_48h / vol_prior_48h  # < 1.0 = thinning

    return result


# ── Order Tracking ─────────────────────────────────────────────────────────────

def record_order(order_id: str, ticker: str, side: str, count: int, price_cents: float):
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO open_orders
               (order_id, ticker, side, count, price_cents, placed_at, status)
               VALUES (?,?,?,?,?,?,?)""",
            (order_id, ticker, side, count, price_cents, now, "open")
        )


def mark_order_filled(order_id: str, filled_count: int):
    with get_conn() as conn:
        conn.execute(
            "UPDATE open_orders SET status='filled', filled_count=? WHERE order_id=?",
            (filled_count, order_id)
        )


def mark_order_cancelled(order_id: str):
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            "UPDATE open_orders SET status='cancelled', cancelled_at=? WHERE order_id=?",
            (now, order_id)
        )


def get_stale_orders(max_age_minutes: int = 15) -> list[dict]:
    """Return open orders older than max_age_minutes."""
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)).isoformat()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM open_orders WHERE status='open' AND placed_at < ?",
            (cutoff,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_open_orders() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM open_orders WHERE status='open'"
        ).fetchall()
    return [dict(r) for r in rows]


# ── Position State ─────────────────────────────────────────────────────────────

def open_position(ticker: str, title: str, entry_price_cents: float, count: int,
                  usd_deployed: float, implied_prob: float, estimated_true_prob: float,
                  edge_ratio: float, edge_category: str, reasons: list,
                  days_to_resolution: int, tier: str = "beige", composite_score: float = 0.0):
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO positions
               (ticker, title, entry_price_cents, count, usd_deployed, implied_prob,
                estimated_true_prob, edge_ratio, edge_category, reasons,
                days_to_resolution, opened_at, status, tier, composite_score)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ticker, title, entry_price_cents, count, usd_deployed, implied_prob,
             estimated_true_prob, edge_ratio, edge_category, json.dumps(reasons),
             days_to_resolution, now, "open", tier, composite_score)
        )


def close_position(ticker: str, exit_price_cents: float):
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        pos = conn.execute(
            "SELECT * FROM positions WHERE ticker=? AND status='open'", (ticker,)
        ).fetchone()
        if not pos:
            return
        pos = dict(pos)
        pnl = (exit_price_cents - pos["entry_price_cents"]) * pos["count"] / 100.0
        conn.execute(
            """UPDATE positions SET status='closed', exit_price_cents=?,
               closed_at=?, pnl_usd=? WHERE ticker=?""",
            (exit_price_cents, now, pnl, ticker)
        )

    # Record forecast outcome for calibration feedback loop
    # Outcome: YES resolved = exit price near 100¢, NO = near 0¢
    try:
        actual_outcome = 1 if exit_price_cents >= 85 else 0
        from resolution_db import record_forecast_outcome
        record_forecast_outcome(
            ticker=ticker,
            edge_category=pos.get("edge_category", "unknown"),
            claude_estimated_prob=pos.get("estimated_true_prob") or 0,
            implied_prob=pos.get("implied_prob") or 0,
            actual_outcome=actual_outcome,
            entry_price=pos.get("entry_price_cents") or 0,
            exit_price=exit_price_cents,
        )
    except Exception:
        pass


def get_open_positions_db() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM positions WHERE status='open' ORDER BY opened_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_positions_db() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM positions ORDER BY opened_at DESC"
        ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["reasons"] = json.loads(d.get("reasons") or "[]")
        result.append(d)
    return result


def get_open_tickers_db() -> set:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT ticker FROM positions WHERE status='open'"
        ).fetchall()
    return {r["ticker"] for r in rows}


def get_total_pnl() -> dict:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT SUM(pnl_usd) as total, COUNT(*) as trades, "
            "SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) as wins "
            "FROM positions WHERE status='closed'"
        ).fetchone()
    return dict(row) if row else {"total": 0, "trades": 0, "wins": 0}


def update_position_field(ticker: str, field: str, value):
    """Update a single field on an open position."""
    # Only allow safe field names
    allowed = {"tier1_taken", "days_to_resolution", "current_price_cents", "composite_score"}
    if field not in allowed:
        return
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(f"UPDATE positions SET {field}=? WHERE ticker=? AND status='open'", (value, ticker))
    conn.commit()
    conn.close()


def partial_close_position(ticker: str, contracts_sold: int, exit_price_cents: float):
    """Reduce open position count after partial exit (tier 1 take-profit)."""
    conn = sqlite3.connect(str(DB_PATH))
    row = conn.execute(
        "SELECT count, usd_deployed FROM positions WHERE ticker=? AND status='open'",
        (ticker,)
    ).fetchone()
    if row:
        old_count, old_deployed = row
        new_count = max(0, old_count - contracts_sold)
        new_deployed = old_deployed * (new_count / max(old_count, 1))
        if new_count == 0:
            conn.execute(
                "UPDATE positions SET status='closed', exit_price_cents=?, closed_at=? WHERE ticker=? AND status='open'",
                (exit_price_cents, datetime.now(timezone.utc).isoformat(), ticker)
            )
        else:
            conn.execute(
                "UPDATE positions SET count=?, usd_deployed=? WHERE ticker=? AND status='open'",
                (new_count, new_deployed, ticker)
            )
    conn.commit()
    conn.close()
