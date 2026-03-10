"""
Polymarket Bridge
Fetches Polymarket prices and maps equivalent markets to Kalshi for arb detection.
Uses Polymarket's public CLOB API (no auth required for reads).
"""

import logging
import sqlite3
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"
POLY_API = "https://clob.polymarket.com"
POLY_GAMMA = "https://gamma-api.polymarket.com"


def _init_poly_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS polymarket_prices (
            condition_id TEXT PRIMARY KEY,
            question TEXT,
            yes_price REAL,
            volume REAL,
            end_date TEXT,
            fetched_at TEXT,
            kalshi_ticker TEXT
        );
        CREATE TABLE IF NOT EXISTS arb_opportunities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kalshi_ticker TEXT,
            poly_condition_id TEXT,
            kalshi_price REAL,
            poly_price REAL,
            spread_cents REAL,
            detected_at TEXT,
            status TEXT DEFAULT 'open',
            arb_type TEXT DEFAULT 'buy_yes'  -- 'buy_yes' | 'buy_no'
        );
    """)
    conn.commit()
    # Safe migration for arb_type column on existing DBs
    try:
        conn.execute("ALTER TABLE arb_opportunities ADD COLUMN arb_type TEXT DEFAULT 'buy_yes'")
        conn.commit()
    except Exception:
        pass
    conn.close()


def _save_poly_price(item: dict):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT OR REPLACE INTO polymarket_prices
        (condition_id, question, yes_price, volume, end_date, fetched_at, kalshi_ticker)
        VALUES (?,?,?,?,?,?,?)
    """, (
        item["condition_id"], item["question"], item["yes_price"],
        item.get("volume", 0), item.get("end_date"), 
        datetime.now(timezone.utc).isoformat(), item.get("kalshi_ticker")
    ))
    conn.commit()
    conn.close()


def _record_arb(kalshi_ticker: str, poly_id: str, kalshi_price: float, poly_price: float,
                arb_type: str = "buy_yes"):
    spread = abs(poly_price - kalshi_price)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT INTO arb_opportunities
        (kalshi_ticker, poly_condition_id, kalshi_price, poly_price, spread_cents, detected_at, arb_type)
        VALUES (?,?,?,?,?,?,?)
    """, (kalshi_ticker, poly_id, kalshi_price, poly_price, spread,
          datetime.now(timezone.utc).isoformat(), arb_type))
    conn.commit()
    conn.close()


def get_recent_arbs(hours: int = 24) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM arb_opportunities WHERE detected_at >= ? ORDER BY spread_cents DESC",
        (cutoff,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_poly_prices() -> list[dict]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM polymarket_prices ORDER BY fetched_at DESC LIMIT 200"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


class PolymarketBridge:
    """
    Fetches low-probability markets from Polymarket and attempts to match
    them to equivalent Kalshi markets by semantic similarity.
    Flags price discrepancies as arb opportunities.
    """

    ARB_THRESHOLD_CENTS = 1.0  # Flag if Poly price > Kalshi price by this many cents

    def __init__(self, poll_interval: int = 300):
        self.poll_interval = poll_interval
        self._running = False
        self._thread = None
        self.stats = {"fetched": 0, "arbs_found": 0, "errors": 0}
        self._kalshi_markets: list[dict] = []  # Updated externally
        _init_poly_table()

    def update_kalshi_markets(self, markets: list[dict]):
        """Called by bot to keep Polymarket bridge aware of current Kalshi markets."""
        self._kalshi_markets = markets

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"PolymarketBridge started — polling every {self.poll_interval}s")

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            try:
                self._fetch_and_compare()
            except Exception as e:
                self.stats["errors"] += 1
                logger.error(f"Polymarket fetch error: {e}")
            time.sleep(self.poll_interval)

    def _fetch_and_compare(self):
        """Fetch low-price Polymarket markets and cross-reference with Kalshi."""
        try:
            # Fetch active markets with low YES prices (equivalent to our Kalshi filter)
            resp = requests.get(
                f"{POLY_GAMMA}/markets",
                params={"active": True, "closed": False, "limit": 500},
                timeout=15,
            )
            resp.raise_for_status()
            markets = resp.json()
        except Exception as e:
            logger.warning(f"Polymarket gamma API error: {e}")
            return

        low_price = []
        for m in markets:
            # Get the best YES price from tokens
            tokens = m.get("tokens") or []
            yes_token = next((t for t in tokens if t.get("outcome", "").lower() == "yes"), None)
            if yes_token:
                price = float(yes_token.get("price", 1.0)) * 100  # Convert to cents
                if 0.5 <= price <= 5.0:  # Slightly wider than Kalshi filter to catch arbs
                    low_price.append({
                        "condition_id": m.get("condition_id", ""),
                        "question": m.get("question", ""),
                        "yes_price": price,
                        "volume": float(m.get("volume", 0)),
                        "end_date": m.get("end_date_iso", ""),
                    })

        self.stats["fetched"] += len(low_price)
        logger.info(f"Polymarket: found {len(low_price)} low-price markets")

        # Attempt to match to Kalshi markets
        for poly in low_price:
            _save_poly_price(poly)
            matched = self._match_to_kalshi(poly)
            if matched:
                poly["kalshi_ticker"] = matched["ticker"]
                kalshi_price = matched.get("yes_ask", 999)
                spread = poly["yes_price"] - kalshi_price

                if spread >= self.ARB_THRESHOLD_CENTS:
                    logger.info(
                        f"ARB: {matched['ticker']} Kalshi={kalshi_price}¢ "
                        f"vs Poly={poly['yes_price']:.1f}¢ (spread={spread:.1f}¢)"
                    )
                    _record_arb(matched["ticker"], poly["condition_id"],
                                kalshi_price, poly["yes_price"], arb_type="buy_yes")
                    self.stats["arbs_found"] += 1

                # Reverse arb: Kalshi YES > Poly YES → Kalshi NO is underpriced
                REVERSE_ARB_THRESHOLD = 1.5
                reverse_spread = kalshi_price - poly["yes_price"]
                if reverse_spread >= REVERSE_ARB_THRESHOLD:
                    logger.info(
                        f"REVERSE ARB (buy NO): {matched['ticker']} Kalshi={kalshi_price}¢ "
                        f"vs Poly={poly['yes_price']:.1f}¢ (Kalshi overpriced by {reverse_spread:.1f}¢)"
                    )
                    _record_arb(matched["ticker"], poly["condition_id"],
                                kalshi_price, poly["yes_price"], arb_type="buy_no")
                    self.stats["arbs_found"] += 1

    def _match_to_kalshi(self, poly_market: dict) -> Optional[dict]:
        """
        Hybrid matching: entity overlap + keyword category match.
        Much more robust than pure word Jaccard — catches 'Trump WIN 2024'
        matching 'Will Donald Trump win the 2024 election?' without requiring
        exact word overlap.
        """
        if not self._kalshi_markets:
            return None

        poly_q = poly_market["question"].lower()

        # Extract meaningful tokens: words >3 chars, no stop words
        STOP = {"will","the","does","that","this","with","from","have","been","were",
                "they","their","would","could","should","about","which","there","when",
                "what","this","than","then","into","more","most","some","such","only"}

        def tokenize(text: str) -> set:
            return {w.strip("?.,!") for w in text.lower().split()
                    if len(w) > 3 and w not in STOP}

        def capitalized_entities(text: str) -> set:
            return {w.lower().strip("?.,") for w in text.split()
                    if len(w) > 2 and w[0].isupper()}

        poly_tokens = tokenize(poly_q)
        poly_entities = capitalized_entities(poly_market["question"])

        best_match = None
        best_score = 0.0

        for k in self._kalshi_markets:
            k_title = k.get("title") or ""
            k_tokens = tokenize(k_title)
            k_entities = capitalized_entities(k_title)

            # Entity overlap (highest signal — named people/places/orgs)
            entity_inter = len(poly_entities & k_entities)
            entity_score = entity_inter / max(len(poly_entities), 1) if poly_entities else 0

            # Meaningful token overlap
            if poly_tokens and k_tokens:
                token_inter = len(poly_tokens & k_tokens)
                token_score = token_inter / len(poly_tokens | k_tokens)
            else:
                token_score = 0

            # Composite
            score = entity_score * 0.65 + token_score * 0.35

            if score > best_score and score > 0.18:  # Lower threshold with better signal
                best_score = score
                best_match = k

        return best_match

    def get_stats(self) -> dict:
        return dict(self.stats)
