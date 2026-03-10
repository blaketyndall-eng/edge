"""
News Monitor
Continuously ingests news from RSS feeds and cross-references
against open Kalshi markets to detect first-mover repricing opportunities.
"""

import hashlib
import logging
import threading
import time
from datetime import datetime, timezone, timedelta
from typing import Callable
import sqlite3
from pathlib import Path

import feedparser
import requests

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"

NEWS_FEEDS = [
    # Wires
    {"url": "https://feeds.reuters.com/reuters/topNews", "source": "Reuters", "weight": 1.0},
    {"url": "https://feeds.bbci.co.uk/news/world/rss.xml", "source": "BBC World", "weight": 0.8},
    {"url": "https://rss.nytimes.com/services/xml/rss/nyt/World.xml", "source": "NYT World", "weight": 0.9},
    {"url": "https://feeds.npr.org/1001/rss.xml", "source": "NPR News", "weight": 0.7},
    # Economics / Markets
    {"url": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml", "source": "WSJ Markets", "weight": 1.0},
    {"url": "https://feeds.bloomberg.com/markets/news.rss", "source": "Bloomberg Markets", "weight": 1.0},
    # Geopolitics
    {"url": "https://foreignpolicy.com/feed/", "source": "Foreign Policy", "weight": 0.9},
    {"url": "https://www.aljazeera.com/xml/rss/all.xml", "source": "Al Jazeera", "weight": 0.8},
    # Science / Health
    {"url": "https://www.who.int/rss-feeds/news-english.xml", "source": "WHO", "weight": 0.9},
    {"url": "https://www.science.org/rss/news_current.xml", "source": "Science", "weight": 0.7},
]

# Keywords that map to prediction market categories
CATEGORY_KEYWORDS = {
    "geopolitical_cascade": [
        "war", "invasion", "military", "troops", "sanctions", "nuclear",
        "missile", "attack", "conflict", "coup", "ceasefire", "NATO",
        "treaty", "diplomat", "embassy", "airstrike",
    ],
    "economic_shock": [
        "fed", "federal reserve", "interest rate", "inflation", "CPI",
        "recession", "GDP", "unemployment", "default", "debt ceiling",
        "treasury", "tariff", "trade war", "bank failure", "FDIC",
        "oil price", "supply chain", "stagflation",
    ],
    "scientific_regulatory": [
        "FDA", "approval", "drug", "vaccine", "clinical trial",
        "AI regulation", "antitrust", "SEC", "lawsuit", "indictment",
        "supreme court", "ruling", "ban", "legislation",
    ],
    "political_wildcard": [
        "election", "poll", "candidate", "impeach", "resign",
        "president", "prime minister", "vote", "congress", "senate",
        "parliament", "assassination", "scandal", "leak",
    ],
}


def _init_news_table():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS news_items (
            id TEXT PRIMARY KEY,
            source TEXT,
            title TEXT,
            summary TEXT,
            url TEXT,
            category TEXT,
            published_at TEXT,
            ingested_at TEXT,
            relevance_score REAL DEFAULT 0,
            matched_tickers TEXT DEFAULT '[]'
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_news_ingested ON news_items(ingested_at)")
    conn.commit()
    conn.close()


def _news_id(item) -> str:
    key = (item.get("link") or item.get("title") or "")
    return hashlib.md5(key.encode()).hexdigest()


def _categorize(title: str, summary: str) -> tuple[str, float]:
    text = (title + " " + summary).lower()
    scores = {}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw.lower() in text)
        if hits:
            scores[cat] = hits
    if not scores:
        return "general", 0.0
    best = max(scores, key=scores.get)
    return best, min(scores[best] / 3.0, 1.0)


def _save_news(item: dict):
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.execute("""
            INSERT OR IGNORE INTO news_items
            (id, source, title, summary, url, category, published_at, ingested_at, relevance_score)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (
            item["id"], item["source"], item["title"], item["summary"],
            item["url"], item["category"], item["published_at"],
            datetime.now(timezone.utc).isoformat(), item["relevance_score"]
        ))
        conn.commit()
    finally:
        conn.close()


def get_recent_news(hours: int = 2, category: str = None, limit: int = 50) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    query = "SELECT * FROM news_items WHERE ingested_at >= ?"
    params = [cutoff]
    if category:
        query += " AND category = ?"
        params.append(category)
    query += " ORDER BY relevance_score DESC, ingested_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        # Add published_ts as float epoch for freshness decay calculations
        try:
            from datetime import datetime, timezone
            d["published_ts"] = datetime.fromisoformat(
                d["published_at"].replace("Z", "+00:00")
            ).timestamp()
        except Exception:
            d["published_ts"] = 0.0
        result.append(d)
    return result


def get_news_summary(hours: int = 4) -> str:
    """Return a formatted text summary of recent news for Claude briefings."""
    items = get_recent_news(hours=hours, limit=30)
    if not items:
        return "No recent news ingested."
    lines = []
    for item in items:
        lines.append(f"[{item['source']} / {item['category']}] {item['title']}")
        if item.get("summary"):
            lines.append(f"  {item['summary'][:200]}")
    return "\n".join(lines)


class NewsMonitor:
    def __init__(self, on_signal: Callable[[dict], None] = None, poll_interval: int = 120):
        """
        on_signal: callback fired when a high-relevance news item is detected.
                   Receives the news item dict.
        poll_interval: seconds between feed polls
        """
        self.on_signal = on_signal
        self.poll_interval = poll_interval
        self._seen: set[str] = set()
        self._running = False
        self._thread = None
        self.stats = {"fetched": 0, "new": 0, "signals": 0, "errors": 0}
        _init_news_table()
        self._load_seen()

    def _load_seen(self):
        """Load already-seen IDs from DB to survive restarts."""
        conn = sqlite3.connect(str(DB_PATH))
        rows = conn.execute("SELECT id FROM news_items").fetchall()
        self._seen = {r[0] for r in rows}
        conn.close()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"NewsMonitor started — polling {len(NEWS_FEEDS)} feeds every {self.poll_interval}s")

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            self._poll_all_feeds()
            time.sleep(self.poll_interval)

    def _poll_all_feeds(self):
        for feed_cfg in NEWS_FEEDS:
            if not self._running:
                break
            try:
                self._poll_feed(feed_cfg)
            except Exception as e:
                self.stats["errors"] += 1
                logger.debug(f"Feed error {feed_cfg['source']}: {e}")

    def _poll_feed(self, feed_cfg: dict):
        feed = feedparser.parse(feed_cfg["url"])
        source = feed_cfg["source"]
        weight = feed_cfg.get("weight", 1.0)

        for entry in feed.entries[:20]:
            nid = _news_id(entry)
            if nid in self._seen:
                continue

            self._seen.add(nid)
            self.stats["fetched"] += 1

            title = entry.get("title", "")
            summary = entry.get("summary", "") or entry.get("description", "")
            url = entry.get("link", "")

            # Parse published date
            published_at = datetime.now(timezone.utc).isoformat()
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                try:
                    import calendar
                    ts = calendar.timegm(entry.published_parsed)
                    published_at = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
                except Exception:
                    pass

            category, relevance = _categorize(title, summary)
            relevance *= weight

            item = {
                "id": nid,
                "source": source,
                "title": title,
                "summary": summary[:500],
                "url": url,
                "category": category,
                "published_at": published_at,
                "relevance_score": relevance,
            }

            _save_news(item)
            self.stats["new"] += 1

            # Fire signal for high-relevance items
            if relevance >= 0.5 and self.on_signal:
                self.stats["signals"] += 1
                logger.info(f"News signal [{category}] {title[:80]}")
                try:
                    self.on_signal(item)
                except Exception as e:
                    logger.error(f"Signal callback error: {e}")

    def get_stats(self) -> dict:
        return dict(self.stats)
