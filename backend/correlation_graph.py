"""
Correlation Graph
NetworkX-based directed graph of market dependencies.
When an upstream market moves, downstream markets are re-evaluated for mispricing.

Graph semantics:
  Node: Kalshi market ticker
  Edge A→B: "If A resolves YES, it meaningfully raises the probability of B resolving YES"
  Edge weight: estimated conditional probability boost (0.0 - 1.0)
"""

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import networkx as nx

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "logs" / "market_memory.db"


def _init_graph_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS graph_edges (
            source TEXT NOT NULL,
            target TEXT NOT NULL,
            weight REAL DEFAULT 0.5,
            relationship TEXT,
            created_at TEXT,
            PRIMARY KEY (source, target)
        );
        CREATE TABLE IF NOT EXISTS graph_movements (
            ticker TEXT NOT NULL,
            old_price REAL,
            new_price REAL,
            pct_change REAL,
            detected_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_movements_ticker ON graph_movements(ticker, detected_at);
    """)
    conn.commit()
    conn.close()


class CorrelationGraph:
    """
    Maintains a directed graph of market correlations.
    Detects cascade mispricings when upstream nodes move.
    """

    # Seed edges: domain-expert priors on common cascade relationships
    # Format: (upstream_ticker_pattern, downstream_ticker_pattern, weight, relationship)
    SEED_RELATIONSHIPS = [
        # Economic cascades
        ("FED-RATE", "UNEMPLOYMENT", 0.6, "rate_hike_unemployment"),
        ("FED-RATE", "HOUSING", 0.5, "rate_hike_housing"),
        ("FED-RATE", "BANK-STRESS", 0.4, "rate_hike_bank_stress"),
        ("INFLATION-CPI", "FED-RATE", 0.7, "inflation_triggers_hike"),
        ("BANK-FAIL", "CONTAGION", 0.6, "bank_contagion"),
        ("OIL-PRICE", "INFLATION-CPI", 0.5, "oil_inflation"),
        ("DEBT-CEILING", "DEFAULT", 0.8, "debt_ceiling_default"),
        # Geopolitical cascades
        ("CONFLICT", "SANCTIONS", 0.7, "conflict_sanctions"),
        ("SANCTIONS", "ENERGY-PRICE", 0.6, "sanctions_energy"),
        ("NUCLEAR", "CONFLICT-ESCALATE", 0.5, "nuclear_escalation"),
        # Political cascades
        ("ELECTION-UPSET", "POLICY-CHANGE", 0.6, "election_policy"),
        ("IMPEACH", "RESIGN", 0.4, "impeach_resign"),
    ]

    def __init__(self):
        self._lock = threading.Lock()
        self.G = nx.DiGraph()
        self._price_cache: dict[str, float] = {}
        self._last_claude_seed = 0   # Track last Claude seeding time
        _init_graph_table()
        self._load_from_db()

    def _load_from_db(self):
        conn = sqlite3.connect(str(DB_PATH))
        rows = conn.execute("SELECT source, target, weight, relationship FROM graph_edges").fetchall()
        conn.close()
        for source, target, weight, rel in rows:
            self.G.add_edge(source, target, weight=weight, relationship=rel)
        logger.info(f"Loaded {self.G.number_of_edges()} graph edges from DB")

    def add_edge(self, source: str, target: str, weight: float, relationship: str):
        with self._lock:
            self.G.add_edge(source, target, weight=weight, relationship=relationship)
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("""
            INSERT OR REPLACE INTO graph_edges (source, target, weight, relationship, created_at)
            VALUES (?,?,?,?,?)
        """, (source, target, weight, relationship, datetime.now(timezone.utc).isoformat()))
        conn.commit()
        conn.close()

    def infer_edges_from_markets(self, markets: list[dict]):
        """
        Auto-build graph edges from a list of market dicts by matching
        keyword patterns in titles.
        """
        keyword_groups = {
            "FED-RATE": ["fed rate", "federal reserve", "interest rate", "fomc", "bps"],
            "UNEMPLOYMENT": ["unemployment", "jobs report", "nonfarm", "layoffs"],
            "HOUSING": ["housing", "home price", "mortgage", "real estate"],
            "BANK-STRESS": ["bank failure", "bank stress", "fdic", "svb", "regional bank"],
            "INFLATION-CPI": ["inflation", "cpi", "pce", "price index"],
            "BANK-FAIL": ["bank fail", "collapse", "insolvency", "receivership"],
            "OIL-PRICE": ["oil", "opec", "crude", "energy price", "wti", "brent"],
            "DEBT-CEILING": ["debt ceiling", "debt limit", "fiscal cliff"],
            "DEFAULT": ["default", "sovereign debt", "missed payment"],
            "CONFLICT": ["war", "invasion", "military operation", "troops enter"],
            "SANCTIONS": ["sanctions", "sanctioned", "export controls"],
            "NUCLEAR": ["nuclear", "warhead", "enrichment", "icbm"],
            "ELECTION-UPSET": ["election", "upset", "polling", "voter"],
            "IMPEACH": ["impeach", "impeachment", "articles of impeachment"],
        }

        def classify(market: dict) -> Optional[str]:
            text = ((market.get("title") or "") + " " + (market.get("subtitle") or "")).lower()
            for group, keywords in keyword_groups.items():
                if any(kw in text for kw in keywords):
                    return group
            return None

        # Classify each market
        classified: dict[str, str] = {}
        for m in markets:
            group = classify(m)
            if group:
                classified[m["ticker"]] = group

        # Build edges based on seed relationships
        for ticker, group in classified.items():
            for source_pat, target_pat, weight, rel in self.SEED_RELATIONSHIPS:
                if group == source_pat:
                    # Find downstream markets
                    for t2, g2 in classified.items():
                        if g2 == target_pat and t2 != ticker:
                            self.add_edge(ticker, t2, weight, rel)
                elif group == target_pat:
                    for t2, g2 in classified.items():
                        if g2 == source_pat and t2 != ticker:
                            self.add_edge(t2, ticker, weight, rel)

    def claude_seed_edges(self, markets: list[dict], force: bool = False):
        """
        Use Claude to infer causal edges between actual Kalshi tickers.
        Runs at most once per hour unless forced.
        Only processes markets that are in the price filter (already sub-3c candidates).
        """
        import time as _time
        now = _time.time()
        if not force and (now - self._last_claude_seed) < 3600:
            return  # Rate limit to once per hour

        # Only seed from top 40 markets to keep prompt manageable
        sample = markets[:40]
        if len(sample) < 5:
            return

        import json as _json
        import requests as _req

        market_list = [{"ticker": m.get("ticker"), "title": m.get("title", "")[:80]}
                       for m in sample]

        prompt = f"""Given these Kalshi prediction market tickers and titles, identify causal relationships where event A resolving YES makes event B significantly more likely to resolve YES.

Markets:
{_json.dumps(market_list, indent=2)}

Return a JSON array of edges. Only include strong, clear causal links (weight > 0.4).
Format: [{{"source": "TICKER_A", "target": "TICKER_B", "weight": 0.0-1.0, "reason": "one sentence"}}]
Return [] if no strong relationships exist. No preamble, no markdown."""

        try:
            resp = _req.post(
                "https://api.anthropic.com/v1/messages",
                headers={"Content-Type": "application/json"},
                json={
                    "model": "claude-haiku-4-5-20251001",  # Use Haiku — cheaper for graph seeding
                    "max_tokens": 800,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=20,
            )
            resp.raise_for_status()
            text = resp.json()["content"][0]["text"].strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            edges = _json.loads(text.strip())
            added = 0
            for edge in edges:
                src = edge.get("source", "")
                tgt = edge.get("target", "")
                w = float(edge.get("weight", 0.5))
                rel = edge.get("reason", "claude_inferred")
                if src and tgt and src != tgt and w >= 0.4:
                    self.add_edge(src, tgt, w, rel)
                    added += 1
            self._last_claude_seed = now
            logger.info(f"Graph: Claude seeded {added} edges from {len(sample)} markets")
        except Exception as e:
            logger.debug(f"Claude graph seeding failed: {e}")

    def record_price_movement(self, ticker: str, new_price: float):
        """Track price changes and detect significant movements."""
        old_price = self._price_cache.get(ticker)
        self._price_cache[ticker] = new_price

        if old_price is None or old_price == 0:
            return None

        pct_change = (new_price - old_price) / old_price
        if abs(pct_change) < 0.2:  # Only care about 20%+ moves
            return None

        conn = sqlite3.connect(str(DB_PATH))
        conn.execute("""
            INSERT INTO graph_movements (ticker, old_price, new_price, pct_change, detected_at)
            VALUES (?,?,?,?,?)
        """, (ticker, old_price, new_price, pct_change, datetime.now(timezone.utc).isoformat()))
        conn.commit()
        conn.close()

        return {"ticker": ticker, "old_price": old_price, "new_price": new_price, "pct_change": pct_change}

    def get_downstream_mispricings(self, moved_ticker: str, price_change_pct: float,
                                   all_market_prices: dict[str, float]) -> list[dict]:
        """
        When `moved_ticker` has a significant price move, find all downstream
        markets that should be repriced based on graph edges.

        Returns list of {ticker, current_price, suggested_adjustment, path, reason}
        """
        if moved_ticker not in self.G:
            return []

        mispricings = []
        descendants = nx.descendants(self.G, moved_ticker)

        for downstream in descendants:
            if downstream not in all_market_prices:
                continue

            # Compute the path weight (product of edge weights along shortest path)
            try:
                path = nx.shortest_path(self.G, moved_ticker, downstream, weight=None)
                path_weight = 1.0
                for i in range(len(path) - 1):
                    edge_data = self.G[path[i]][path[i+1]]
                    path_weight *= edge_data.get("weight", 0.5)
            except nx.NetworkXNoPath:
                continue

            current_price = all_market_prices[downstream]
            # Estimated repricing: upstream moved X%, downstream should move X% * path_weight
            suggested_adjustment = price_change_pct * path_weight
            suggested_new_price = current_price * (1 + suggested_adjustment)

            if abs(suggested_adjustment) > 0.15 and current_price <= 3.0:
                rel = " → ".join(path)
                mispricings.append({
                    "ticker": downstream,
                    "current_price": current_price,
                    "suggested_price": round(suggested_new_price, 2),
                    "adjustment_pct": round(suggested_adjustment * 100, 1),
                    "path_weight": round(path_weight, 3),
                    "cascade_path": rel,
                    "upstream_mover": moved_ticker,
                    "upstream_change_pct": round(price_change_pct * 100, 1),
                })

        return sorted(mispricings, key=lambda x: abs(x["adjustment_pct"]), reverse=True)

    def get_graph_summary(self) -> dict:
        return {
            "nodes": self.G.number_of_nodes(),
            "edges": self.G.number_of_edges(),
            "top_hubs": sorted(
                [(n, self.G.out_degree(n)) for n in self.G.nodes()],
                key=lambda x: x[1], reverse=True
            )[:10],
        }

    def get_edges(self) -> list[dict]:
        return [
            {"source": u, "target": v, "weight": d.get("weight"), "relationship": d.get("relationship")}
            for u, v, d in self.G.edges(data=True)
        ]
