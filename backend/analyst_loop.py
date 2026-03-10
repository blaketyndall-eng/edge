"""
Analyst Loop
Claude runs as a standing intelligence analyst:
  - Every N minutes: reads recent news + market state → produces structured intelligence brief
  - Per open position: tracks living thesis, flags invalidation events
  - On demand: generates scenario analysis for underpriced tail events
"""

import json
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


def _init_analyst_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS analyst_briefs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            brief_type TEXT,
            content TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS thesis_updates (
            ticker TEXT NOT NULL,
            status TEXT,
            rationale TEXT,
            updated_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_briefs_type ON analyst_briefs(brief_type, created_at);
        CREATE INDEX IF NOT EXISTS idx_thesis_ticker ON thesis_updates(ticker, updated_at);
    """)
    conn.commit()
    conn.close()


def save_brief(brief_type: str, content: str):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "INSERT INTO analyst_briefs (brief_type, content, created_at) VALUES (?,?,?)",
        (brief_type, content, datetime.now(timezone.utc).isoformat())
    )
    conn.commit()
    conn.close()


def save_thesis_update(ticker: str, status: str, rationale: str):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "INSERT INTO thesis_updates (ticker, status, rationale, updated_at) VALUES (?,?,?,?)",
        (ticker, status, rationale, datetime.now(timezone.utc).isoformat())
    )
    conn.commit()
    conn.close()


def get_recent_briefs(brief_type: str = None, limit: int = 10) -> list[dict]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    if brief_type:
        rows = conn.execute(
            "SELECT * FROM analyst_briefs WHERE brief_type=? ORDER BY created_at DESC LIMIT ?",
            (brief_type, limit)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM analyst_briefs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_thesis_history(ticker: str) -> list[dict]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM thesis_updates WHERE ticker=? ORDER BY updated_at DESC LIMIT 20",
        (ticker,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


BRIEF_SYSTEM = """You are a quantitative intelligence analyst specializing in prediction market tail risks.
Your job is to identify where sub-3¢ prediction market contracts are mispriced given current world events.
Be concise, analytical, and specific. Avoid generic statements. Focus on actionable intelligence.
Return structured JSON only — no preamble, no markdown."""

BRIEF_PROMPT = """
Current timestamp: {timestamp}

RECENT NEWS (last {hours}h) — structured:
{news_json}

OPEN POSITIONS:
{positions_json}

TOP SCAN OPPORTUNITIES (by potential score):
{scan_json}

POLYMARKET DIVERGENCES (cross-market arbs):
{arb_json}

GRAPH MOVEMENTS (recent upstream price moves):
{movements_json}

Generate an intelligence brief. Return JSON only — no preamble:
{{
  "situation_summary": "2-3 sentence macro overview focusing on what matters for sub-3c tail risk contracts",
  "top_mispriced": [
    {{
      "ticker": "...",
      "reason": "Specific structural mispricing given current news/conditions",
      "confidence": "low|medium|high",
      "suggested_action": "buy|add|watch|exit"
    }}
  ],
  "tail_scenarios": [
    {{
      "scenario": "Specific plausible tail event in the next 30 days",
      "relevant_markets": ["ticker1"],
      "estimated_prob": 0.02,
      "current_kalshi_pricing": "above|below|fairly priced",
      "edge_thesis": "Why the market has it wrong"
    }}
  ],
  "thesis_alerts": [
    {{
      "ticker": "...",
      "alert": "Specific development affecting the thesis",
      "action": "hold|exit|add"
    }}
  ],
  "market_regime": "risk_on|risk_off|uncertain",
  "regime_rationale": "One sentence explaining the regime call",
  "next_watch_items": ["Specific item 1", "Specific item 2", "Specific item 3"],
  "correlation_warnings": ["Any cascade risks across open positions"]
}}
"""

THESIS_PROMPT = """
You are a prediction market analyst reviewing an open position.

Position: {ticker} — {title}
Entry Price: {entry_price}¢  (implied prob at entry: {implied_prob_pct}%)
Original Rationale: {original_reasons}
Days to Resolution: {days_to_resolution}
Current Price: {current_price}¢

Recent relevant news:
{relevant_news}

Is the original thesis still intact? Return JSON:
{{
  "status": "intact|weakened|strengthened|invalidated",
  "rationale": "1-2 sentence assessment",
  "action": "hold|exit|add",
  "confidence": "low|medium|high"
}}
"""


def _call_claude(prompt: str, max_tokens: int = 1500) -> Optional[str]:
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": max_tokens,
                "system": BRIEF_SYSTEM,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["content"][0]["text"].strip()
        # Strip markdown fences
        if text.startswith("```"):
            parts = text.split("```")
            text = parts[1] if len(parts) > 1 else text
            if text.startswith("json"):
                text = text[4:]
        return text.strip()
    except Exception as e:
        logger.error(f"Claude analyst call failed: {e}")
        return None


class AnalystLoop:
    def __init__(self, brief_interval_minutes: int = 15,
                 thesis_check_interval_minutes: int = 30):
        self.brief_interval = brief_interval_minutes * 60
        self.thesis_interval = thesis_check_interval_minutes * 60
        self._running = False
        self._thread = None
        self._last_brief = 0
        self._last_thesis = 0

        # These are set externally by the bot
        self.get_news_summary = None          # Callable -> str
        self.get_positions = None             # Callable -> list[dict]
        self.get_opportunities = None         # Callable -> list[dict]
        self.get_recent_news_fn = None        # Callable(hours, category) -> list[dict]
        self.get_arbs_fn = None               # Callable -> list[dict]  (NEW)
        self.get_movements_fn = None          # Callable -> list[dict]  (NEW)

        self.latest_brief: Optional[dict] = None
        self.stats = {"briefs_generated": 0, "thesis_checks": 0, "errors": 0}
        _init_analyst_table()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("AnalystLoop started")

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            now = time.time()

            if now - self._last_brief >= self.brief_interval:
                self._run_brief()
                self._last_brief = now

            if now - self._last_thesis >= self.thesis_interval:
                self._run_thesis_checks()
                self._last_thesis = now

            time.sleep(60)

    def _run_brief(self):
        """Generate intelligence brief from current state — structured JSON context."""
        logger.info("Analyst: generating intelligence brief...")
        import json as _json

        # News — structured list of recent high-relevance items
        news_json = "[]"
        if self.get_news_summary:
            try:
                news_summary = self.get_news_summary(hours=4)
                news_json = news_summary if news_summary else "[]"
            except Exception:
                news_json = "[]"

        # Positions — structured dicts
        positions_json = "[]"
        if self.get_positions:
            try:
                positions = self.get_positions()
                if positions:
                    slim = [{
                        "ticker": p.get("ticker"),
                        "title": p.get("title", "")[:80],
                        "entry_price_cents": p.get("entry_price_cents"),
                        "current_price_cents": p.get("current_price_cents") or p.get("entry_price_cents"),
                        "edge_category": p.get("edge_category"),
                        "days_to_resolution": p.get("days_to_resolution"),
                        "usd_deployed": p.get("usd_deployed"),
                        "reasons": (p.get("reasons") or [])[:2],
                    } for p in positions[:10]]
                    positions_json = _json.dumps(slim)
            except Exception:
                pass

        # Scan results — top opportunities with scores
        scan_json = "[]"
        if self.get_opportunities:
            try:
                opps = self.get_opportunities()
                if opps:
                    slim = [{
                        "ticker": o.get("ticker"),
                        "title": (o.get("title") or "")[:60],
                        "yes_ask_cents": o.get("yes_ask_cents"),
                        "total_score": o.get("total_score"),
                        "action": o.get("action"),
                        "edge_ratio": o.get("edge_ratio"),
                        "edge_category": o.get("edge_category"),
                        "arb_spread": o.get("arb_spread"),
                        "cascade_path": o.get("cascade_path"),
                    } for o in opps[:10]]
                    scan_json = _json.dumps(slim)
            except Exception:
                pass

        # Arbs and movements from shared state
        arb_json = "[]"
        movements_json = "[]"
        if self.get_arbs_fn:
            try:
                arbs = self.get_arbs_fn()
                arb_json = _json.dumps(arbs[:5]) if arbs else "[]"
            except Exception:
                pass
        if self.get_movements_fn:
            try:
                mv = self.get_movements_fn()
                movements_json = _json.dumps(mv[:10]) if mv else "[]"
            except Exception:
                pass

        prompt = BRIEF_PROMPT.format(
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            hours=4,
            news_json=news_json,
            positions_json=positions_json,
            scan_json=scan_json,
            arb_json=arb_json,
            movements_json=movements_json,
        )

        result = _call_claude(prompt, max_tokens=2500)
        if result:
            try:
                brief = _json.loads(result)
                self.latest_brief = brief
                save_brief("intelligence", result)
                self.stats["briefs_generated"] += 1
                logger.info(f"Analyst brief generated. Regime: {brief.get('market_regime')}")
            except _json.JSONDecodeError:
                logger.warning("Brief JSON parse failed")
                self.stats["errors"] += 1
        else:
            self.stats["errors"] += 1

    def _run_thesis_checks(self):
        """Check each open position's thesis against recent news."""
        if not self.get_positions:
            return

        try:
            positions = self.get_positions()
        except Exception:
            return

        for pos in positions[:10]:  # Limit to avoid excessive API calls
            try:
                self._check_position_thesis(pos)
                self.stats["thesis_checks"] += 1
            except Exception as e:
                logger.debug(f"Thesis check error for {pos.get('ticker')}: {e}")
            time.sleep(1)  # Rate limit

    def _check_position_thesis(self, pos: dict):
        ticker = pos.get("ticker", "")
        category = pos.get("edge_category", "")

        # Get relevant recent news
        relevant_news = ""
        if self.get_recent_news_fn:
            try:
                news = self.get_recent_news_fn(hours=12, category=category)
                if news:
                    relevant_news = "\n".join([f"- {n['title']}" for n in news[:5]])
            except Exception:
                pass

        if not relevant_news:
            return  # No relevant news, skip

        reasons = pos.get("reasons", [])
        if isinstance(reasons, str):
            import json as _json
            try:
                reasons = _json.loads(reasons)
            except Exception:
                reasons = [reasons]

        prompt = THESIS_PROMPT.format(
            ticker=ticker,
            title=pos.get("title", ""),
            entry_price=pos.get("entry_price_cents", "?"),
            implied_prob_pct=round((pos.get("implied_prob") or 0) * 100, 1),
            original_reasons="; ".join(reasons[:5]) if reasons else "Not recorded",
            days_to_resolution=pos.get("days_to_resolution", "?"),
            current_price=pos.get("current_price_cents") or pos.get("entry_price_cents", "?"),  # FIX: use actual current price
            relevant_news=relevant_news,
        )

        result = _call_claude(prompt, max_tokens=400)
        if result:
            try:
                update = json.loads(result)
                status = update.get("status", "intact")
                rationale = update.get("rationale", "")
                save_thesis_update(ticker, status, rationale)

                if status == "invalidated":
                    logger.warning(f"THESIS INVALIDATED: {ticker} — {rationale}")
                elif status == "strengthened":
                    logger.info(f"Thesis strengthened: {ticker} — {rationale}")
            except json.JSONDecodeError:
                pass

    def get_latest_brief(self) -> Optional[dict]:
        return self.latest_brief

    def get_stats(self) -> dict:
        return dict(self.stats)
