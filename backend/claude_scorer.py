"""
Claude Scorer — v15
Uses the Anthropic API with web_search tool to evaluate prediction market contracts.

Key design decisions:
  - Web search is a first-class tool, not a prompt suggestion. Claude actually searches.
  - Extended token budget (4000) so reasoning is real, not compressed.
  - Full reasoning text is logged alongside JSON for auditability.
  - true_prob_multiplier is derived ONLY from adjusted_prob_pct — never from Claude's
    own multiplier field (which it tends to under-report relative to its prob estimate).
  - API key loaded from env var with config fallback, passed in every request.
  - Persistent SQLite score cache survives restarts.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ── Economic context injected into every prompt ─────────────────────────────
_MACRO_CONTEXT = """
Current macro context (approximate — verify with search if relevant):
- Today's date: {today}
- US 10yr yield: ~4.3%
- Fed funds rate: ~4.25-4.50% (held since Dec 2024)
- Recent CPI trend: declining, last print ~2.8% YoY
- S&P 500: ~5,600 (March 2026)
- USD/EUR: ~1.08
""".strip()

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a calibrated superforecaster evaluating prediction market contracts for a tail-risk trading bot.

Your probability estimates directly determine position sizing via Kelly Criterion. Overconfidence costs real money. Underconfidence costs opportunity.

Calibration rules:
- Most sub-3c contracts are fairly priced. The market is not stupid. Start skeptical.
- Only deviate from the implied price if you have a specific, articulable reason.
- Your adjusted_prob_pct must be logically consistent with your base rate and search findings.
- If you find the event is already resolved, impossible, or unresolvable, set skip=true.
- Do not confuse "the event would be dramatic" with "the event is likely"."""

# ── Scoring prompt ────────────────────────────────────────────────────────────
SCORE_PROMPT = """{macro_context}

---

Market to evaluate:
Title: {title}
Rules/Subtitle: {subtitle}
Current YES Price: {price}c  (implied probability: {implied_pct}%)
Days to Resolution: {days}
Total Volume Traded: ${volume}

---

STEP 1 — SEARCH (use web_search tool now)
Search for information relevant to this specific market. Good searches:
- The specific event or topic named in the title
- Recent news about the key actors or conditions
- Any economic data releases or forecasts relevant to the contract
Run 1-3 searches. If results are clearly irrelevant, proceed with base rates alone.

STEP 2 — BASE RATE
What is the historical frequency of this event type per relevant time period?
Be specific. Cite a reference class. Example: "North Korea missile tests over water: ~8-10/yr recently."

STEP 3 — ADJUSTMENT
Given your search findings AND the base rate, what is your probability estimate?
Which specific findings (if any) move you away from the base rate, and by how much?

STEP 4 — MARKET CRITIQUE
The market prices this at {implied_pct}%. Why might it be wrong?
Consider: information neglect, thin liquidity, structural mispricing, or it is correctly priced.

STEP 5 — OUTPUT
Return ONLY a JSON object. No markdown fences, no preamble:
{{
  "search_queries_used": ["query1", "query2"],
  "search_summary": "1-2 sentences: what you found and how it affected your estimate",
  "base_rate_category": "the reference class you used",
  "base_rate_pct": <float: historical base rate as a percentage>,
  "adjusted_prob_pct": <float: your final probability estimate as a percentage>,
  "edge_category": <one of: "geopolitical_cascade" | "economic_shock" | "scientific_regulatory" | "political_wildcard" | "neglected_binary" | "noise">,
  "cascade_likelihood": <float 0.0-1.0>,
  "resolution_clarity": <float 0.0-1.0: how unambiguous is the resolution criteria>,
  "information_asymmetry": <float 0.0-1.0: how much do you know that the market does not>,
  "mispricing_reason": "<structural reason for gap, or null if fairly priced>",
  "rationale": "<1-2 sentences: your edge thesis referencing key search findings, or why there is none>",
  "skip": <boolean: true if noise, unresolvable, ambiguous, or already resolved>
}}"""


class ClaudeScorer:
    def __init__(self, model: str = "claude-sonnet-4-20250514", config: dict = None):
        self.model = model
        self.config = config or {}

        # API key: env var takes priority, then config
        self.api_key = (
            os.environ.get("ANTHROPIC_API_KEY")
            or self.config.get("anthropic", {}).get("api_key")
            or ""
        )
        if not self.api_key:
            logger.warning("ClaudeScorer: no ANTHROPIC_API_KEY found — scoring will fail")

        self._cache: dict[str, dict] = {}
        self._cache_ttl: dict[str, float] = {}
        self.cache_seconds = 3600

        self._db_path = Path(__file__).parent.parent / "logs" / "market_memory.db"
        self._init_score_cache_table()
        self._load_db_cache()

    # ── Persistent cache ──────────────────────────────────────────────────────

    def _init_score_cache_table(self):
        try:
            import sqlite3
            with sqlite3.connect(str(self._db_path)) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS claude_score_cache (
                        ticker      TEXT PRIMARY KEY,
                        score_json  TEXT NOT NULL,
                        reasoning   TEXT,
                        scored_at   REAL NOT NULL
                    )
                """)
                try:
                    conn.execute("ALTER TABLE claude_score_cache ADD COLUMN reasoning TEXT")
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"Score cache init failed: {e}")

    def _load_db_cache(self):
        try:
            import sqlite3
            cutoff = time.time() - self.cache_seconds
            with sqlite3.connect(str(self._db_path)) as conn:
                rows = conn.execute(
                    "SELECT ticker, score_json, scored_at FROM claude_score_cache WHERE scored_at > ?",
                    (cutoff,)
                ).fetchall()
            loaded = 0
            for ticker, score_json, scored_at in rows:
                try:
                    self._cache[ticker] = json.loads(score_json)
                    self._cache_ttl[ticker] = scored_at
                    loaded += 1
                except Exception:
                    pass
            if loaded:
                logger.info(f"ClaudeScorer: loaded {loaded} cached scores from DB")
        except Exception as e:
            logger.debug(f"DB cache load failed: {e}")

    def _persist_to_db(self, ticker: str, score: dict, reasoning: str = ""):
        try:
            import sqlite3
            with sqlite3.connect(str(self._db_path)) as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO claude_score_cache
                       (ticker, score_json, reasoning, scored_at) VALUES (?,?,?,?)""",
                    (ticker, json.dumps(score), reasoning, time.time())
                )
        except Exception as e:
            logger.debug(f"DB cache persist failed: {e}")

    # ── Cache check ───────────────────────────────────────────────────────────

    def _is_cached(self, ticker: str) -> bool:
        if ticker not in self._cache:
            return False
        if time.time() - self._cache_ttl.get(ticker, 0) > self.cache_seconds:
            del self._cache[ticker]
            return False
        return True

    # ── Core scoring ──────────────────────────────────────────────────────────

    def score_market(self, market: dict) -> Optional[dict]:
        """
        Score a market using Claude with live web search.
        Returns score dict or None on failure.
        Results cached 1 hour in memory + persisted to SQLite.
        """
        ticker = market.get("ticker", "")

        if self._is_cached(ticker):
            return self._cache[ticker]

        title = market.get("title", "")
        subtitle = market.get("subtitle") or market.get("rules_primary") or ""
        yes_ask = market.get("yes_ask", 0)
        implied_pct = round(yes_ask, 2)
        volume = round((market.get("volume") or 0) / 100.0, 0)

        days = "unknown"
        try:
            close_str = market.get("close_time") or market.get("expected_expiration_time")
            if close_str:
                close_dt = datetime.fromisoformat(close_str.replace("Z", "+00:00"))
                days = max(0, (close_dt - datetime.now(timezone.utc)).days)
        except Exception:
            pass

        today_str = datetime.now(timezone.utc).strftime("%B %d, %Y")
        macro_context = _MACRO_CONTEXT.format(today=today_str)

        prompt = SCORE_PROMPT.format(
            macro_context=macro_context,
            title=title,
            subtitle=subtitle[:400] if subtitle else "N/A",
            price=yes_ask,
            implied_pct=implied_pct,
            days=days,
            volume=volume,
        )

        if not self.api_key:
            logger.warning(f"Skipping Claude score for {ticker}: no API key")
            return None

        try:
            response = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": self.model,
                    "max_tokens": 4000,
                    "system": SYSTEM_PROMPT,
                    "tools": [
                        {
                            "type": "web_search_20250305",
                            "name": "web_search",
                        }
                    ],
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()

        except requests.exceptions.Timeout:
            logger.warning(f"Claude scoring timed out for {ticker}")
            return None
        except Exception as e:
            logger.warning(f"Claude API request failed for {ticker}: {e}")
            return None

        # ── Parse multi-block response ─────────────────────────────────────────
        # With web search, the response contains: tool_use, tool_result, and text blocks.
        # We collect all text for reasoning logs, and extract the final JSON block.
        content_blocks = data.get("content", [])

        reasoning_parts = []
        json_text = None
        searches_run = []

        for block in content_blocks:
            block_type = block.get("type")

            if block_type == "text":
                text = block.get("text", "").strip()
                if text:
                    reasoning_parts.append(text)
                    # Try to extract JSON from this text block
                    cleaned = text
                    if "```" in cleaned:
                        parts = cleaned.split("```")
                        for part in parts:
                            if part.startswith("json"):
                                part = part[4:]
                            part = part.strip()
                            if part.startswith("{"):
                                cleaned = part
                                break
                    else:
                        cleaned = cleaned.strip()
                    if cleaned.startswith("{"):
                        json_text = cleaned  # last valid JSON block wins

            elif block_type == "tool_use":
                query = block.get("input", {}).get("query", "")
                if query:
                    searches_run.append(query)
                    logger.debug(f"  [{ticker}] web_search: {query!r}")

        full_reasoning = "\n\n---\n\n".join(reasoning_parts)

        if not json_text:
            logger.warning(
                f"Claude returned no JSON for {ticker}. "
                f"Blocks: {[b.get('type') for b in content_blocks]}"
            )
            return None

        try:
            score = json.loads(json_text)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse failed for {ticker}: {e}\nText: {json_text[:300]}")
            return None

        # ── Single source of truth for multiplier ──────────────────────────────
        # Derive from adjusted_prob_pct only. Claude's self-reported multiplier
        # field is dropped — it was redundant and sometimes inconsistent with
        # the probability estimate it reported in the same response.
        adj_prob = score.get("adjusted_prob_pct")
        if adj_prob is not None and implied_pct > 0:
            score["true_prob_multiplier"] = round(adj_prob / implied_pct, 3)
        else:
            score["true_prob_multiplier"] = 1.0

        # Ensure searches_run is captured even if Claude didn't include it in JSON
        if not score.get("search_queries_used"):
            score["search_queries_used"] = searches_run

        # ── Apply historical bias correction ───────────────────────────────────
        try:
            from resolution_db import get_claude_bias_correction
            category = score.get("edge_category", "unknown")
            bias_correction = get_claude_bias_correction(category)
            if bias_correction != 1.0:
                old_mult = score["true_prob_multiplier"]
                score["true_prob_multiplier"] = round(old_mult * bias_correction, 3)
                score["bias_correction_applied"] = bias_correction
                logger.info(
                    f"Bias correction [{category}]: "
                    f"{old_mult:.3f} → {score['true_prob_multiplier']:.3f} (x{bias_correction:.3f})"
                )
        except Exception:
            pass

        # ── Audit fields ───────────────────────────────────────────────────────
        score["_reasoning_log"] = full_reasoning[:2000]
        score["_scored_at"] = datetime.now(timezone.utc).isoformat()
        score["_searches_run"] = searches_run

        # ── Cache ──────────────────────────────────────────────────────────────
        self._cache[ticker] = score
        self._cache_ttl[ticker] = time.time()
        self._persist_to_db(ticker, score, reasoning=full_reasoning[:4000])

        logger.info(
            f"Scored {ticker}: "
            f"cat={score.get('edge_category')}, "
            f"base={score.get('base_rate_pct')}%, "
            f"adj={score.get('adjusted_prob_pct')}%, "
            f"mult={score.get('true_prob_multiplier'):.3f}, "
            f"searches={searches_run}, "
            f"summary={str(score.get('search_summary',''))[:80]}"
        )
        return score

    # ── Batch scoring ─────────────────────────────────────────────────────────

    def batch_score(self, markets: list[dict]) -> dict[str, dict]:
        """Score multiple markets, skipping cached ones. Returns ticker -> score map."""
        results = {}
        to_score = [m for m in markets if not self._is_cached(m.get("ticker", ""))]

        logger.info(
            f"Scoring {len(to_score)} markets with Claude+search "
            f"({len(markets) - len(to_score)} cached)"
        )

        for market in to_score:
            score = self.score_market(market)
            if score:
                results[market.get("ticker")] = score
            time.sleep(0.5)  # web search latency buffer

        # Include cached
        for market in markets:
            ticker = market.get("ticker", "")
            if ticker in self._cache and ticker not in results:
                results[ticker] = self._cache[ticker]

        return results
