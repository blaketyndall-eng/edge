"""
Kalshi Tail Risk Bot v3 — Intelligence Web Edition
Full system: Potential Engine + News Monitor + Correlation Graph +
             Polymarket Bridge + Resolution DB + Analyst Loop
"""

import json
import logging
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import yaml

import market_memory
from kalshi_client import KalshiClient
from edge_engine import EdgeEngine
from claude_scorer import ClaudeScorer
from potential_engine import PotentialEngine, PotentialScore
from news_monitor import NewsMonitor, get_recent_news, get_news_summary
from correlation_graph import CorrelationGraph
from polymarket_bridge import PolymarketBridge
from resolution_db import ResolutionTracker, get_calibration_multiplier, get_all_calibration
from analyst_loop import AnalystLoop, get_recent_briefs, get_thesis_history
from event_calendar import EventCalendar
from specialist_base import SpecialistRegistry
from alerts import TelegramAlerter
from tier_system import TierClassifier, TIERS, get_tier_exit_config
from auto_improvement import AutoImprovementAgent
from fda_specialist import FDASpecialist
from economic_specialist import EconomicSpecialist
from geopolitical_specialist import GeopoliticalSpecialist
from legislative_specialist import LegislativeSpecialist

logger = logging.getLogger(__name__)


class BotState:
    def __init__(self):
        self._lock = threading.Lock()
        self._state = {
            "status": "stopped",
            "last_scan": None,
            "scan_count": 0,
            "markets_scanned": 0,
            "opportunities_found": 0,
            "trades_executed": 0,
            "balance": 0.0,
            "total_deployed": 0.0,
            "open_positions": [],
            "recent_scores": [],        # PotentialScore rankings
            "exit_signals": [],
            "scan_log": [],
            "errors": [],
            "pnl": {"total": 0, "trades": 0, "wins": 0},
            "intelligence": {
                "news_stats": {},
                "poly_stats": {},
                "analyst_stats": {},
                "graph_summary": {},
                "arb_opportunities": [],
                "calibration": [],
                "latest_brief": None,
            },
            "recent_movements": [],
        }

    def update(self, **kwargs):
        with self._lock:
            for k, v in kwargs.items():
                if k == "intelligence":
                    self._state["intelligence"].update(v)
                else:
                    self._state[k] = v

    def get(self) -> dict:
        with self._lock:
            return dict(self._state)

    def add_scan_log(self, msg: str):
        with self._lock:
            entry = {"time": datetime.now(timezone.utc).isoformat(), "msg": msg}
            self._state["scan_log"] = [entry] + self._state["scan_log"][:199]

    def add_error(self, msg: str):
        with self._lock:
            entry = {"time": datetime.now(timezone.utc).isoformat(), "msg": msg}
            self._state["errors"] = [entry] + self._state["errors"][:49]


class TailRiskBot:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        market_memory.init_db()

        self.client = KalshiClient(
            api_key=self.config["kalshi"]["api_key"],
            api_secret=self.config["kalshi"]["api_secret"],
            base_url=self.config["kalshi"]["base_url"],
            demo_mode=self.config["kalshi"].get("demo_mode", False),
        )

        # Intelligence Web components
        self.claude_scorer = ClaudeScorer(config=self.config) if self.config.get("use_claude_scoring", True) else None
        self.edge_engine = EdgeEngine(self.config, claude_scorer=self.claude_scorer, memory=market_memory)
        self.graph = CorrelationGraph()

        self.news_monitor = NewsMonitor(
            on_signal=self._on_news_signal,
            poll_interval=self.config.get("news_poll_interval", 120),
        )

        self.poly_bridge = PolymarketBridge(
            poll_interval=self.config.get("poly_poll_interval", 300),
        )

        self.resolution_tracker = ResolutionTracker(
            kalshi_client=self.client,
            poll_interval=3600,
        )

        # ── Specialist Registry ──────────────────────────────────────────────────
        self.specialist_registry = SpecialistRegistry()
        self.specialist_registry.register(FDASpecialist())
        self.specialist_registry.register(EconomicSpecialist())
        self.specialist_registry.register(GeopoliticalSpecialist())
        self.specialist_registry.register(LegislativeSpecialist())

        self.potential_engine = PotentialEngine(
            config=self.config,
            edge_engine=self.edge_engine,
            correlation_graph=self.graph,
            news_monitor_fn=get_recent_news,
            polymarket_bridge=self.poly_bridge,
            resolution_db=type("RDB", (), {"get_calibration_multiplier": staticmethod(get_calibration_multiplier)})(),
            event_calendar=EventCalendar(),
            specialist_registry=self.specialist_registry,
        )

        self.analyst = AnalystLoop(
            brief_interval_minutes=self.config.get("analyst_brief_minutes", 15),
            thesis_check_interval_minutes=self.config.get("thesis_check_minutes", 30),
        )
        self.analyst.get_news_summary = lambda hours=4: get_news_summary(hours=hours)
        self.analyst.get_positions = market_memory.get_open_positions_db
        self.analyst.get_opportunities = lambda: self.state.get().get("recent_scores", [])
        self.analyst.get_recent_news_fn = get_recent_news
        self.analyst.get_arbs_fn = lambda: self.state.get().get("intelligence", {}).get("arb_opportunities", [])
        self.analyst.get_movements_fn = lambda: self.state.get().get("recent_movements", [])

        self.state = BotState()
        self._running = False
        self._suppressed_tickers: dict[str, int] = {}  # ticker → scan_count when suppression expires
        self._time_gate_penalty = 0.0
        self._thread: Optional[threading.Thread] = None
        self._price_updater_thread: Optional[threading.Thread] = None
        self._current_markets: list[dict] = []
        self._recent_movements: list[dict] = []
        self.alerter = TelegramAlerter(config)

        # Tier classifier and auto-improvement agent
        self.tier_classifier = TierClassifier()
        self.improvement_agent = AutoImprovementAgent(
            config=self.config,
            config_path=str(Path(__file__).parent.parent / "config" / "config.yaml"),
        )

        self._setup_logging()

    def _setup_logging(self):
        log_cfg = self.config.get("logging", {})
        log_file = log_cfg.get("log_file", "logs/bot.log")
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        level = getattr(logging, log_cfg.get("level", "INFO"))
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )

    def start(self):
        if self._running:
            return
        self._running = True
        self.state.update(status="running")

        self.news_monitor.start()
        self.poly_bridge.start()
        self.resolution_tracker.start()
        self.analyst.start()
        self.improvement_agent.start()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._price_updater_thread = threading.Thread(target=self._price_updater_loop, daemon=True)
        self._price_updater_thread.start()
        logger.info("Bot v6 started — tiers, learning agent, price updater, and intelligence web active.")

    def stop(self):
        self._running = False
        self.news_monitor.stop()
        self.poly_bridge.stop()
        self.resolution_tracker.stop()
        self.analyst.stop()
        self.improvement_agent.stop()
        self.state.update(status="stopped")
        logger.info("Bot stopped.")

    def _price_updater_loop(self):
        """
        Background thread: polls current price for every open position every 60s.
        Writes to current_price_cents in DB so exit signals have live data.
        Also updates days_to_resolution as time passes.
        Also checks for resolved positions and closes them at final price.
        """
        UPDATE_INTERVAL = 60  # seconds
        while self._running:
            try:
                positions = market_memory.get_open_positions_db()
                for pos in positions:
                    ticker = pos["ticker"]
                    try:
                        market = self.client.get_market(ticker)
                        mkt_data = market.get("market", {})
                        current_price = mkt_data.get("yes_ask") or mkt_data.get("last_price") or 0
                        if current_price > 0:
                            market_memory.update_position_field(ticker, "current_price_cents", current_price)

                            # ── Peak price tracking (for trailing stop) ──────────
                            # Record the highest price seen since entry so the
                            # trailing stop in evaluate_exit can protect gains.
                            current_peak = pos.get("peak_price_cents") or 0
                            if current_price > current_peak:
                                market_memory.update_position_field(ticker, "peak_price_cents", current_price)

                        # ── Resolution detection ─────────────────────────────────
                        status = mkt_data.get("status", "")
                        result = mkt_data.get("result", "")
                        if status in ("resolved", "settled") and result in ("yes", "no"):
                            final_price = 99.0 if result == "yes" else 1.0
                            self.state.add_scan_log(
                                f"🏁 RESOLVED: {ticker} → {result.upper()} "
                                f"(entry {pos['entry_price_cents']}¢ → final {final_price}¢)"
                            )
                            self._execute_exit(pos, final_price, fraction=1.0)
                            continue

                        # Refresh days_to_resolution
                        close_str = mkt_data.get("close_time") or mkt_data.get("expected_expiration_time")
                        if close_str:
                            from datetime import datetime, timezone
                            close_dt = datetime.fromisoformat(close_str.replace("Z", "+00:00"))
                            days_left = max(0, (close_dt - datetime.now(timezone.utc)).days)
                            market_memory.update_position_field(ticker, "days_to_resolution", days_left)

                            # Warn if position near resolution
                            tier = pos.get("tier", "beige")
                            tier_exits = get_tier_exit_config(tier)
                            if days_left <= tier_exits["max_hold_days"]:
                                self.state.add_scan_log(
                                    f"⏰ {ticker} resolves in {days_left}d — within {tier.upper()} "
                                    f"max hold ({tier_exits['max_hold_days']}d)"
                                )
                    except Exception as e:
                        logger.debug(f"Price update failed for {ticker}: {e}")
            except Exception as e:
                logger.debug(f"Price updater loop error: {e}")
            time.sleep(UPDATE_INTERVAL)

    def _loop(self):
        while self._running:
            try:
                self._scan_and_trade()
            except Exception as e:
                logger.error(f"Scan loop error: {e}", exc_info=True)
                self.state.add_error(str(e))
            interval = self.config["scanner"].get("scan_interval_seconds", 60)
            time.sleep(interval)

    def _on_news_signal(self, news_item: dict):
        """Callback fired by NewsMonitor for high-relevance news. Triggers immediate re-scan."""
        self.state.add_scan_log(
            f"[NEWS SIGNAL] [{news_item['category']}] {news_item['title'][:80]}"
        )
        # Trigger immediate scan if bot is running
        if self._running and self._current_markets:
            threading.Thread(target=self._quick_rescan, daemon=True).start()

    def _quick_rescan(self):
        """Fast re-evaluation of current markets triggered by news signal."""
        try:
            balance = self.client.get_balance()
            reserve = balance * self.config["funds"].get("reserve_pct", 0.10)
            deployable = balance - reserve
            self._score_and_execute(self._current_markets, deployable)
        except Exception as e:
            logger.error(f"Quick rescan error: {e}")

    def _compute_time_gate_penalty(self) -> float:
        """
        Returns a score penalty (added to min_score requirement) based on time-of-day/week.

        Rationale: Kalshi tail-risk markets at 1-3¢ have very thin order books.
        Off-hours liquidity drops further — bid/ask spreads widen, slippage increases.
        Rather than skip scanning entirely, we raise the bar so only strong signals
        justify paying wider spreads.

        Penalty schedule (ET):
          Weekday market hours (9am–5pm ET): +0.0 (no penalty)
          Weekday evening (5pm–10pm ET):     +1.5 (moderate thinning)
          Weekday overnight (10pm–7am ET):   +2.5 (very thin)
          Weekend (all hours):               +2.0 (minimal activity)
        """
        import pytz
        try:
            et = pytz.timezone("America/New_York")
            now_et = datetime.now(et)
            hour = now_et.hour
            weekday = now_et.weekday()  # 0=Mon, 6=Sun

            if weekday >= 5:          # Saturday or Sunday
                return 2.0
            if 9 <= hour < 17:        # 9am–5pm ET weekday
                return 0.0
            if 17 <= hour < 22:       # 5pm–10pm ET weekday
                return 1.5
            return 2.5                # Overnight
        except Exception:
            return 0.0  # Fail open — don't block on tz library issues

    def _scan_and_trade(self):
        scan_count = self.state.get()["scan_count"] + 1
        self.state.update(scan_count=scan_count, last_scan=datetime.now(timezone.utc).isoformat())
        self.state.add_scan_log(f"Scan #{scan_count} started")

        try:
            balance = self.client.get_balance()
            reserve = balance * self.config["funds"].get("reserve_pct", 0.10)
            deployable = balance - reserve
            self.state.update(balance=balance)
        except Exception as e:
            self.state.add_error(f"Balance fetch failed: {e}")
            return

        self._cancel_stale_orders()
        exit_signals = self._check_exits()
        self.state.update(exit_signals=[self._exit_to_dict(s) for s in exit_signals])

        # Hard age cap: force-exit positions older than 35 days (platform risk)
        try:
            aged_out = self._check_hard_age_cap(market_memory.get_open_positions_db())
            for pos in aged_out:
                current_price = pos.get("current_price_cents") or pos.get("entry_price_cents", 1)
                self.state.add_scan_log(
                    f"⏱️ HARD AGE CAP: {pos['ticker']} held {pos.get('opened_at','?')} — "
                    f"forcing exit at {current_price:.1f}¢ (35d platform risk limit)"
                )
                self._execute_exit(pos, current_price, fraction=1.0)
        except Exception as e:
            logger.error(f"Hard age cap check failed: {e}")

        # ── Drawdown circuit breaker ─────────────────────────────────────────────
        # If 7-day realized P&L drops below -15% of bankroll, pause new entries
        # for 24h. Prevents a bad week compounding into a catastrophic run.
        if self._is_drawdown_breaker_active(balance):
            self.state.add_scan_log(
                "⛔ CIRCUIT BREAKER ACTIVE: 7-day drawdown exceeds -15% of bankroll. "
                "New entries paused — exits and monitoring continue."
            )
            try:
                threshold = self.config.get("risk", {}).get("drawdown_breaker_pct", 0.15)
                self.alerter.alert_circuit_breaker(drawdown_pct=threshold, balance=balance)
            except Exception:
                pass
            # Still run exits and monitoring — just skip entry scoring
            return

        # ── Time-of-day scan gating ─────────────────────────────────────────────
        # Off-hours (evenings ET, weekends) have thinner books and wider effective
        # spreads. On a 2¢ contract with a 1¢ bid/ask spread, we pay 50% extra.
        # Gate: raise the minimum composite score threshold during off-hours so
        # only high-conviction signals pass. Still scan (for exits), but tighten entry.
        self._time_gate_penalty = self._compute_time_gate_penalty()
        if self._time_gate_penalty > 0:
            self.state.add_scan_log(
                f"⏰ Off-hours gate: min_score raised +{self._time_gate_penalty:.1f}pts "
                f"(thinner books, wider spreads)"
            )

        # Fetch markets
        ceiling = self.config["scanner"]["price_ceiling_cents"]
        floor = self.config["scanner"]["price_floor_cents"]
        markets = self.client.get_all_markets_under_price(ceiling, floor)
        self._current_markets = markets
        self.state.update(markets_scanned=len(markets))
        self.state.add_scan_log(f"Found {len(markets)} markets in price range")

        # Update graph with market relationships
        self.graph.infer_edges_from_markets(markets)
        self.graph.claude_seed_edges(markets)  # Claude-inferred edges, rate-limited to 1/hr

        # Update Polymarket bridge with current markets
        self.poly_bridge.update_kalshi_markets(markets)

        # Run specialist agents across all markets before scoring
        # This pre-computes arb/consensus/resolution signals for O(1) lookup during scoring
        try:
            self.specialist_registry.run_full_scan(markets)
            sigs = self.specialist_registry.get_all_signals()
            if sigs:
                self.state.add_scan_log(
                    f"Specialists: {len(sigs)} signals ("
                    f"{sum(1 for s in sigs if s['specialist']=='intra_arb')} intra-arb, "
                    f"{sum(1 for s in sigs if s['specialist']=='consensus')} consensus, "
                    f"{sum(1 for s in sigs if s['specialist']=='resolution')} resolution)"
                )
                self.state.update(
                    intelligence={**self.state.get().get("intelligence", {}),
                                  "specialist_signals": sigs[:20]}
                )
        except Exception as e:
            logger.debug(f"Specialist scan error: {e}")

        # Build price map and detect movements
        all_prices = {m["ticker"]: m.get("yes_ask", 0) for m in markets}
        self._detect_movements(all_prices)

        trades_this_scan = self._score_and_execute(markets, deployable)
        total_trades = self.state.get()["trades_executed"] + trades_this_scan
        self.state.update(trades_executed=total_trades)

        # Refresh positions
        try:
            positions = market_memory.get_open_positions_db()
            self.state.update(open_positions=positions)
            deployed = sum(p.get("usd_deployed", 0) or 0 for p in positions)
            self.state.update(total_deployed=deployed)
        except Exception as e:
            self.state.add_error(f"Position refresh failed: {e}")

        pnl = market_memory.get_total_pnl()
        self.state.update(pnl=pnl)

        # Intelligence web status update
        from polymarket_bridge import get_recent_arbs
        self.state.update(intelligence={
            "news_stats": self.news_monitor.get_stats(),
            "poly_stats": self.poly_bridge.get_stats(),
            "analyst_stats": self.analyst.get_stats(),
            "graph_summary": self.graph.get_graph_summary(),
            "arb_opportunities": get_recent_arbs(hours=6),
            "calibration": get_all_calibration(),
            "latest_brief": self.analyst.get_latest_brief(),
        })

        self.state.add_scan_log(f"Scan #{scan_count} complete. {trades_this_scan} trades placed.")

    def _detect_movements(self, all_prices: dict[str, float]):
        """Record price movements and update state."""
        movements = []
        for ticker, price in all_prices.items():
            movement = self.graph.record_price_movement(ticker, price)
            if movement:
                movements.append(movement)
                self.state.add_scan_log(
                    f"PRICE MOVE: {ticker} {movement['old_price']}¢ → {movement['new_price']}¢ "
                    f"({movement['pct_change']*100:+.0f}%)"
                )
        self._recent_movements = movements
        self.state.update(recent_movements=movements)

    def _score_and_execute(self, markets: list[dict], deployable: float) -> int:
        """Run potential engine, display results, execute top opportunities."""
        all_prices = {m["ticker"]: m.get("yes_ask", 0) for m in markets}

        scores = self.potential_engine.rank_markets(
            markets=markets,
            bankroll=deployable,
            all_market_prices=all_prices,
            recent_movements=self._recent_movements,
        )

        self.state.update(
            opportunities_found=len(scores),
            recent_scores=[self._score_to_dict(s) for s in scores[:25]],
        )
        self.state.add_scan_log(
            f"Potential engine: {len(scores)} scored, "
            f"{sum(1 for s in scores if s.action=='strong_buy')} STRONG BUY, "
            f"{sum(1 for s in scores if s.action=='buy')} BUY"
        )

        # Execute buys
        open_tickers = market_memory.get_open_tickers_db()
        open_positions = market_memory.get_open_positions_db()
        max_positions = self.config["funds"].get("max_open_positions", 30)
        max_category_pct = self.config["funds"].get("max_category_pct", 0.30)
        # Fix F: Sequential entry cap. Deploying 15 positions simultaneously
        # amplifies price impact, prevents calibration feedback between fills,
        # and burns API budget. Cap new entries per scan; overflow queues to next.
        max_new_per_scan = self.config["funds"].get("max_new_per_scan", 5)
        trades = 0

        # Build current category counts and tier counts for concentration checks
        from collections import Counter
        category_counts = Counter(p.get("edge_category", "unknown") for p in open_positions)
        tier_counts = Counter(p.get("tier", "beige") for p in open_positions)
        green_count = tier_counts.get("green", 0)

        # Apply time-of-day gate: raise effective min_score during off-hours
        time_penalty = getattr(self, "_time_gate_penalty", 0.0)
        base_min_score = self.config.get("scanner", {}).get("min_score", 3.5)
        effective_min_score = base_min_score + time_penalty

        for score in scores:
            if not self._running:
                break
            if score.action not in ("buy", "strong_buy"):
                continue
            if score.ticker in open_tickers:
                continue
            # Time-of-day gate: skip low-conviction signals during off-hours
            if time_penalty > 0 and score.total_score < effective_min_score:
                continue
            if len(open_tickers) >= max_positions:
                break
            if trades >= max_new_per_scan:
                self.state.add_scan_log(
                    f"Entry cap reached ({max_new_per_scan}/scan) — "
                    f"remaining signals queue to next scan"
                )
                break

            # Classify tier early so all guards can use it
            tier_decision = None
            try:
                specialist_sig = None
                if hasattr(self, 'specialist_registry'):
                    try:
                        result = self.specialist_registry.query({"ticker": score.ticker})
                        specialist_sig = result.get("primary")
                    except Exception:
                        pass
                tier_decision = self.tier_classifier.classify(score, specialist_sig)
                if tier_decision.tier == "skip":
                    logger.debug(f"Tier skip: {score.ticker} — {tier_decision.reasons}")
                    continue
            except Exception as e:
                logger.error(f"Tier classification failed for {score.ticker}: {e}")
                continue

            # GREEN concentration cap — GREEN positions share underlying macro risk.
            # Cap GREEN at 40% of portfolio to avoid correlated shock wipeout.
            if tier_decision.tier == "green":
                max_green_pct = self.config.get("risk", {}).get("max_green_pct", 0.40)
                total_pos = len(open_tickers)
                if total_pos > 0 and (green_count / total_pos) >= max_green_pct:
                    self.state.add_scan_log(
                        f"🟢 GREEN cap: skipped {score.ticker} "
                        f"({green_count}/{total_pos} positions already GREEN, "
                        f"limit {max_green_pct*100:.0f}%)"
                    )
                    continue

            # Category concentration guard
            if len(open_tickers) > 0:
                cat_pct = category_counts.get(score.edge_category, 0) / len(open_tickers)
                if cat_pct >= max_category_pct:
                    logger.info(
                        f"Skipping {score.ticker}: category '{score.edge_category}' "
                        f"at {cat_pct*100:.0f}% concentration (limit {max_category_pct*100:.0f}%)"
                    )
                    self.state.add_scan_log(
                        f"Concentration limit: skipped {score.ticker} ({score.edge_category} full)"
                    )
                    continue

            # Anti-self-impact guard — suppress correlated tickers for 2 scans
            # after a fill. Thin books mean our own order can move the ask on
            # a correlated market; we wait for it to settle before re-evaluating.
            current_scan = self.state.get().get("scan_count", 0)
            self._suppressed_tickers = {
                t: exp for t, exp in self._suppressed_tickers.items()
                if exp > current_scan
            }
            if score.ticker in self._suppressed_tickers:
                self.state.add_scan_log(
                    f"🛡️ Self-impact guard: skipped {score.ticker} "
                    f"(expires scan #{self._suppressed_tickers[score.ticker]})"
                )
                continue

            # Correlation guard — skip if ≥2 open positions share strong correlation
            # with this ticker (prevents holding same underlying risk multiple times)
            CORR_THRESHOLD = 0.6
            CORR_MAX_OVERLAP = 2
            if len(open_tickers) > 0:
                try:
                    corr_hits = sum(
                        1 for e in self.graph.get_edges()
                        if (e.get("weight") or 0) >= CORR_THRESHOLD
                        and ((e["source"] == score.ticker and e["target"] in open_tickers) or
                             (e["target"] == score.ticker and e["source"] in open_tickers))
                    )
                    if corr_hits >= CORR_MAX_OVERLAP:
                        self.state.add_scan_log(
                            f"Correlation limit: skipped {score.ticker} "
                            f"({corr_hits} correlated open positions ≥{CORR_THRESHOLD:.0%} weight)"
                        )
                        continue
                except Exception:
                    pass  # Graph not yet populated — don't block trade

            try:
                self._execute_trade(score, tier_decision)
                open_tickers.add(score.ticker)
                category_counts[score.edge_category] += 1
                if tier_decision.tier == "green":
                    green_count += 1
                trades += 1

                # After fill: suppress correlated tickers for 2 scans
                try:
                    for e in self.graph.get_edges():
                        if (e.get("weight") or 0) >= CORR_THRESHOLD:
                            neighbor = None
                            if e["source"] == score.ticker:
                                neighbor = e["target"]
                            elif e["target"] == score.ticker:
                                neighbor = e["source"]
                            if neighbor and neighbor not in open_tickers:
                                self._suppressed_tickers[neighbor] = current_scan + 2
                except Exception:
                    pass

            except Exception as e:
                logger.error(f"Trade execution failed for {score.ticker}: {e}")
                self.state.add_error(f"{score.ticker}: {e}")

        return trades

    def _is_drawdown_breaker_active(self, current_balance: float) -> bool:
        """
        Circuit breaker: pause new entries if 7-day realized P&L < -15% of bankroll.
        Also checks daily drawdown: pause if today's P&L < -5% of bankroll.
        Returns True if either breaker is active.
        """
        try:
            threshold_pct = self.config.get("risk", {}).get("drawdown_breaker_pct", 0.15)
            daily_threshold_pct = self.config.get("risk", {}).get("daily_drawdown_breaker_pct", 0.05)
            lookback_days = self.config.get("risk", {}).get("drawdown_lookback_days", 7)
            from datetime import datetime, timezone, timedelta
            cutoff_week = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
            cutoff_day = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            with market_memory.get_conn() as conn:
                week_row = conn.execute(
                    "SELECT SUM(pnl_usd) FROM positions WHERE status='closed' AND closed_at >= ?",
                    (cutoff_week,)
                ).fetchone()
                day_row = conn.execute(
                    "SELECT SUM(pnl_usd) FROM positions WHERE status='closed' AND closed_at >= ?",
                    (cutoff_day,)
                ).fetchone()
            week_pnl = week_row[0] or 0.0
            day_pnl = day_row[0] or 0.0
            week_limit = -abs(current_balance * threshold_pct)
            day_limit = -abs(current_balance * daily_threshold_pct)
            week_active = week_pnl < week_limit
            day_active = day_pnl < day_limit
            active = week_active or day_active
            reason = []
            if week_active:
                reason.append(f"7-day P&L ${week_pnl:.2f} < limit ${week_limit:.2f}")
            if day_active:
                reason.append(f"24h P&L ${day_pnl:.2f} < limit ${day_limit:.2f}")
            self.state.update(circuit_breaker={
                "active": active,
                "reason": "; ".join(reason) if reason else "OK",
                "week_pnl": round(week_pnl, 2),
                "day_pnl": round(day_pnl, 2),
                "week_threshold": round(week_limit, 2),
                "day_threshold": round(day_limit, 2),
                "balance": round(current_balance, 2),
            })
            return active
        except Exception as e:
            logger.debug(f"Circuit breaker check failed: {e}")
            return False

    def _check_hard_age_cap(self, open_positions: list) -> list:
        """
        Hard cap: exit any position older than 35 days regardless of tier or P&L.
        Platform risk (Kalshi delistings, rule changes) makes very old positions dangerous.
        Returns list of (position, exit_price) tuples to action.
        """
        HARD_AGE_CAP_DAYS = self.config.get("risk", {}).get("hard_age_cap_days", 35)
        to_exit = []
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        for pos in open_positions:
            opened_at_str = pos.get("opened_at")
            if not opened_at_str:
                continue
            try:
                opened_dt = datetime.fromisoformat(opened_at_str.replace("Z", "+00:00"))
                age_days = (now - opened_dt).days
                if age_days >= HARD_AGE_CAP_DAYS:
                    to_exit.append(pos)
            except Exception:
                pass
        return to_exit

    def _cancel_stale_orders(self):
        stale_minutes = self.config["scanner"].get("order_cancel_minutes", 15)
        stale = market_memory.get_stale_orders(max_age_minutes=stale_minutes)
        for order in stale:
            try:
                self.client.cancel_order(order["order_id"])
                market_memory.mark_order_cancelled(order["order_id"])
                self.state.add_scan_log(f"Cancelled stale order for {order['ticker']}")
            except Exception as e:
                logger.warning(f"Cancel failed: {e}")

    def _check_exits(self) -> list:
        positions = market_memory.get_open_positions_db()
        signals = []
        for pos in positions:
            ticker = pos["ticker"]
            try:
                market = self.client.get_market(ticker)
                mkt_data = market.get("market", {})
                # Use yes_ask for take-profit evaluation (we sell into the ask)
                # Use yes_bid for stop-loss evaluation (realistic exit on thin books)
                yes_ask = mkt_data.get("yes_ask") or pos["entry_price_cents"]
                yes_bid = mkt_data.get("yes_bid") or yes_ask * 0.7  # conservative fallback

                # Apply tier-specific exit thresholds
                tier = pos.get("tier", "beige")
                tier_exits = get_tier_exit_config(tier)
                self.edge_engine.tier1_mult = tier_exits["tier1_mult"]
                self.edge_engine.tier2_mult = tier_exits["tier2_mult"]
                self.edge_engine.stop_loss = tier_exits["stop_loss_pct"]
                self.edge_engine.max_hold_days = tier_exits["max_hold_days"]

                # Evaluate with ask for take-profit, bid for stop-loss realism
                signal = self.edge_engine.evaluate_exit(pos, yes_ask, yes_bid=yes_bid)
                signals.append(signal)

                if signal.action == "take_profit":
                    self.state.add_scan_log(f"TAKE PROFIT (full): {ticker} @ {yes_ask}¢ ({signal.pnl_pct*100:+.0f}%)")
                    self._execute_exit(pos, yes_ask, fraction=1.0)
                elif signal.action == "take_profit_partial":
                    self.state.add_scan_log(f"TAKE PROFIT (50%): {ticker} @ {yes_ask}¢ ({signal.pnl_pct*100:+.0f}%)")
                    self._execute_exit(pos, yes_ask, fraction=0.5)
                    market_memory.update_position_field(ticker, "tier1_taken", 1)
                elif signal.action == "stop_loss":
                    # Fix 4: Bid-side depth check before firing stop.
                    # On thin 1-3¢ books, the actual fill may be at 0.5¢ floor.
                    # If no bids exist within 15% of stop price, wait one cycle —
                    # the next scan may find a better exit without giving up the position.
                    entry = pos.get("entry_price_cents", 2.0)
                    stop_target = entry * (1 + tier_exits["stop_loss_pct"])  # e.g. 2¢ * 0.40 = 0.8¢
                    bid_within_range = yes_bid >= stop_target * 0.85
                    if not bid_within_range and not pos.get("_stop_warned"):
                        self.state.add_scan_log(
                            f"STOP deferred {ticker}: stop target {stop_target:.1f}¢ but best bid {yes_bid:.1f}¢ "
                            f"— waiting one cycle for liquidity"
                        )
                        market_memory.update_position_field(ticker, "current_price_cents", yes_bid)
                        # Mark so we don't defer more than once
                        pos["_stop_warned"] = True
                    else:
                        exit_price = max(yes_bid, 0.5)  # never below Kalshi floor
                        self.state.add_scan_log(f"STOP LOSS: {ticker} @ {exit_price}¢ ({signal.pnl_pct*100:+.0f}%)")
                        self._execute_exit(pos, exit_price, fraction=1.0)
            except Exception as e:
                logger.debug(f"Exit check failed for {ticker}: {e}")
        return signals

    def _execute_exit(self, position: dict, current_price: float, fraction: float = 1.0):
        ticker = position["ticker"]
        total_count = position.get("count", 1)
        sell_count = max(1, int(total_count * fraction))
        try:
            self.client.place_order(ticker=ticker, side="yes",
                                    count=sell_count,
                                    price_cents=int(current_price))
            if fraction >= 1.0:
                market_memory.close_position(ticker, current_price)
                # Notify all specialists for calibration
                outcome = 1 if current_price >= 85 else 0
                try:
                    self.specialist_registry.notify_outcome(
                        ticker=ticker,
                        edge_category=position.get("edge_category", "unknown"),
                        outcome=outcome,
                        our_estimate=position.get("estimated_true_prob") or 0,
                        market_implied=position.get("implied_prob") or 0,
                    )
                except Exception:
                    pass
            else:
                market_memory.partial_close_position(ticker, sell_count, current_price)
            logger.info(f"Exit {ticker}: {sell_count}/{total_count} @ {current_price}¢ (fraction={fraction:.0%})")

            # Fire Telegram alert on notable exits
            try:
                entry = position.get("entry_price_cents", current_price)
                pnl_pct = (current_price - entry) / entry if entry > 0 else 0
                usd_deployed = position.get("usd_deployed", 0)
                usd_pnl = usd_deployed * pnl_pct * fraction
                exit_signal = self.edge_engine.evaluate_exit.__doc__ or ""  # reuse reason from caller context
                self.alerter.alert_exit(
                    ticker=ticker,
                    tier=position.get("tier", "beige"),
                    action="take_profit" if pnl_pct >= 0 else "stop_loss",
                    entry_cents=entry,
                    exit_cents=current_price,
                    pnl_pct=pnl_pct,
                    usd_pnl=usd_pnl,
                    reason=f"{pnl_pct*100:+.0f}% exit at {current_price:.1f}¢",
                )
            except Exception:
                pass

            # Refresh live balance so subsequent Kelly sizing in this scan is accurate
            try:
                fresh_balance = self.client.get_balance()
                self.state.update(balance=fresh_balance)
            except Exception:
                pass
        except Exception as e:
            self.state.add_error(f"Exit failed {ticker}: {e}")

    def _execute_trade(self, score: PotentialScore, tier_decision=None):
        yes_ask = score.yes_ask_cents
        limit_price = max(0.5, yes_ask - 0.5)
        limit_price_int = int(round(limit_price))
        cost_per = limit_price / 100.0

        # Apply tier-specific position size multiplier
        tier_name = tier_decision.tier if tier_decision else "beige"
        tier_cfg = TIERS.get(tier_name, TIERS["beige"])
        base_usd = tier_decision.override_size_usd if (tier_decision and tier_decision.override_size_usd) \
                   else score.recommended_usd
        tier_usd = base_usd * tier_cfg.position_size_multiplier

        # BEIGE conviction multiplier — size up high-signal BEIGE trades.
        # A score-7.0 BEIGE (specialist + arb + news) is materially different from
        # a score-3.6 BEIGE (heuristic only). Same tier should not mean same size.
        if tier_name == "beige":
            s = score.total_score
            if s >= 6.0:
                conviction_mult = 1.5   # Specialist-backed — high conviction
            elif s >= 4.5:
                conviction_mult = 1.0   # Standard calibrated edge
            else:
                conviction_mult = 0.7   # Heuristic-only — be conservative
            tier_usd *= conviction_mult

        # VIOLET+ sub-tier: highest-conviction VIOLET signals deserve BEIGE-equivalent sizing.
        # VIOLET triggers on uncertainty flags (no calibration, political noise, cascade).
        # But if the composite score is also very high (≥7.0), the uncertainty is offset
        # by multi-signal agreement — size up to 1.0× Kelly (same as base BEIGE).
        # This preserves VIOLET's moonshot exit target (9×) while ensuring winners
        # return more than capped-out BEIGE 6× wins.
        if tier_name == "violet":
            s = score.total_score
            if s >= 7.0:
                # VIOLET+: strong signal despite uncertainty flags — scale to 1.0× Kelly
                tier_usd = tier_usd / tier_cfg.position_size_multiplier * 1.0
            elif s < 5.5:
                # Low-signal VIOLET: keep it small — uncertainty not offset by any signal
                tier_usd *= 0.75

        kelly_usd = self.edge_engine.kelly_size(
            score.estimated_true_prob, score.yes_ask_cents,
            deployable if deployable else base_usd * 10,
        )
        # Use the larger of Kelly and score-based sizing, both capped at max_position_pct
        max_position_usd = self.config["funds"].get("max_position_pct", 0.02) * (deployable or base_usd * 10)
        tier_usd = min(max(tier_usd, kelly_usd), max_position_usd * 1.5)  # allow 1.5× cap for strong buys

        count = max(1, int(tier_usd / cost_per))

        # ── Orderbook depth gate ─────────────────────────────────────────────────
        # Don't enter if the ask side has fewer contracts than we want to buy
        # or if the spread is pathologically wide (instant mark-to-market loss)
        min_depth = self.config.get("execution", {}).get("min_ask_depth", 5)
        max_spread = self.config.get("execution", {}).get("max_spread_cents", 2.0)
        try:
            depth = self.client.get_orderbook_depth(score.ticker, side="yes")
            if depth["ask_depth_1c"] < min_depth:
                logger.info(
                    f"Skipping {score.ticker}: insufficient depth "
                    f"({depth['ask_depth_1c']} contracts within 1¢ of ask, need {min_depth})"
                )
                self.state.add_scan_log(
                    f"Thin book: skipped {score.ticker} ({depth['ask_depth_1c']} contracts at ask)"
                )
                return
            if depth["effective_spread"] > max_spread:
                logger.info(
                    f"Skipping {score.ticker}: spread too wide "
                    f"({depth['effective_spread']:.1f}¢ > {max_spread}¢)"
                )
                self.state.add_scan_log(
                    f"Wide spread: skipped {score.ticker} ({depth['effective_spread']:.1f}¢ spread)"
                )
                return
            # Use actual best ask from orderbook rather than stale scan price
            if depth["best_ask"] > 0:
                limit_price_int = max(1, int(depth["best_ask"]))
                cost_per = limit_price_int / 100.0
                count = max(1, int(score.recommended_usd / cost_per))

            # ── Slippage gate ────────────────────────────────────────────────────
            # Estimate fill price if our order consumes multiple ask levels.
            # If expected avg fill > best_ask * 1.20, the position is too large
            # for this book — skip rather than move our own market.
            try:
                raw_book = self.client._get(f"/markets/{score.ticker}/orderbook")
                ask_levels = sorted(
                    raw_book.get("orderbook", {}).get("yes", []),
                    key=lambda x: x[0]
                )
                remaining = count
                total_cost = 0.0
                for ask_price, ask_size in ask_levels:
                    fill = min(remaining, ask_size)
                    total_cost += fill * ask_price
                    remaining -= fill
                    if remaining <= 0:
                        break
                if remaining > 0:
                    # Not enough liquidity at any price — skip
                    self.state.add_scan_log(
                        f"Insufficient liquidity: skipped {score.ticker} "
                        f"(need {count} contracts, book only has {count - remaining})"
                    )
                    return
                avg_fill = total_cost / count
                if avg_fill > limit_price_int * 1.20:
                    self.state.add_scan_log(
                        f"Slippage too high: skipped {score.ticker} "
                        f"(avg fill {avg_fill:.1f}¢ vs best ask {limit_price_int}¢, "
                        f"{(avg_fill/limit_price_int - 1)*100:.0f}% slippage)"
                    )
                    return
                # Use avg fill price for accurate cost accounting
                limit_price_int = max(1, int(avg_fill))
                cost_per = limit_price_int / 100.0
            except Exception:
                pass  # Slippage estimate failed — proceed with best ask
            # ────────────────────────────────────────────────────────────────────
        except Exception as e:
            logger.debug(f"Orderbook check failed for {score.ticker}: {e}")
        # ─────────────────────────────────────────────────────────────────────────

        action_tag = "STRONG BUY" if score.action == "strong_buy" else "BUY"
        trade_side = getattr(score, "side", "yes")
        tier_emoji = tier_cfg.emoji
        logger.info(
            f"{tier_emoji}[{action_tag}/{trade_side.upper()}] {score.ticker} {count}x @ {limit_price_int}¢ "
            f"| score={score.total_score:.1f} edge={score.edge_ratio:.2f}x tier={tier_name.upper()} "
            f"| {score.edge_category}"
        )

        result = self.client.place_order(
            ticker=score.ticker, side=trade_side, count=count, price_cents=limit_price_int
        )
        order_id = result.get("order", {}).get("order_id") or f"demo_{score.ticker}"
        market_memory.record_order(order_id, score.ticker, trade_side, count, limit_price_int)
        market_memory.open_position(
            ticker=score.ticker, title=score.title,
            entry_price_cents=limit_price_int, count=count,
            usd_deployed=count * cost_per,
            implied_prob=score.implied_prob,
            estimated_true_prob=score.estimated_true_prob,
            edge_ratio=score.edge_ratio,
            edge_category=score.edge_category,
            reasons=score.signals,
            days_to_resolution=getattr(score, "days_to_resolution", 0) or 0,
            tier=tier_name,
            composite_score=score.total_score,
        )
        self.state.add_scan_log(
            f"{tier_cfg.emoji} {tier_name.upper()} trade: {score.ticker} "
            f"{count}x @ {limit_price_int}¢ | {'; '.join((tier_decision.reasons or [])[:2])}"
        )

        # Fire Telegram alert on trade open
        try:
            self.alerter.alert_trade_opened(
                ticker=score.ticker,
                tier=tier_name,
                usd=count * cost_per,
                entry_cents=limit_price_int,
                reasons=score.signals or [],
                score=score.total_score,
            )
        except Exception:
            pass

    def _score_to_dict(self, s: PotentialScore) -> dict:
        return {
            "ticker": s.ticker, "title": s.title,
            "total_score": s.total_score,
            "action": s.action,
            "recommended_usd": s.recommended_usd,
            "edge_ratio": s.edge_ratio,
            "components": s.components,
            "signals": s.signals,
            "yes_ask_cents": s.yes_ask_cents,
            "estimated_true_prob_pct": round(s.estimated_true_prob * 100, 2),
            "implied_prob_pct": round(s.implied_prob * 100, 2),
            "edge_category": s.edge_category,
            "cascade_path": s.cascade_path,
            "arb_spread": s.arb_spread,
            "calibration_mult": s.calibration_mult,
            "news_titles": s.news_titles[:3],
            "side": s.side,
        }

    def _exit_to_dict(self, s) -> dict:
        return {
            "ticker": s.ticker, "action": s.action, "reason": s.reason,
            "current_price": s.current_price, "entry_price": s.entry_price,
            "pnl_pct": round(s.pnl_pct * 100, 1),
        }

    def get_state(self) -> dict:
        state = self.state.get()
        state["all_positions"] = market_memory.get_all_positions_db()
        state["open_orders"] = market_memory.get_open_orders()
        state["analyst_briefs"] = get_recent_briefs(limit=5)
        state["graph_edges"] = self.graph.get_edges()[:50]
        return state
