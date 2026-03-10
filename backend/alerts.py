"""
Telegram Alert System for Edge Bot.

Sends push notifications for high-signal events:
  - GREEN trade opened (structural arb found)
  - Trailing stop triggered (big winner locked in)
  - Circuit breaker activated
  - Large win/loss exits (>50% gain or stop loss)

Setup:
  1. Create a Telegram bot via @BotFather → get BOT_TOKEN
  2. Send a message to your bot, then visit:
     https://api.telegram.org/bot<TOKEN>/getUpdates
     to find your CHAT_ID
  3. Set in config.yaml:
       alerts:
         telegram_token: "1234567890:ABCdef..."
         telegram_chat_id: "123456789"
         min_alert_tier: "green"   # "green" | "beige" | "violet" | "all"
"""

import logging
import threading
import requests
from typing import Optional

logger = logging.getLogger(__name__)


class TelegramAlerter:
    """
    Sends Telegram messages for significant bot events.
    All sends are non-blocking (fire-and-forget threads) so they never
    delay the scan loop even if Telegram is slow or down.
    """

    def __init__(self, config: dict):
        alert_cfg = config.get("alerts", {})
        self.token = alert_cfg.get("telegram_token", "")
        self.chat_id = alert_cfg.get("telegram_chat_id", "")
        self.enabled = bool(self.token and self.chat_id)
        self.min_tier = alert_cfg.get("min_alert_tier", "green")

        tier_rank = {"green": 3, "beige": 2, "violet": 1, "all": 0}
        self._min_rank = tier_rank.get(self.min_tier, 3)

        if self.enabled:
            logger.info(f"Telegram alerts enabled (min_tier={self.min_tier})")
        else:
            logger.info("Telegram alerts disabled — set alerts.telegram_token and alerts.telegram_chat_id in config.yaml")

    def _tier_rank(self, tier: str) -> int:
        return {"green": 3, "beige": 2, "violet": 1}.get(tier.lower().split("+")[0], 0)

    def _send(self, message: str):
        """Fire-and-forget: sends in a daemon thread, never blocks."""
        if not self.enabled:
            return
        def _do_send():
            try:
                url = f"https://api.telegram.org/bot{self.token}/sendMessage"
                resp = requests.post(url, json={
                    "chat_id": self.chat_id,
                    "text": message,
                    "parse_mode": "HTML",
                }, timeout=8)
                if not resp.ok:
                    logger.warning(f"Telegram send failed: {resp.status_code} {resp.text[:100]}")
            except Exception as e:
                logger.warning(f"Telegram send error: {e}")
        threading.Thread(target=_do_send, daemon=True).start()

    def alert_trade_opened(self, ticker: str, tier: str, usd: float,
                           entry_cents: float, reasons: list[str], score: float):
        if self._tier_rank(tier) < self._min_rank:
            return
        tier_emoji = {"green": "🟢", "beige": "🟤", "violet": "🟣"}.get(tier.lower(), "⬜")
        top_reason = reasons[0][:120] if reasons else "No reason"
        msg = (
            f"{tier_emoji} <b>EDGE BOT — {tier.upper()} ENTRY</b>\n"
            f"<b>Ticker:</b> {ticker}\n"
            f"<b>Size:</b> ${usd:.2f} @ {entry_cents:.1f}¢\n"
            f"<b>Score:</b> {score:.1f}\n"
            f"<b>Signal:</b> {top_reason}"
        )
        self._send(msg)

    def alert_exit(self, ticker: str, tier: str, action: str,
                   entry_cents: float, exit_cents: float, pnl_pct: float,
                   usd_pnl: float, reason: str):
        """Alert on notable exits: trailing stops, big wins, stop losses."""
        # Always alert on trailing stop (big winner) and stop losses
        notable = action in ("take_profit", "stop_loss") and (
            pnl_pct >= 1.0 or pnl_pct <= -0.40
        )
        if not notable and self._tier_rank(tier) < self._min_rank:
            return

        if action == "stop_loss":
            emoji = "🛑"
            label = "STOP LOSS"
        elif "trailing" in reason.lower():
            emoji = "🚀"
            label = "TRAILING STOP WIN"
        elif pnl_pct >= 1.0:
            emoji = "💰"
            label = "BIG WIN EXIT"
        else:
            emoji = "✅"
            label = "EXIT"

        pnl_sign = "+" if usd_pnl >= 0 else ""
        msg = (
            f"{emoji} <b>EDGE BOT — {label}</b>\n"
            f"<b>Ticker:</b> {ticker} ({tier.upper()})\n"
            f"<b>Entry:</b> {entry_cents:.1f}¢ → <b>Exit:</b> {exit_cents:.1f}¢\n"
            f"<b>P&L:</b> {pnl_sign}{pnl_pct*100:.0f}% ({pnl_sign}${abs(usd_pnl):.2f})\n"
            f"<b>Reason:</b> {reason[:100]}"
        )
        self._send(msg)

    def alert_circuit_breaker(self, drawdown_pct: float, balance: float):
        msg = (
            f"⛔ <b>EDGE BOT — CIRCUIT BREAKER ACTIVE</b>\n"
            f"7-day drawdown: <b>{drawdown_pct*100:.1f}%</b>\n"
            f"Current balance: <b>${balance:.2f}</b>\n"
            f"New entries paused. Monitoring continues."
        )
        self._send(msg)

    def alert_daily_summary(self, balance: float, open_positions: int,
                            day_pnl: float, week_pnl: float):
        pnl_emoji = "📈" if day_pnl >= 0 else "📉"
        day_sign = "+" if day_pnl >= 0 else ""
        week_sign = "+" if week_pnl >= 0 else ""
        msg = (
            f"{pnl_emoji} <b>EDGE BOT — DAILY SUMMARY</b>\n"
            f"<b>Balance:</b> ${balance:.2f}\n"
            f"<b>Open positions:</b> {open_positions}\n"
            f"<b>Today P&L:</b> {day_sign}${day_pnl:.2f}\n"
            f"<b>7-day P&L:</b> {week_sign}${week_pnl:.2f}"
        )
        self._send(msg)
