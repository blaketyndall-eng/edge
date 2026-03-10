"""
Kalshi API Client
Handles authentication and all API calls to Kalshi's trading API.
"""

import time
import base64
import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from typing import Optional
import requests

logger = logging.getLogger(__name__)


class KalshiClient:
    def __init__(self, api_key: str, api_secret: str, base_url: str, demo_mode: bool = False):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip("/")
        self.demo_mode = demo_mode
        self.session = requests.Session()

    def _sign(self, method: str, path: str, body: str = "") -> dict:
        """Generate HMAC signature for Kalshi API auth."""
        ts = str(int(time.time() * 1000))
        msg = ts + method.upper() + path + body
        secret_bytes = base64.b64decode(self.api_secret)
        sig = hmac.new(secret_bytes, msg.encode("utf-8"), hashlib.sha256).digest()
        sig_b64 = base64.b64encode(sig).decode("utf-8")
        return {
            "KALSHI-ACCESS-KEY": self.api_key,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": sig_b64,
            "Content-Type": "application/json",
        }

    def _get(self, path: str, params: dict = None) -> dict:
        headers = self._sign("GET", path)
        url = self.base_url + path
        resp = self.session.get(url, headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, body: dict) -> dict:
        body_str = json.dumps(body)
        headers = self._sign("POST", path, body_str)
        url = self.base_url + path
        resp = self.session.post(url, headers=headers, data=body_str, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_balance(self) -> float:
        """Return available balance in USD."""
        data = self._get("/portfolio/balance")
        return data.get("balance", 0) / 100.0  # Kalshi returns cents

    def get_markets(self, status: str = "open", limit: int = 200, cursor: str = None) -> dict:
        """Fetch open markets."""
        params = {"status": status, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        return self._get("/markets", params=params)

    def get_market(self, ticker: str) -> dict:
        """Fetch a single market by ticker."""
        return self._get(f"/markets/{ticker}")

    def get_orderbook(self, ticker: str) -> dict:
        """Get the orderbook for a market."""
        return self._get(f"/markets/{ticker}/orderbook")

    def get_orderbook_depth(self, ticker: str, side: str = "yes") -> dict:
        """
        Returns liquidity metrics for a market side:
          - best_ask: lowest ask price
          - best_bid: highest bid price
          - ask_depth_1c: contracts available within 1¢ of best ask
          - total_ask_contracts: total contracts on ask side
          - effective_spread: best_ask - best_bid
        """
        try:
            data = self._get(f"/markets/{ticker}/orderbook")
            book = data.get("orderbook", {})
            asks = book.get("yes" if side == "yes" else "no", [])  # [[price, size], ...]
            bids = book.get("no" if side == "yes" else "yes", [])

            if not asks:
                return {"best_ask": 99, "best_bid": 0, "ask_depth_1c": 0,
                        "total_ask_contracts": 0, "effective_spread": 99}

            # Kalshi orderbook: sorted ascending for asks
            sorted_asks = sorted(asks, key=lambda x: x[0])
            best_ask = sorted_asks[0][0]
            ask_depth_1c = sum(x[1] for x in sorted_asks if x[0] <= best_ask + 1)
            total_ask = sum(x[1] for x in sorted_asks)

            sorted_bids = sorted(bids, key=lambda x: x[0], reverse=True) if bids else []
            best_bid = sorted_bids[0][0] if sorted_bids else 0

            return {
                "best_ask": best_ask,
                "best_bid": best_bid,
                "ask_depth_1c": ask_depth_1c,
                "total_ask_contracts": total_ask,
                "effective_spread": best_ask - best_bid,
            }
        except Exception:
            return {"best_ask": 99, "best_bid": 0, "ask_depth_1c": 0,
                    "total_ask_contracts": 0, "effective_spread": 99}

    def get_open_positions(self) -> list:
        """Return all open positions."""
        data = self._get("/portfolio/positions")
        return data.get("market_positions", [])

    def get_fills(self, limit: int = 100) -> list:
        """Return recent fills/trades."""
        data = self._get("/portfolio/fills", params={"limit": limit})
        return data.get("fills", [])

    def place_order(self, ticker: str, side: str, count: int, price_cents: int) -> dict:
        """
        Place a limit order.
        ticker: market ticker
        side: "yes" or "no"
        count: number of contracts
        price_cents: limit price in cents (1-99)
        """
        if self.demo_mode:
            logger.info(f"[DEMO] Would place order: {side} {count}x {ticker} @ {price_cents}¢")
            return {"status": "demo", "ticker": ticker, "side": side, "count": count, "price": price_cents}

        body = {
            "ticker": ticker,
            "action": "buy",
            "side": side,
            "type": "limit",
            "count": count,
            "limit_price": price_cents,
            "time_in_force": "gtc",
            "client_order_id": f"bot_{ticker}_{int(time.time())}",
        }
        return self._post("/portfolio/orders", body)

    def cancel_order(self, order_id: str) -> dict:
        """Cancel an open order."""
        return self._post(f"/portfolio/orders/{order_id}/decrease", {"reduce_by": 999999})

    def get_all_markets_under_price(self, price_ceiling_cents: float, price_floor_cents: float) -> list:
        """
        Paginate through all open markets and return those where
        YES ask price is within [floor, ceiling].
        Also returns markets where NO ask is within range (equivalent tail risk on the other side).
        Each NO-side market gets a synthetic 'side' field set to 'no' for downstream handling.
        """
        qualifying = []
        cursor = None

        while True:
            try:
                data = self.get_markets(status="open", limit=200, cursor=cursor)
                markets = data.get("markets", [])
                if not markets:
                    break

                for m in markets:
                    yes_ask = m.get("yes_ask", 999)
                    no_ask = m.get("no_ask", 999)

                    if price_floor_cents <= yes_ask <= price_ceiling_cents:
                        m_copy = dict(m)
                        m_copy["side"] = "yes"
                        qualifying.append(m_copy)
                    elif price_floor_cents <= no_ask <= price_ceiling_cents:
                        # NO side is cheap — this means YES is expensive (~97-99¢)
                        # Buying NO at 2¢ = betting against the event, same risk profile
                        m_copy = dict(m)
                        m_copy["side"] = "no"
                        m_copy["yes_ask"] = no_ask  # Normalize: treat no_ask as the "price" for scoring
                        qualifying.append(m_copy)

                cursor = data.get("cursor")
                if not cursor:
                    break

            except Exception as e:
                logger.error(f"Error fetching markets: {e}")
                break

        return qualifying
