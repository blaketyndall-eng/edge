# Edge · Tail Risk Terminal

**Automated prediction market trading bot for Kalshi sub-3¢ contracts.**

Edge scans every open Kalshi market for YES/NO contracts priced ≤ 3¢, estimates true probability using Claude with live web search, and executes a diversified portfolio of tail risk positions sized by Kelly Criterion. A self-improving agent calibrates estimates from resolved trades over time.

---

## How It Makes Money

Thin prediction markets systematically misprice tail risks. A contract at 2¢ saying "this has a 2% chance" might actually have a 10% true probability — the market is wrong by 5×, but nobody has bothered to look carefully because the position is small.

Edge finds those 5× gaps before they close. Most positions expire worthless. That's expected. The rare winners pay for the losses and then some — a 2¢ contract resolving YES pays ~49×.

**Three tiers classify every position:**

| Tier | Signal | Size | Stop | Max hold |
|------|--------|------|------|----------|
| 🟢 Green | Mathematical certainty (arb, deadline-passed, impossibility) | 2× Kelly | −30% | 14d |
| 🟤 Beige | Calibrated multi-signal edge | 1× Kelly | −60% | 30d |
| 🟣 Violet | High potential, lower certainty | 0.75× Kelly | −50% | 25d |

Break-even win rates: Green ~0.6%, Beige ~1.2%, Violet ~0.9%. The edge threshold is 1.5× minimum.

---

## Architecture

### Probability Estimation (Claude + web search)
Every candidate market is scored by Claude with live web search enabled. Claude searches for current news, checks base rates, critiques the market price, and returns a calibrated probability estimate. The full reasoning chain is logged to SQLite for post-trade audit.

### Intelligence Web (9 components)
Base edge · Cascade proximity · Cross-market arb · News recency · Calibration multiplier · Volume/drift signals · Intraday anomaly · Market freshness · Book pressure

### Specialist Agents
- **IntraKalshiArb** — threshold monotonicity violations, subset mispricing, complementary sums > 100¢
- **ConsensusAnchor** — economic data surprise distribution via normal CDF (z ≥ 3 flags a trade)
- **ResolutionMechanics** — deadline-passed conditions, time-gated impossibilities

### Risk Controls
- Kelly Criterion sizing with slippage-aware scaling and market depth cap
- Correlation guard + category concentration cap (≤30%) + GREEN concentration cap (≤40%)
- 7-day and 24-hour circuit breakers
- Dead market exit (20d flat → exit at bid)
- Hard position age cap (35 days regardless of tier)
- Anti-self-impact suppression after fills

### Auto-Improvement
Runs every 10 closed positions. Learns score thresholds, category bias corrections, exit timing, and stop-loss calibration from real resolution data. Applies safe changes automatically.

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/blaketyndall-eng/edge.git
cd edge
pip install -r requirements.txt

# 2. Configure
cp config/config.example.yaml config/config.yaml
# Edit config/config.yaml — add Kalshi API credentials
# Set demo_mode: true for paper trading first

# 3. Set API keys
export ANTHROPIC_API_KEY=sk-ant-...
# Or add to config/config.yaml under anthropic.api_key

# 4. Run
cd backend && python server.py
# Open http://localhost:5050
```

---

## Configuration

```yaml
kalshi:
  api_key: "YOUR_KEY_ID"
  api_secret: "YOUR_PRIVATE_KEY"
  demo_mode: true              # Paper trade first

anthropic:
  api_key: ""                  # Or set ANTHROPIC_API_KEY env var

funds:
  total_bankroll: 2500         # Minimum viable: ~$2,500 (API cost drag)
  kelly_multiplier: 0.25       # Fractional Kelly — conservative
  max_open_positions: 30
  reserve_pct: 0.10

scanner:
  price_ceiling_cents: 3.0
  scan_interval_seconds: 300   # 5min recommended — controls API costs

exits:
  tier1_mult: 3.0              # Exit 50% at 3×
  tier2_mult: 6.0              # Exit rest at 6×
  stop_loss_pct: -0.60

risk:
  drawdown_breaker_pct: 0.15   # Pause entries if 7-day P&L < -15%
  daily_drawdown_breaker_pct: 0.05  # Pause if 24h P&L < -5%
  max_green_pct: 0.40          # GREEN positions ≤ 40% of portfolio
  hard_age_cap_days: 35        # Force-exit any position older than 35 days

alerts:
  telegram_token: ""           # Optional — get from @BotFather
  telegram_chat_id: ""
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/start` | Start the bot |
| `POST` | `/api/stop` | Stop the bot |
| `GET`  | `/api/state` | Full bot state (positions, signals, circuit breaker) |
| `GET`  | `/api/tiers` | Tier config + live performance |
| `GET`  | `/api/learning` | Auto-improvement proposals + history |
| `POST` | `/api/learning/approve/{id}` | Apply a learning proposal |
| `POST` | `/api/learning/reject/{id}` | Reject a proposal |

---

## Project Structure

```
edge/
├── backend/
│   ├── server.py               # Flask API (port 5050)
│   ├── bot.py                  # Orchestrator + scan loop + circuit breakers
│   ├── claude_scorer.py        # Claude probability estimation (web search)
│   ├── edge_engine.py          # Kelly sizing + exit logic
│   ├── tier_system.py          # 🟢🟤🟣 Tier classification
│   ├── potential_engine.py     # 9-component composite scorer
│   ├── market_memory.py        # SQLite persistence (positions, snapshots, cache)
│   ├── resolution_db.py        # Calibration + per-category bias correction
│   ├── auto_improvement.py     # Background learning agent
│   ├── specialist_agents.py    # IntraArb, Consensus, Resolution specialists
│   ├── alerts.py               # Telegram push notifications
│   ├── correlation_graph.py    # Correlation graph (NetworkX)
│   ├── kalshi_client.py        # Kalshi REST client (HMAC auth)
│   ├── news_monitor.py         # RSS feed monitor
│   ├── polymarket_bridge.py    # Cross-venue arb detection
│   ├── event_calendar.py       # Economic calendar score boosts
│   ├── analyst_loop.py         # Periodic Claude intelligence briefs
│   └── specialist_base.py, fda_specialist.py, economic_specialist.py,
│       geopolitical_specialist.py, legislative_specialist.py
├── frontend/
│   └── index.html              # Responsive dashboard (mobile + desktop)
├── config/
│   ├── config.example.yaml     # Template — copy to config.yaml
│   └── config.yaml             # Your config — gitignored
├── logs/                       # Created at runtime — gitignored
└── requirements.txt
```

---

## Deployment (VPS)

```bash
# Install as systemd service
sudo nano /etc/systemd/system/edge.service
```

```ini
[Unit]
Description=Edge Tail Risk Bot
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/edge/backend
Environment=ANTHROPIC_API_KEY=sk-ant-...
ExecStart=/usr/bin/python3 server.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable edge
sudo systemctl start edge

# Dashboard via SSH tunnel
ssh -L 5050:localhost:5050 user@your-server-ip
# Open http://localhost:5050
```

---

## Launch Sequence

1. **Week 1–2**: `demo_mode: true`, `scan_interval_seconds: 300`. Watch signals. Validate tier logic. Read Claude's reasoning in the logs.
2. **Week 3–4**: Go live with `max_open_positions: 10`, small bankroll. Let 20–30 positions resolve.
3. **Month 2+**: The bias correction system will have real data. Review Learning panel. Scale if calibration shows positive edge.

Minimum viable bankroll: **~$2,500** (API costs ~$45–90/month; below this, drag is material).

---

## Risk Disclaimer

This software executes real financial trades on Kalshi. Probability estimates are probabilistic, not guaranteed. Start with `demo_mode: true`. Review the Learning panel regularly — the auto-improvement agent applies parameter changes automatically. Never trade more than you can afford to lose.
