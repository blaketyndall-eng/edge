"""
Kalshi Bot - Web API Server
Serves the dashboard and exposes REST endpoints for bot control.
"""

import json
import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))
from bot import TailRiskBot

app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

bot = TailRiskBot(config_path=str(Path(__file__).parent.parent / "config" / "config.yaml"))

logger = logging.getLogger(__name__)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/state")
def get_state():
    return jsonify(bot.get_state())


@app.route("/api/start", methods=["POST"])
def start_bot():
    bot.start()
    return jsonify({"ok": True, "status": "running"})


@app.route("/api/stop", methods=["POST"])
def stop_bot():
    bot.stop()
    return jsonify({"ok": True, "status": "stopped"})


@app.route("/api/trades")
def get_trades():
    return jsonify(bot.trade_log.get_all())


@app.route("/api/config")
def get_config():
    # Return safe version of config (no secrets)
    cfg = dict(bot.config)
    if "kalshi" in cfg:
        safe = dict(cfg["kalshi"])
        safe["api_key"] = "***"
        safe["api_secret"] = "***"
        cfg["kalshi"] = safe
    return jsonify(cfg)


@app.route("/api/specialists")
def get_specialists():
    if not bot:
        return jsonify({"status": [], "registry": "not_started"})
    try:
        registry_status = bot.specialist_registry.get_status()
    except Exception:
        registry_status = []
    return jsonify({
        "registry": registry_status,
        "count": len(registry_status),
    })


@app.route("/api/learning")
def get_learning():
    return jsonify(bot.improvement_agent.get_learning_summary())


@app.route("/api/learning/approve/<int:proposal_id>", methods=["POST"])
def approve_proposal(proposal_id):
    bot.improvement_agent.approve_proposal(proposal_id)
    return jsonify({"ok": True, "proposal_id": proposal_id})


@app.route("/api/learning/reject/<int:proposal_id>", methods=["POST"])
def reject_proposal(proposal_id):
    bot.improvement_agent.reject_proposal(proposal_id)
    return jsonify({"ok": True, "proposal_id": proposal_id})


@app.route("/api/tiers")
def get_tiers():
    from tier_system import TIERS
    return jsonify({
        "tiers": {k: {
            "name": v.name, "emoji": v.emoji, "description": v.description,
            "stop_loss_pct": v.stop_loss_pct, "max_hold_days": v.max_hold_days,
            "position_size_multiplier": v.position_size_multiplier,
            "auto_execute": v.auto_execute,
        } for k, v in TIERS.items()},
        "tier_performance": bot.improvement_agent.get_learning_summary().get("tier_performance", []),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"\n🎯 Kalshi Tail Risk Bot running at http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
