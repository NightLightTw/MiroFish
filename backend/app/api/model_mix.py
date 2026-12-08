"""Pick which models play a simulation's agents (stored in simulation_config.json)."""

import json
import os
import re

from flask import jsonify, request

from . import simulation_bp
from ..services.simulation_manager import SimulationManager
from ..utils.model_mix import CONFIG_KEY, build_mix, providers, public_providers

SIMULATION_ID_RE = re.compile(r"^sim_[0-9a-f]{12}$")


def _load(simulation_id: str):
    """(config, config_path), or (None, None) when the simulation has no config yet."""
    if not SIMULATION_ID_RE.match(simulation_id):
        return None, None
    path = os.path.join(SimulationManager.SIMULATION_DATA_DIR, simulation_id, "simulation_config.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), path
    except (OSError, ValueError):
        return None, None


def _view(config):
    mix = config.get(CONFIG_KEY) or {"choices": [], "overrides": {}, "assignments": {}}
    agents = [
        {"agent_id": a["agent_id"], "name": a.get("entity_name", ""), "entity_type": a.get("entity_type", "")}
        for a in config.get("agent_configs", [])
    ]
    return {**mix, "agents": agents}


@simulation_bp.route('/model-providers', methods=['GET'])
def get_model_providers():
    return jsonify({"success": True, "data": public_providers()})


@simulation_bp.route('/<simulation_id>/model-mix', methods=['GET'])
def get_model_mix(simulation_id: str):
    config, _ = _load(simulation_id)
    if config is None:
        return jsonify({"success": False, "error": "simulation config not found"}), 404
    return jsonify({"success": True, "data": _view(config)})


@simulation_bp.route('/<simulation_id>/model-mix', methods=['PUT'])
def put_model_mix(simulation_id: str):
    """Body: {choices: [{provider, model, weight}], overrides: {agent_id: {provider, model}}}.

    Empty choices removes the mix, so the run uses the .env model per platform again.
    """
    config, path = _load(simulation_id)
    if config is None:
        return jsonify({"success": False, "error": "simulation config not found"}), 404
    body = request.get_json(silent=True) or {}
    try:
        mix = build_mix(
            simulation_id,
            [a["agent_id"] for a in config.get("agent_configs", [])],
            body.get("choices"),
            body.get("overrides"),
            providers(),
        )
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    if mix is None:
        config.pop(CONFIG_KEY, None)
    else:
        config[CONFIG_KEY] = mix
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return jsonify({"success": True, "data": _view(config)})
