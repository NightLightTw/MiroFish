"""Cost and time per project, merged from backend and simulation cost logs."""

import os

from flask import jsonify

from . import cost_bp
from ..models.project import ProjectManager
from ..services.simulation_manager import SimulationManager
from ..utils.cost_tracker import COST_LOG_NAME, PROJECT_ID_RE, aggregate, read_records


@cost_bp.route('/project/<project_id>', methods=['GET'])
def get_project_cost(project_id: str):
    if not PROJECT_ID_RE.match(project_id):
        return jsonify({"success": False, "error": "invalid project_id"}), 400
    if not ProjectManager.get_project(project_id):
        return jsonify({"success": False, "error": "project not found"}), 404

    records = read_records(os.path.join(ProjectManager._get_project_dir(project_id), COST_LOG_NAME))
    manager = SimulationManager()
    for state in manager.list_simulations(project_id=project_id):
        sim_log = os.path.join(manager.SIMULATION_DATA_DIR, state.simulation_id, COST_LOG_NAME)
        for rec in read_records(sim_log):
            rec["project_id"] = project_id
            records.append(rec)
    return jsonify({"success": True, "data": aggregate(records)})
