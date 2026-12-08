"""
API路由模块
"""

from flask import Blueprint

graph_bp = Blueprint('graph', __name__)
simulation_bp = Blueprint('simulation', __name__)
report_bp = Blueprint('report', __name__)
cost_bp = Blueprint('cost', __name__)

from . import graph  # noqa: E402, F401
from . import simulation  # noqa: E402, F401
from . import model_mix  # noqa: E402, F401
from . import report  # noqa: E402, F401
from . import cost  # noqa: E402, F401

