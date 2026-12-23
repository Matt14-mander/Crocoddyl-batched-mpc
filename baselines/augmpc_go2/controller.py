"""Go2 specialization of the paper generation of AugMPC (ibrido-pre-u24)."""
from pathlib import Path

from aug_mpc.controllers.rhc.horizon_based.hybrid_quad_rhc import HybridQuadRhc


class Go2Rhc(HybridQuadRhc):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._fail_idx_scale = 1e-9
        self._fail_idx_thresh = 10.0
        self._rhc_fpaths.append(str(Path(self.config_path).with_name("impedance.yaml")))

    def _set_rhc_pred_idx(self):
        self._pred_node_idx = round((self._n_nodes - 1) * 2 / 3)

    def _set_rhc_cmds_idx(self):
        self._rhc_cmds_node_idx = 2

    def _init_problem(self):
        super()._init_problem(
            wheels_patterns=["wheel_"], foot_linkname="FL_foot",
            flight_duration=20, post_flight_stance=6, step_height=0.1,
            keep_yaw_vert=False, yaw_vertical_weight=1e-6,
            phase_force_reg=0.02, vel_bounds_weight=1.0,
        )
        if self._ti.si.type != "ilqr" or self.max_solver_iter != 1:
            raise RuntimeError("Expected the Horizon ILQR RTI backend")
