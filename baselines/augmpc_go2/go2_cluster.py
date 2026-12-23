"""This module must expose exactly one locally defined class to launch_control_cluster."""
import os

from aug_mpc.controllers.rhc.hybrid_quad_client import HybridQuadrupedClusterClient
from controller import Go2Rhc


class Go2Cluster(HybridQuadrupedClusterClient):
    def _xrdf_cmds(self):
        return []

    def _generate_controller(self, idx):
        if self._open_loop or self._n_nodes != 31 or abs(self._dt - 0.03) > 1e-9:
            raise ValueError("Expected partial feedback and 30 intervals of 30 ms")
        if not self._custom_opts["closed_partial"] or self._custom_opts["fully_closed"]:
            raise ValueError("Invalid state feedback mode")
        return Go2Rhc(
            urdf_path=self._urdf_path, srdf_path=self._srdf_path,
            config_path=os.environ["GO2_TASKS"], robot_name=self._namespace,
            codegen_dir=self._process_codegen_dir(idx=idx),
            n_nodes=self._n_nodes, dt=self._dt, injection_node=4,
            max_solver_iter=1, open_loop=False, close_loop_all=False,
            verbose=self._verbose, debug=self._debug, refs_in_hor_frame=True,
            timeout_ms=self._timeout_ms, custom_opts=dict(self._custom_opts),
        )
