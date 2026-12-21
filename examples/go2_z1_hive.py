"""Native G4 / MPCHive adapter for fixed-payload, fixed-support control.

No GPU dependencies. A controller owns its mutable OCP. Only an acknowledged
accepted plan can cross a request boundary. The caller retains WBC ownership.
"""

import os
import signal
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import multiprocess as mp
import numpy as np
import whole_body_env as env
from EigenIPC.PyEigenIPC import StringTensorServer, dtype
from EigenIPC.PyEigenIPCExt.wrappers.shared_data_view import SharedTWrapper
from go2_z1_b92f2e_capture import driver, p
from go2_z1_b92f2g_window import decide
from mpc_hive.cluster_client.control_cluster_client import ControlClusterClient
from mpc_hive.cluster_server.control_cluster_server import ControlClusterServer
from mpc_hive.utilities.remote_triggering import RemoteTriggererClnt
from mpc_hive.utilities.shared_data.rhc_data import RhcStatus

from crocoddyl_batched_mpc.controllers.rolling_whole_body_cpu import (
    common_seed,
    preview_window,
    shifted_seed,
)
from crocoddyl_batched_mpc.models.go2_arm import GO2_ARM_JOINT_NAMES
from crocoddyl_batched_mpc.planners.persistent_whole_body import PersistentWholeBodyPlanner

# Epoch, seq, ack, rolling cap, timestamp, x49, u18, body5.
NIN = 77
# Epoch, seq, accepted, iterations, margin, TCP mm, repaired, then
# canonical states, controls, all world forces, accelerations and convergence.
NOUT = 7 + 25 * 49 + 24 * 18 + 25 * 12 + 25 * 24 + 1


class NativeController:
    def __init__(self, case):
        self.case = case
        with driver.loaded.payload(case["kg"], (0.0, case["dy"] / 1000, 0)):
            self.robot = p.load_go2_arm()
        if "m25" in case:
            from whole_body_m25_task import reference

            self.common = reference(driver.loaded, self.robot, case["xyz"])
        else:
            self.common = driver.loaded.reach(self.robot, case["d"] / 1000)
        self.settings = replace(p.PS, max_iterations=max(5, case.get("cap", 5)))
        if "reserve_N" in case:
            from crocoddyl_batched_mpc.planners.standing_whole_body import ReserveSettings

            self.settings = ReserveSettings(
                **vars(self.settings),
                reserve_N=case["reserve_N"],
                reserve_weight=case["reserve_weight"],
            )
        self.planner = PersistentWholeBodyPlanner(
            self.robot, self.settings, self.common.nominal_states[0]
        )
        self.epoch = self.seq = 0
        self.confirmed = None
        self.pending = None

    def step(self, row, bootstrap):
        epoch, seq, ack, cap = map(int, row[:4])
        if not np.isfinite(row).all() or not np.array_equal(row[:4], [epoch, seq, ack, cap]):
            raise ValueError("message")
        if bootstrap:
            if epoch <= self.epoch or seq != 1 or ack != 0:
                raise ValueError("bootstrap")
            self.pending = None
            self.confirmed = None
        elif epoch != self.epoch or seq != self.seq + 1:
            raise ValueError("stale request")
        elif ack == self.seq and self.pending is not None:
            self.confirmed = (ack, *self.pending)
        elif ack and (self.confirmed is None or self.confirmed[0] != ack):
            raise ValueError("unknown acknowledgement")
        t = row[4]
        x, u, action = row[5:54], row[54:72], row[72:]
        if "m23" in self.case:
            from whole_body_m23 import feedback

            x = feedback(self, x, bootstrap)
        w = preview_window(self.robot, self.common, t, self.settings)
        guess = None
        if ack and self.confirmed is not None:
            guess = shifted_seed(
                self.robot, self.confirmed[2], self.confirmed[1], t, x, self.settings
            )
        if guess is None:
            guess = common_seed(self.planner, w, x)
        ref = w.for_whole_body()
        dx, y, h, pitch, roll = self.case["actions"]["scaled"]
        # Same static BC body intervention and phased action as G4 capture.
        signal = driver.body(t + ref.times, "BC", dx, lateral_mm=y)
        ref = driver.perturb(ref, signal, "both")
        height = driver.body(t + ref.times, "BC", h)[:, 0]
        com, base = ref.com_positions.copy(), ref.base_poses.copy()
        com[:, 2] += height
        base[:, 2, 3] += height
        from phase_b85 import orient

        ref = orient(
            replace(ref, com_positions=com, base_poses=base),
            driver.body(t + ref.times, "BC", 1000)[:, 0],
            pitch,
            roll,
        )
        ref = env.adjust(ref, t, action, driver)

        def solve(*a, **kw):
            return self.planner.solve(*a, iteration_budget=5 if bootstrap else cap, **kw)

        plan, log = decide(
            self.planner, solve, "G4", None, ref, u, initial_state=x, initial_guess=guess
        )
        valid = bool(plan.diagnostics["accepted_for_task"] and plan.mpc.usable[0])
        if not valid and "m23" in self.case:
            print(
                "reject",
                self.case["m23"],
                t,
                plan.diagnostics["failures"],
                plan.diagnostics["max_foot_position_error_m"],
                plan.diagnostics["max_foot_velocity_m_s"],
                plan.diagnostics["tcp_position_peak_m"],
                flush=True,
            )
        self.epoch, self.seq = epoch, seq
        self.pending = (t, plan) if valid else None
        return np.r_[
            epoch,
            seq,
            valid,
            log["iterations"],
            log["final"]["margin_N"],
            1000 * plan.diagnostics["tcp_position_peak_m"],
            log["repaired"],
            plan.mpc.xs[0].numpy().ravel(),
            plan.mpc.us[0].numpy().ravel(),
            plan.forces_world.ravel(),
            plan.accelerations.ravel(),
            plan.converged,
        ]


def channel(ns, n, width, server):
    tensor = SharedTWrapper(
        namespace=ns,
        basename=f"G4_{width}",
        is_server=server,
        n_rows=n,
        n_cols=width,
        dtype=dtype.Double,
        safe=False,
    )
    tensor.run()
    return tensor


class Server(ControlClusterServer):
    def _get_rhc_sol(self):
        if not self.output.synch_all(read=True):
            raise RuntimeError("output read")

    def batch(self, rows, boot):
        self.pre_trigger()
        self.inputs.get_numpy_mirror()[:] = rows
        if not self.inputs.synch_all(read=False):
            raise RuntimeError("input write")
        self.trigger_solution(bootstrap=boot)
        if not self.wait_for_solution():
            raise TimeoutError("MPCHive ack")
        result = self.output.get_numpy_mirror().copy()
        if rows[0, 0] >= 0 and not np.array_equal(result[:, :2], rows[:, :2]):
            raise RuntimeError("stale reply")
        return result


class Worker:
    def __init__(self, ns, n, idx, case, ready):
        self.controller_index = idx
        self.kernel = NativeController(case)
        self.inputs = channel(ns, n, NIN, False)
        self.output = channel(ns, n, NOUT, False)
        self.status = RhcStatus(
            namespace=ns, is_server=False, n_nodes=100, n_contacts=4, cluster_size=n
        )
        self.status.run()
        self.trigger = RemoteTriggererClnt(namespace=ns)
        self.trigger.run()
        for flag in (self.status.activation_state, self.status.registration):
            flag.write_retry(True, row_index=idx, col_index=0)
        self.ready = ready

    def this_paths(self):
        return [str(Path(__file__).resolve())]

    def solve(self):
        i = self.controller_index
        try:
            self.ready[i].set()
            while self.trigger.wait(60000):
                if not self.inputs.synch(i, 0, 1, NIN):
                    raise RuntimeError("input read")
                row = self.inputs.get_numpy_mirror()[i]
                if row[0] < 0:
                    self.trigger.ack()
                    break
                boot = not self.status.rti_solve.read_retry(row_index=i, col_index=0)[0]
                if row[1] == 0:  # inactive row at a batch barrier
                    result = np.zeros(NOUT)
                    result[:2] = row[:2]
                else:
                    case = self.kernel.case
                    if "m25" in case and row[0] != case["epoch"]:
                        from whole_body_m25_task import task

                        if row[0] != self.kernel.epoch + 1 or row[1] != 1:
                            raise ValueError("unexpected task epoch")
                        self.kernel = NativeController(task(case["m25"], i, int(row[0])))
                    result = self.kernel.step(row, boot or row[0] > self.kernel.epoch)
                self.output.get_numpy_mirror()[i] = result
                if not self.output.synch(i, 0, 1, NOUT, read=False):
                    raise RuntimeError("output write")
                self.status.fails.write_retry(not bool(result[2]), row_index=i, col_index=0)
                self.status.trigger.write_retry(False, row_index=i, col_index=0)
                self.trigger.ack()
        finally:
            for obj in (self.trigger, self.inputs, self.output, self.status):
                obj.close()


class Go2Z1ControllerClient(ControlClusterClient):
    def _generate_controller(self, idx):
        return Worker(self._namespace, self.cluster_size, idx, self.cases[idx], self.ready)


@contextmanager
def cluster(cases):
    n = len(cases)
    ns = "G4" + uuid.uuid4().hex[:14]
    server = Server(
        namespace=ns,
        cluster_size=n,
        control_dt=0.01,
        cluster_dt=0.2,
        jnt_names=list(GO2_ARM_JOINT_NAMES),
        n_contacts=4,
        contact_linknames=["FL", "FR", "RL", "RR"],
        use_torch=False,
        timeout_ms=30000,
    )
    ctx = mp.get_context("fork")
    before = signal.getsignal(signal.SIGINT)
    client = Go2Z1ControllerClient(namespace=ns, cluster_size=n)
    signal.signal(signal.SIGINT, before)
    client.cases = cases
    client.ready = [ctx.Event() for _ in cases]
    client.shared_rhc_files = StringTensorServer(
        length=n,
        basename="SharedRhcFilesDropDir",
        name_space=ns,
        verbose=False,
        force_reconnection=False,
    )
    children = []
    try:
        server.run()
        server.inputs = channel(ns, n, NIN, True)
        server.output = channel(ns, n, NOUT, True)
        client.shared_rhc_files.run()
        # Upstream worker lifecycle. Keep ownership of the processes here so
        # a failed benchmark cannot terminate another client's workers.
        for i in range(n):
            proc = ctx.Process(target=client._spawn_controller, args=(i, []))
            proc.start()
            children.append(proc)
        if not all(event.wait(55) for event in client.ready):
            raise RuntimeError("registration")
        yield server
        server.batch(np.full((n, NIN), -1.0), False)
        for proc in children:
            proc.join(10)
            if proc.exitcode != 0:
                raise RuntimeError("worker exit")
    finally:
        for proc in children:
            if proc.is_alive():
                proc.terminate()
            proc.join()
        client.shared_rhc_files.close()
        client._terminated = True
        for name in ("inputs", "output"):
            if hasattr(server, name):
                getattr(server, name).close()
        server.close()
        # This EigenIPC build leaves the data and running flags after close.
        # Only this invocation owns this UUID, and all its children have joined.
        for path in Path("/dev/shm").glob(ns + "*"):
            if path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid():
                path.unlink(missing_ok=True)
