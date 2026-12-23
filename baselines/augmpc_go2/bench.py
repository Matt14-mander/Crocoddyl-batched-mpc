"""MPCHive worker benchmark with EigenIPC command/result exchange, optional per-worker MuJoCo."""
import argparse
import json
from pathlib import Path
import time
import uuid

import multiprocess as mp
import numpy as np
from EigenIPC.PyEigenIPC import StringTensorServer
from EigenIPC.PyEigenIPCExt.wrappers.shared_data_view import SharedTWrapper
from mpc_hive.cluster_client.control_cluster_client import ControlClusterClient

from native import NativeGo2, prepare, schedule


def channel(ns, n, server):
    data = SharedTWrapper(namespace=ns, basename="Go2A1", is_server=server,
                          n_rows=n, n_cols=14, safe=True)
    data.run()
    return data


class Worker:
    def __init__(self, cluster, idx):
        self.controller_index = idx
        self.cluster = cluster
        self.solver = NativeGo2(cluster.folder)
        self.plant = None
        if cluster.physical:
            from plant import Plant
            self.plant = Plant(cluster.folder)

    def this_paths(self):
        return [str(self.cluster.folder / "native.yaml")]

    def solve(self):
        c, idx = self.cluster, self.controller_index
        io = channel(c._namespace, c.cluster_size, False)
        try:
            for i in range(c.ticks + 5):
                c.sync.wait()
                speed, ok = io.read_retry(idx, 0)
                if not ok:
                    raise RuntimeError("command")
                self.solver.step(schedule("walk", i), float(speed),
                                 self.plant.data if self.plant else None)
                tau = self.solver.ti.eval_efforts_on_node(1).flatten()[-12:]
                if self.plant:
                    sol = self.solver.ti.solution
                    state = self.plant.advance(dict(q=sol["q"][:, 2], v=sol["v"][:, 2], tau=tau))
                    if state["other"] or not 0.18 < state["xyz"][2] < 0.5:
                        raise RuntimeError("invalid contact or base height")
                cmd = np.array([[i, *tau]], dtype=np.float32)
                io.write_retry(cmd, idx, 1)
                c.sync.wait()
        finally:
            io.close()


class Bench(ControlClusterClient):
    def _generate_controller(self, idx):
        return Worker(self, idx)

    def measure(self, folder, ticks, physical=False):
        self.physical = physical
        self.folder, self.ticks = folder, ticks
        n = self.cluster_size
        self.sync = mp.get_context("fork").Barrier(n + 1, timeout=40)
        self.shared_rhc_files = StringTensorServer(length=n, basename="SharedRhcFilesDropDir",
                                                   name_space=self._namespace)
        self.shared_rhc_files.run()
        io = channel(self._namespace, n, True)
        out = io.get_numpy_mirror()[:, 1:]
        elapsed = []
        try:
            self._spawn_processes()
            for i in range(ticks + 5):
                start = time.perf_counter()
                io.write_retry(np.full((n, 1), 0.1 if i >= 5 else 0., np.float32), 0, 0)
                self.sync.wait()
                self.sync.wait()
                io.synch_all(read=True, retry=True)
                elapsed.append(time.perf_counter() - start)
                if not np.all(out[:, 0] == i) or not np.isfinite(out).all():
                    raise RuntimeError("invalid/stale result")
                if np.max(np.abs(out - out[:1])) > 1e-4:
                    raise RuntimeError("cross-worker discrepancy")
            elapsed = np.asarray(elapsed[5:])
            result = dict(n=n, ticks=ticks, physical=physical, solves_s=n/elapsed.mean(),
                          p50_p95_ms=np.percentile(elapsed*1000, [50, 95]).tolist(),
                          deadline_miss=float(np.mean(elapsed > .030)))
            print("BENCH", json.dumps(result), flush=True)
            return result
        finally:
            self.sync.abort()
            for child in self._processes:
                child.join(3)
                if child.is_alive():
                    child.kill()
            self._terminate()
            io.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    prepare(args.folder)
    results = []
    for size in args.sizes:
        bench = Bench(namespace="go2_" + uuid.uuid4().hex[:10], cluster_size=size)
        results.append(bench.measure(args.folder, args.ticks, args.physical))
    (args.folder / "bench.json").write_text(json.dumps(results, indent=2))
