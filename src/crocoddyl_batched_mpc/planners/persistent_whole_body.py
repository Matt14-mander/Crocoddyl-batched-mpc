"""Single-worker native shooting workspace for fixed support and inertia."""

from dataclasses import replace

from .cached_whole_body import CachedWholeBodyPlanner


class PersistentWholeBodyPlanner(CachedWholeBodyPlanner):
    """Reuse the problem and Box-FDDP data while all action identities remain valid.

    A worker owns one mutable horizon. Rebuild on a payload change, including
    in-place inertia edits (Crocoddyl may own a copy of the Pinocchio model).
    """

    @classmethod
    def rti(cls, robot, settings, initial_state):
        """One iteration per solve. The caller supplies the acknowledged shifted seed."""
        return cls(robot, replace(settings, max_iterations=1), initial_state)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.problem_builds = self.solver_builds = 0
        self._models = self._problem = self._solver = None
        self._inertias = self._signature()

    def _signature(self):
        return tuple(p.toDynamicParameters().tobytes() for p in self.robot.model.inertias)

    def build_problem(self, *args, **kwargs):
        if self._signature() != self._inertias:
            raise ValueError("payload changed: rebuild the worker planner")
        return super().build_problem(*args, **kwargs)

    def _shooting_problem(self, c, initial, running, terminal):
        models = (*running, terminal)
        if (
            self._models is None
            or len(models) != len(self._models)
            or any(a is not b for a, b in zip(models, self._models, strict=True))
        ):
            self._problem = super()._shooting_problem(c, initial, running, terminal)
            self._solver = None
            self._models = models
            self.problem_builds += 1
        else:
            self._problem.x0 = initial
        return self._problem

    def _box_solver(self, c, problem):
        if problem is not self._problem:
            raise ValueError("foreign shooting problem")
        if self._solver is None:
            self._solver = super()._box_solver(c, problem)
            self.solver_builds += 1
        return self._solver
