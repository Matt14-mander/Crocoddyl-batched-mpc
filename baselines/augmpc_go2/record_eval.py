"""Read-only evaluation hook for environment zero. Does not run during SAC training."""
import json
import runpy
import sys

import torch
from aug_mpc_envs.training_envs.fake_pos_tracking_env import FakePosTrackingEnv


if __name__ == "__main__":
    _, destination, *sys.argv = sys.argv
    original = FakePosTrackingEnv._update_loc_twist_refs
    with open(destination, "x", buffering=1) as log:
        def record(self):
            result = original(self)
            state = self._robot_state
            root = state.root_state
            fields = [self._p_trgt_w, root.get(data_type="p", gpu=self._use_gpu),
                      root.get(data_type="q", gpu=self._use_gpu),
                      state.jnts_state.get(data_type="q", gpu=self._use_gpu)]
            if log.tell() == 0:
                print(json.dumps(list(state.jnt_names())), file=log)
            print(json.dumps(torch.cat([x[0] for x in fields]).tolist(), allow_nan=False), file=log)
            return result

        FakePosTrackingEnv._update_loc_twist_refs = record
        runpy.run_path(sys.argv[0], run_name="__main__")
