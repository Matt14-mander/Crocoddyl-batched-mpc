"""Frozen launch selector for a fixed two-cycle Go2 crawl."""

import torch
from go2_sac_representation import networks, predict


class LaunchSelector:
    def __init__(self, path, device):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.method = ck["method"]
        if (
            self.method not in ("F3", "F4")
            or ck["step"] != 3000
            or path.stem != f"{self.method}_{ck['seed']}"
        ):
            raise ValueError(path)
        self.nets = networks(self.method)
        self.nets.load_state_dict(ck["model"])
        self.nets.to(device).eval()

    @torch.no_grad()
    def scores(self, x):
        # Each row is scored independently. The singleton dimension is not a batch average.
        candidates = x.new_zeros(len(x), 5, 3)
        candidates[:, :, 0] = torch.linspace(-1, 1, 5, device=x.device)
        candidates[:, :, 2] = 1
        z = torch.cat((x[:, None, :].expand(-1, 5, -1), candidates), dim=-1)
        return predict(self.nets, self.method, z[:, None])
