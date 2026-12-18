"""Probe CUDA KKT capture. Run failing shapes last in a dedicated process."""

import argparse

import torch


def probe(n, width, op):
    a = torch.eye(30, device="cuda", dtype=torch.float64).repeat(n, 1, 1)
    b = a[:, :, :width].contiguous()
    lu, p, _ = torch.linalg.lu_factor_ex(a)
    fn = {
        "solve": lambda: torch.linalg.solve_ex(a, b),
        "factor": lambda: torch.linalg.lu_factor_ex(a),
        "backsolve": lambda: torch.linalg.lu_solve(lu, p, b),
    }[op]
    for _ in range(3):
        ref = fn()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = fn()
        graph.replay()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        print(n, width, op, "ok", flush=True)
    except RuntimeError as e:
        print(n, width, op, str(e.__context__ or e).splitlines()[0], flush=True)
        raise SystemExit(1) from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", help="batch,width,solve|factor|backsolve")
    args = parser.parse_args()
    print(torch.__version__, torch.cuda.get_device_name())
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in args.cases:
            n, w, op = case.split(",")
            probe(int(n), int(w), op)
