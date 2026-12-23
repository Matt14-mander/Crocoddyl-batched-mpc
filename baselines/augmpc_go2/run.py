"""Run inside the activated ibrido_u22 image. No alternative controller."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from model import generate

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "versions.json").read_text())
TEMPLATE = "KyonRLStepping/kyonrlstepping/controllers/horizon_based/cfgs/kyon_rhc_no_wheels.yaml"


def commands(src, out, ns, n, steps, seed, checkpoint=None):
    scripts = src / "AugMPC/aug_mpc/scripts"
    def cmd(name, args):
        return [sys.executable, str(scripts / f"launch_{name}.py"), *map(str, args)]

    opts = dict(fixed_flights=True, adaptive_is=False, lin_a_feedback=False,
                closed_partial=True, use_flat_ground=True, estimate_v_root=False,
                fully_closed=False, use_jnt_v_feedback=False, self_collide=False,
                base_linkname="base", spawning_height=0.36)
    shared = ["--urdf_path", out / "go2.urdf.xacro", "--srdf_path", out / "go2.srdf.xacro",
              "--cluster_dt", 0.03, "--timeout_ms", 180000, "--dmpdir", out,
              "--custom_args_names", *opts,
              "--custom_args_dtype", *(type(v).__name__ for v in opts.values()),
              "--custom_args_vals", *(str(v).lower() for v in opts.values())]
    world = cmd("world_interface", [*shared, "--headless", "--use_gpu", "--remote_stepping",
                "--robot_name", ns, "--physics_dt", 0.001, "--num_envs", n,
                "--n_contacts", 4, "--seed", seed, "--use_custom_jnt_imp",
                "--jnt_imp_config_path", out / "impedance.yaml"])
    cluster = cmd("control_cluster", ["--urdf_path", out / "go2_mpc.urdf.xacro", *shared[2:], "--ns", ns, "--size", n, "--cloop",
                  "--cluster_client_fname", "go2_cluster", "--n_nodes", 31,
                  "--codegen_override_dir", "none"])
    train = cmd("train_env", ["--ns", ns, "--drop_dir", out, "--seed", seed,
                "--timeout_ms", 180000, "--reset_on_init", "--sac", "--dump_checkpoints",
                "--env_fname", "fake_pos_tracking_env", "--env_classname", "FakePosTrackingEnv",
                "--action_repeat", 5, "--discount_factor", 0.99, "--compression_ratio", 0.6,
                "--actor_n_hlayers", 3, "--critic_n_hlayers", 3, "--obs_norm",
                "--add_weight_norm", "--act_rescale_critic", "--tot_tsteps", steps,
                "--run_name", ns])
    if checkpoint:
        train.extend(["--eval", "--det_eval", "--override_env", "--mpath",
                      str(checkpoint.parent), "--mname", checkpoint.name,
                      "--n_eval_timesteps", str(steps)])
        train[1:1] = [str(HERE / "record_eval.py"), str(out / "trace.jsonl")]
    return dict(world=world, cluster=cluster, sac=train)


def preflight(src):
    errors = []
    for repo, sha in LOCK.items():
        path = src / repo
        if not path.is_dir():
            errors.append(f"missing {path}")
            continue
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
        if rev.stdout.strip() != sha:
            errors.append(f"{repo} requires {sha}")
    for module in ("horizon", "casadi_kin_dyn", "EigenIPC", "mpc_hive",
                   "aug_mpc", "aug_mpc_envs", "torch"):
        if importlib.util.find_spec(module) is None:
            errors.append(f"missing Python package {module}")
    if not Path("/isaac-sim/setup_conda_env.sh").exists():
        errors.append("missing Isaac Sim 4.2 container environment")
    if errors:
        raise SystemExit("\n".join(errors))


def supervise(plan, out):
    env = dict(os.environ, GO2_TASKS=str(out / "tasks.yaml"),
               PYTHONPATH=str(HERE) + os.pathsep + os.getenv("PYTHONPATH", ""),
               EXP_PATH=str(Path.home() / "ibrido_files") + "/",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1")
    jobs = {}
    try:
        for role, argv in plan.items():
            with (out / f"{role}.log").open("w") as log:
                jobs[role] = subprocess.Popen(argv, env=env, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            for role, job in jobs.items():
                rc = job.poll()
                if rc is not None:
                    if role == "sac" and rc == 0:
                        return
                    raise SystemExit(f"{role} exited ({rc}), see {out}/{role}.log")
            time.sleep(1)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            for job in jobs.values():
                try:
                    os.killpg(job.pid, sig)
                except ProcessLookupError:
                    pass
            for job in jobs.values():
                try:
                    job.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "prepare", "train", "eval"])
    parser.add_argument("--src", type=Path, default=Path.home() / "ibrido_ws/src")
    parser.add_argument("--out", type=Path, default=Path("artifacts/augmpc"))
    parser.add_argument("--envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6000000)
    parser.add_argument("--seed", type=int, default=4541)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.envs < 1 or args.steps < 1:
        parser.error("positive envs and steps required")
    if args.mode == "eval" and not (args.checkpoint and args.checkpoint.is_file()):
        parser.error("eval requires --checkpoint FILE")
    if args.mode != "eval" and args.checkpoint:
        parser.error("--checkpoint is for eval")
    src = args.src.resolve()
    if args.mode != "prepare":
        preflight(src)
    if args.mode == "check":
        print("Source revisions and package discovery passed")
        return
    ns = "go2_" + uuid.uuid4().hex[:12]
    out = args.out.resolve() / ns
    mass = generate(out, src / TEMPLATE)
    plan = commands(src, out, ns, args.envs, args.steps, args.seed, args.checkpoint)
    manifest = dict(mass_kg=mass, commands=plan, expected_revisions=LOCK, mode=args.mode)
    (out / "run.json").write_text(json.dumps(manifest, indent=2))
    print(out, flush=True)
    if args.mode != "prepare":
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        supervise(plan, out)


if __name__ == "__main__":
    main()
