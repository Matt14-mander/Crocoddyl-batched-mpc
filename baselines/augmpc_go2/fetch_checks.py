"""Fetch only the pinned public test inputs. These are not a training installation."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

from run import LOCK, TEMPLATE

FILES = {
    TEMPLATE: "730a29450365f15734c6f16ccb5d44b74dd0970dc958e63622a1e629ee61009f",
    "AugMPC/aug_mpc/scripts/launch_control_cluster.py": "43e90a5d39d9f4276b7aba0f349021f453e14873f8a6af4c59a36a9c53f30c58",
    "AugMPC/aug_mpc/scripts/launch_train_env.py": "bda94ca28f1e5290262138d20f98ad5bb71a4bf9884772dad1f1c07f5abc09d1",
    "AugMPC/aug_mpc/scripts/launch_world_interface.py": "805f6f4c9c8d92d7fbc02f8976822b994ef70209d188eb3178f04a5f129cebf3",
    "AugMPCEnvs/aug_mpc_envs/training_envs/fake_pos_tracking_env.py":
        "bf300861e34dd0739fc89681c97070ec44cee8f868af391cb3a30564a83d9574",
}


if __name__ == "__main__":
    for name, expected in FILES.items():
        repo, path = name.split("/", 1)
        owner = "ADVRHumanoids" if repo == "KyonRLStepping" else "AndrePatri"
        dest = Path(".cache/src") / name
        if dest.exists():
            contents = dest.read_text(encoding="utf8")
        else:
            url = f"https://raw.githubusercontent.com/{owner}/{repo}/{LOCK[repo]}/{path}"
            with urlopen(url, timeout=30) as response:
                contents = response.read().decode("utf8").replace("\r\n", "\n")
        if hashlib.sha256(contents.strip().encode()).hexdigest() != expected:
            raise ValueError(f"Unexpected source revision for {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_text(contents, encoding="utf8")
        print("verified", name)
