"""Optional index representation change for an extracted, temporary Horizon copy."""
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if not root.is_relative_to("/dev/shm") or not root.parts[3].startswith("go2_horizon_"):
        raise ValueError("Expected a temporary local_a1 extraction")
    for file, target in [("functions.py", "self._active_nodes_array[nodes] = 1"),
                         ("variables.py", "self._impl['val'][:, nodes] = val_checked")]:
        path = root / file
        code = path.read_text()
        if target not in code:
            raise RuntimeError(file)
        index = "np.asarray(nodes, dtype=np.intp) if isinstance(nodes, list) else nodes"
        path.write_text(code.replace(target, target.replace("nodes]", index + "]")))
    print("Local Horizon list-index compatibility mode enabled")
