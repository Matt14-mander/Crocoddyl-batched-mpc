"""Separate full-episode J3 peaks from the interval preceding first rejection."""
from pathlib import Path
import csv
import sys
import numpy as np
from go2_z1_boundary import write


def export(root):
    with (root/"episodes.csv").open() as f:
        rows=list(csv.DictReader(f))
    out=[]
    for panel in sorted({r["panel"] for r in rows}):
        with np.load(root/(panel+".npz")) as z:
            for r in rows:
                if r["panel"]!=panel:
                    continue
                key=r["name"]+"_"+r["arm"]
                t=z[key+"t"][1:]
                j=np.abs(z[key+"tau"][:,2])
                np.testing.assert_allclose(j.max(),float(r["J3_Nm"]))
                reject=float(r["first_reject_s"] or "inf")
                before=j[t<reject-1e-9]
                out.append(dict(name=r["name"],arm=r["arm"],ok=r["ok"],J3_headroom=r["J3_headroom"],
                     reject_s=r["first_reject_s"],peak_s=t[j.argmax()],peak_Nm=j.max(),
                     before_Nm=before.max() if len(before) and np.isfinite(reject) else None))
    write(root/"j3.csv",out)


if __name__=="__main__":
    export(Path(sys.argv[1]))

