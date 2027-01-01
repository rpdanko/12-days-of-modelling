"""Check: counted colonies (model.py's engine) against chance.py's exact P(cleared), on fresh seeds and many colonies.
Both settings, 4 x 50,000 colonies each, seeds 3101.. / 3201..; pooled z and per-seed z. Also the kernel cross-check:
the same live setting on the "compact" engine. Limits 600 s, 1 GiB.  -> check_chance.txt
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ezgillespz as gg
import model as M
import chance as Ch

lines = []
for name, base in (("main", 3101), ("live", 3201)):
    p = Ch.SETTINGS[name]
    ex = Ch.exact(p)["p_cleared"]
    tot = cl = 0
    for r in range(4):
        q = dict(p, seed=base + r)
        a, alive = M.colonies(50000, asleep=q["asleep"], seed=q["seed"]) if q["n0"] == 1 else Ch.founders(q, 50000)
        c = int((alive == 0).sum()); tot += 50000; cl += c
        z = (c / 50000 - ex) / np.sqrt(ex * (1 - ex) / 50000)
        lines.append("%s seed %d: cleared %d / 50000 = %.4f vs exact %.4f, z %+.2f" % (name, q["seed"], c, c / 50000, ex, z))
    z = (cl / tot - ex) / np.sqrt(ex * (1 - ex) / tot)
    lines.append("%s pooled: %.5f vs exact %.5f, z %+.2f" % (name, cl / tot, ex, z))
    print(lines[-1], flush=True)
# the same live setting on another engine kind
p = Ch.SETTINGS["live"]
m = gg.NetModel(M.NET % (M.GROW, p["asleep"], M.WAKE, M.KMAX * M.GROW), "colony"); m.set_scale(40)
eng = gg.make_engine(m, "compact")
X = gg.tile(m.x0, 100000); X[:, 0] = p["n0"]
g = eng.segment(X, 3301, p["grow_h"]); X = g["X"].copy(); X[:, 2] = 1
d = eng.segment(X, 3302, p["dose_h"])
c = int(((d["X"][:, 0] + d["X"][:, 1]) == 0).sum()); ex = Ch.exact(p)["p_cleared"]
lines.append("live, compact engine, seeds 3301/3302: cleared %d / 100000 = %.4f vs exact %.4f, z %+.2f"
             % (c, c / 1e5, ex, (c / 1e5 - ex) / np.sqrt(ex * (1 - ex) / 1e5)))
open(os.path.join(HERE, "check_chance.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
