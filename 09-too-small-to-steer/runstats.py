"""How long are runs in the slope? The same cells and seeds as runs.py slope (so the same trajectories), now with every
cell's motor switches kept: share of completed runs longer than 5, 10, 30 s, the share of running time spent in them,
and the longest, in the slope and with no slope. -> results_runstats.json"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import chemo as ch
import ezgillespz as _gg
ENGINE = "chemo.%s, ezgillespz %s, cpu" % (ch.swim.__name__, _gg.__version__)
import runs as rn

T, n = 600.0, 2000
R, B = rn.enzymes(n, 1001)
out = {}
for name, food, seed in (("poisson_slope", rn.SLOPE, 1101), ("poisson_flat", rn.FLAT, 1103)):
    o = ch.swim(R, B, food, T, seed, K=n, dt_rec=600.0, cap=3000)
    assert o["nev"].max() < 3000
    rl = rn.runs_of(o, n)
    x = o["xy"][:, -1, 0]
    out[name] = dict(engine=ENGINE, script="runstats.py", seed=seed, enzyme_seed=1001, cells=n, seconds=T, completed_runs=int(len(rl)),
                     drift_um_s_same_as_runs_py=float(x.mean() / T),
                     **{"share_runs_over_%ds" % s: float((rl > s).mean()) for s in (5, 10, 30)},
                     **{"share_run_time_in_runs_over_%ds" % s: float(rl[rl > s].sum() / rl.sum()) for s in (5, 10, 30)},
                     longest_run_s=float(rl.max()), mean_completed_run_s=float(rl.mean()))
    print(name, out[name], flush=True)
json.dump(out, open(os.path.join(HERE, "results_runstats.json"), "w"), indent=1)
