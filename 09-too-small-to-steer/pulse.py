"""A brief puff of food to cells held still (as Block, Segall and Berg 1982 did to tethered cells), in ezgillespz
(pathway.py, exact): 2000 average cells and 2000 Poisson cells (enzyme seed 5001), MeAsp 5 uM for 1 s at t = 0, else 0.
Tumble readiness (run -> tumble rate) every 0.1 s from -10 s to 60 s: how long the response lasts.
-> results_pulse.json, runs/ep10_pulse.npz"""
import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ezgillespz as gg
import chemo as ch, pathway as pw
from step import readiness

CACHE = os.path.join(HERE, "runs"); os.makedirs(CACHE, exist_ok=True)
N, DT, C, ON = 2000, 0.1, 5.0, 1.0

if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(5001)
    R, B = rng.poisson(ch.CHER, N), rng.poisson(ch.CHEB, N)
    res, arr = {}, {}
    for name, (r, b), seed in (("average", (np.full(N, ch.CHER), np.full(N, ch.CHEB)), 6102), ("poisson", (R, B), 6101)):
        m = pw.model(0.0)
        X = gg.tile(m.x0, N)
        X[:, 0], X[:, 1] = r, b
        X[:, 2] = [ch.adapted_me(0.0, ch.set_point(a, bb)) for a, bb in zip(r, b)]
        ts, A, tum, nt, X = pw.run_schedule(X, [0.0, C, 0.0], [10.0, ON, 59.0], DT, seed)
        ts = ts - 10.0
        rd = readiness(A).mean(1)
        base = float(rd[ts < 0].mean())
        after = ts > ON
        j = np.argmax(np.where(after, rd, -1))                       # the overshoot after the puff ends
        peak = float(rd[j])
        back = None
        for k in range(j, len(ts)):
            if rd[k] - base <= (peak - base) / 2:
                back = float(ts[k]); break
        low = float(rd[(ts >= 0) & (ts <= ON + 1e-9)].min())
        res[name] = dict(cells=N, seed=seed, enzyme_seed=5001 if name == "poisson" else None, pulse_uM=C, pulse_s=ON,
                         readiness_before_per_s=base, readiness_lowest_during_pulse=low, overshoot_peak_per_s=peak,
                         overshoot_peak_at_s=float(ts[j]), overshoot_half_gone_at_s=back,
                         readiness_20_30s_per_s=float(rd[(ts > 20) & (ts < 30)].mean()))
        arr[name + "_readiness_mean"] = rd.astype(np.float32)
        arr[name + "_A"] = A.astype(np.float32)
        print(name, res[name], "%.0f s" % (time.time() - t0), flush=True)
    f = os.path.join(CACHE, "ep10_pulse.npz")
    np.savez_compressed(f, t=ts, pulse_uM=C, pulse_s=ON, **arr)
    json.dump(dict(section="pulse", script="pulse.py", files={"pulse": f}, results=res, wall_s=round(time.time() - t0, 1)),
              open(os.path.join(HERE, "results_pulse.json"), "w"), indent=1)
