"""Cells held still, food added and taken away again: the pathway alone, in ezgillespz (pathway.py, compact kernel,
thin=True: exact). 2000 cells with their own CheR/CheB (Poisson, seed 5001) and 2000 average cells; MeAsp 0 uM until
t = 0, STEP uM from 0 to 90 s, 0 again to 150 s; sampled every 0.1 s from -10 s.
Also: the same network in constant food against the exact stationary law (exact.py): share tumbling and tumbles per s.
-> results_step.json, runs/ep10_step.npz"""
import sys, os, time, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ezgillespz as gg
import chemo as ch, pathway as pw, exact as ex

CACHE = os.path.join(HERE, "runs"); os.makedirs(CACHE, exist_ok=True)
STEP, N, DT = 5.0, 2000, 0.1


def readiness(A):
    kR, kB, w, ak = ch.derived()
    return np.minimum(w * (A / ak) ** (ch.HILL / 2), ch.MOTOR_MAX)


def run(cher, cheb, seed):
    m = pw.model(0.0)
    X = gg.tile(m.x0, len(cher))
    X[:, 0], X[:, 1] = cher, cheb
    X[:, 2] = [ch.adapted_me(0.0, ch.set_point(r, b)) for r, b in zip(cher, cheb)]
    ts, A, tum, nt, X = pw.run_schedule(X, [0.0, STEP, 0.0], [10.0, 90.0, 60.0], DT, seed)
    return ts - 10.0, A, tum, nt


def half_return(t, y, t_on, t_off, base):
    """First time after t_on at which y (a mean curve) is back half way from its extreme to base."""
    sel = (t > t_on) & (t < t_off)
    yy, tt = y[sel], t[sel]
    j = np.argmax(np.abs(yy - base))
    ext = yy[j]
    for k in range(j, len(yy)):
        if abs(yy[k] - base) <= abs(ext - base) / 2:
            return float(tt[k] - t_on), float(ext)
    return None, float(ext)


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(5001)
    R, B = rng.poisson(ch.CHER, N), rng.poisson(ch.CHEB, N)
    out, arrays = {}, {}
    for name, (r, b), seed in (("poisson", (R, B), 5101), ("average", (np.full(N, ch.CHER), np.full(N, ch.CHEB)), 5102)):
        ts, A, tum, nt = run(r, b, seed)
        rd = readiness(A)
        base = float(rd[ts < 0].mean())
        h_on, ext_on = half_return(ts, rd.mean(1), 0.0, 90.0, base)
        h_off, ext_off = half_return(ts, rd.mean(1), 90.0, 150.0, base)
        ha_on, a_on = half_return(ts, A.mean(1), 0.0, 90.0, float(A[ts < 0].mean()))
        late = (ts > 60) & (ts < 90)
        out[name] = dict(cells=N, seed=seed, enzyme_seed=5001 if name == "poisson" else None, step_uM=STEP,
                         signal_before=float(A[ts < 0].mean()), signal_lowest_after_step=a_on,
                         signal_half_return_s=ha_on, signal_60_90s_after=float(A[late].mean()),
                         readiness_before_per_s=base, readiness_lowest=ext_on, readiness_half_return_s=h_on,
                         readiness_60_90s_after=float(rd[late].mean()),
                         readiness_highest_after_removal=ext_off, readiness_half_return_after_removal_s=h_off,
                         tumbles_per_s_before=float(nt[ts[1:] <= 0].mean() / DT),
                         tumbles_per_s_60_90s_after=float(nt[(ts[1:] > 60) & (ts[1:] <= 90)].mean() / DT),
                         share_tumbling_before=float(tum[ts < 0].mean()))
        arrays[name] = dict(A=A.astype(np.float32), tumbling=tum.astype(np.int8), readiness=rd.astype(np.float32),
                            tumbles=nt.astype(np.int16), cher=np.asarray(r), cheb=np.asarray(b))
        print(name, json.dumps(out[name]), "%.0f s" % (time.time() - t0), flush=True)
    f = os.path.join(CACHE, "ep10_step.npz")
    np.savez_compressed(f, t=ts, step_uM=STEP, **{"%s_%s" % (k, kk): v for k, d in arrays.items() for kk, v in d.items()})
    # constant food: the network (counted) against the exact stationary law
    chk = []
    for c, seed in ((0.0, 5201), (100.0, 5202)):
        m = pw.model(c)
        gg.prepare(m)
        eng = gg.make_engine(m, "compact", thin=True)
        X = gg.tile(m.x0, 4000)
        o = eng.segment(X, seed, 60.0)                                   # from the adapted state: reach stationarity
        assert o["flag"] is None
        X = o["X"].copy()
        tum, cnt = [], 0
        for k in range(40):
            o = eng.segment(np.ascontiguousarray(X, np.int32), seed * 1000 + k, 5.0, count=True)
            assert o["flag"] is None
            X = o["X"].copy(); tum.append(X[:, 4].mean()); cnt += o["counts"][:, 2].sum()
        ref = ex.stationary(c)
        share = float(np.mean(tum)); se_share = float(np.std(tum, ddof=1) / math.sqrt(len(tum)))
        rate = float(cnt / (4000 * 200.0))
        z_share = (share - ref["tumbling"]) / se_share
        chk.append(dict(food_uM=c, cells=4000, seed=seed, seconds=200.0, share_tumbling=share, se=se_share,
                        exact_share_tumbling=ref["tumbling"], z=z_share, tumbles_per_s=rate,
                        exact_tumbles_per_s=ref["tumbles_per_s"]))
        print(chk[-1], flush=True)
    res = dict(section="step", script="step.py", files={"step": f}, results=out, network_vs_exact=chk,
               wall_s=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(HERE, "results_step.json"), "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))
