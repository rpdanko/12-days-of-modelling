"""The swimming runs behind the post's numbers (chemo.swim, exact), one section per call; each writes
results_<section>.json here and its recorded runs to runs/ep10_<section>.npz. Seeds are fixed below.

    runs.py slope     2000 cells with their own CheR/CheB (Poisson) and 2000 average cells, in the slope and in no
                      food gradient, 600 s each: drift, runs toward richer food and away, tumbles, run-length spread
    runs.py memory    the same slope with MEMORY x0.1, x1, x10 (500 Poisson cells, 300 s): model.py's question
    runs.py spot      1000 Poisson and 1000 average cells let go 400 um from a spot of food, 600 s: time to the food
    runs.py live      the numbers live's test reads (average cells; see results_live.json)
"""
import sys, os, time, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import chemo as ch
import ezgillespz as _gg
ENGINE = "chemo.%s, ezgillespz %s, cpu" % (ch.swim.__name__, _gg.__version__)

CACHE = os.path.join(HERE, "runs"); os.makedirs(CACHE, exist_ok=True)
SLOPE = (1, [100.0, 1000.0])          # c = 100 exp(x / 1000 um) uM: doubles every 693 um (chosen)
FLAT = (0, [100.0])
SPOT = (2, [1.0, 1000.0, 400.0, 0.0, 200.0])   # 1 uM everywhere + a Gaussian spot of 1000 uM peak, sd 200 um, at (400, 0)
NEAR = 100.0                          # "at the food": within 100 um of the spot's centre


def enzymes(n, seed):
    rng = np.random.default_rng(seed)
    return rng.poisson(ch.CHER, n).astype(float), rng.poisson(ch.CHEB, n).astype(float)


def q(a, p):
    return float(np.quantile(a, p))


def runs_of(o, K):
    """Durations of completed runs of the first K cells, from their recorded motor switches."""
    out = []
    for k in range(K):
        ev = o["ev"][k, :o["nev"][k]]
        starts = ev[ev[:, 4] == 0, 0]            # a run starts when the motor switches to run
        ends = ev[ev[:, 4] == 1, 0]
        for s in starts:
            e = ends[ends > s]
            if len(e):
                out.append(e[0] - s)
    return np.array(out)


def stats_drift(o, T):
    x = o["xy"][:, -1, 0].astype(float)
    s = o["summ"]
    return dict(drift_um_s=float(x.mean() / T), drift_se=float(x.std(ddof=1) / T / math.sqrt(len(x))),
                drift_share_of_speed=float(x.mean() / T / ch.SPEED),
                run_toward_richer_mean_s=float(s[:, 3].sum() / s[:, 2].sum()),
                run_away_mean_s=float(s[:, 5].sum() / s[:, 4].sum()),
                runs_toward_richer=int(s[:, 2].sum()), runs_away=int(s[:, 4].sum()),
                tumbles_per_s=float(s[:, 1].sum() / T / len(x)), share_tumbling=float(s[:, 0].sum() / T / len(x)),
                kept_share_of_candidates=float(s[:, 8].sum() / s[:, 7].sum()))


def slope():
    T, n = 600.0, 2000
    R, B = enzymes(n, 1001)
    avg = (np.full(n, float(ch.CHER)), np.full(n, float(ch.CHEB)))
    res, files = {}, {}
    for name, (r, b), food, seed in (("poisson_slope", (R, B), SLOPE, 1101), ("average_slope", avg, SLOPE, 1102),
                                     ("poisson_flat", (R, B), FLAT, 1103), ("average_flat", avg, FLAT, 1104)):
        t0 = time.time()
        o = ch.swim(r, b, food, T, seed, K=200, dt_rec=0.5, cap=3000)
        d = stats_drift(o, T)
        rl = runs_of(o, 200)
        d.update(cells=n, seconds=T, seed=seed, enzyme_seed=1001 if name.startswith("poisson") else None,
                 food=list(map(float, [food[0]] + food[1])), run_cv=float(rl.std() / rl.mean()),
                 runs_recorded=int(len(rl)), share_runs_over_5s=float((rl > 5).mean()),
                 share_runs_over_5s_exponential=float(math.exp(-5.0 / rl.mean())),
                 per_cell_tumbles_per_s_q10_50_90=[q(o["summ"][:, 1] / T, p) for p in (0.1, 0.5, 0.9)],
                 per_cell_drift_q10_50_90=[q(o["xy"][:, -1, 0] / T, p) for p in (0.1, 0.5, 0.9)],
                 wall_s=round(time.time() - t0, 1))
        res[name] = d
        f = os.path.join(CACHE, "ep10_%s.npz" % name)
        np.savez_compressed(f, t=o["t_all"], xy=o["xy"], tags_motor=o["mm"][:, ::10], t_tags_motor=o["t_all"][::10],
                            cher=r, cheb=b, summ=o["summ"], rec=o["rec"][:20], t_rec=o["t_rec"], ev=o["ev"][:20],
                            nev=o["nev"][:20], food=np.array([food[0]] + food[1]), seed=seed, speed=ch.SPEED)
        files[name] = f
        print(name, json.dumps(d)[:400], flush=True)
    # front to back, in the slope: a 2 um cell, and 4 s of swimming
    res["front_to_back"] = dict(cell_um=2.0, share_more_food_across_cell=math.exp(2.0 / SLOPE[1][1]) - 1,
                                share_more_food_over_4s_swim=math.exp(4 * ch.SPEED / SLOPE[1][1]) - 1,
                                doubling_distance_um=SLOPE[1][1] * math.log(2))
    return res, files


def memory():
    T, n = 300.0, 500
    R, B = enzymes(n, 2001)
    res = {}
    for f_ in (0.1, 1.0, 10.0):
        t0 = time.time()
        o = ch.swim(R, B, SLOPE, T, 2101, memory=ch.MEMORY * f_)
        d = stats_drift(o, T)
        d.update(memory_s=ch.MEMORY * f_, cells=n, seconds=T, seed=2101, enzyme_seed=2001, wall_s=round(time.time() - t0, 1))
        res["memory_x%g" % f_] = d
        print(f_, json.dumps(d)[:300], flush=True)
    return res, {}


def spot():
    T, n = 600.0, 1000
    R, B = enzymes(n, 3001)
    avg = (np.full(n, float(ch.CHER)), np.full(n, float(ch.CHEB)))
    res, files = {}, {}
    cx, cy = SPOT[1][2], SPOT[1][3]
    for name, (r, b), seed in (("poisson_spot", (R, B), 3101), ("average_spot", avg, 3102)):
        o = ch.swim(r, b, SPOT, T, seed, dt_all=0.5, K=50, dt_rec=0.1, cap=3000)
        d = np.hypot(o["xy"][:, :, 0] - cx, o["xy"][:, :, 1] - cy)          # (n, times)
        t = o["t_all"]
        hit = d <= NEAR
        first = np.where(hit.any(1), t[np.argmax(hit, 1)], np.inf)
        reached = np.isfinite(first)
        half = None
        for j in range(len(t)):
            if (hit[:, :j + 1].any(1)).mean() >= 0.5:
                half = float(t[j]); break
        start = math.hypot(cx, cy)
        res[name] = dict(cells=n, seconds=T, seed=seed, enzyme_seed=3001 if name.startswith("poisson") else None,
                         food=list(map(float, [SPOT[0]] + SPOT[1])), near_um=NEAR, start_distance_um=start,
                         share_near_at_end=float(hit[:, -1].mean()),
                         share_near_at_t={"%g" % s: float(hit[:, int(s / 0.5)].mean()) for s in (60, 120, 300, 600)},
                         share_farther_than_start_at_end=float((d[:, -1] > start).mean()),
                         share_reached_by_end=float(reached.mean()), time_half_reached_s=half,
                         first_arrival_q10_50_90_s=[q(first, p) if np.isfinite(q(first, p)) else None for p in (0.1, 0.5, 0.9)],
                         mean_distance_at_t={"%g" % s: float(d[:, int(s / 0.5)].mean()) for s in (0, 60, 120, 300, 600)})
        f = os.path.join(CACHE, "ep10_%s.npz" % name)
        np.savez_compressed(f, t=t, xy=o["xy"], cher=r, cheb=b, summ=o["summ"], rec=o["rec"], t_rec=o["t_rec"],
                            ev=o["ev"], nev=o["nev"], food=np.array([SPOT[0]] + SPOT[1]), seed=seed, speed=ch.SPEED)
        files[name] = f
        print(name, json.dumps(res[name])[:500], flush=True)
    return res, files


def live():
    """What live's test compares with: average cells, flat and slope (the page's own slope is (1, [100, 500]))."""
    res = []
    n = 2000
    avg = (np.full(n, float(ch.CHER)), np.full(n, float(ch.CHEB)))
    for food, T, seed in (((1, [100.0, 500.0]), 200.0, 4101), (SLOPE, 300.0, 4102), (FLAT, 300.0, 4103)):
        o = ch.swim(avg[0], avg[1], food, T, seed)
        d = stats_drift(o, T)
        x = o["xy"][:, -1, 0].astype(float)
        s = o["summ"][:, 1] / T
        res.append(dict(name="drift", food=dict(kind=food[0], p=food[1]), n=n, T=T, enzymes="average", seed=seed,
                        what="drift", value=d["drift_um_s"], se=d["drift_se"]))
        res.append(dict(name="tumbles", food=dict(kind=food[0], p=food[1]), n=n, T=T, enzymes="average", seed=seed,
                        what="tumbles", value=float(s.mean()), se=float(s.std(ddof=1) / math.sqrt(n))))
        res.append(dict(name="tumbling", food=dict(kind=food[0], p=food[1]), n=n, T=T, enzymes="average", seed=seed,
                        what="tumbling", value=d["share_tumbling"],
                        se=float((o["summ"][:, 0] / T).std(ddof=1) / math.sqrt(n))))
        print(res[-3:], flush=True)
    return {"checks": res}, {}


if __name__ == "__main__":
    sec = sys.argv[1]
    t0 = time.time()
    res, files = globals()[sec]()
    out = dict(section=sec, engine=ENGINE, script="runs.py %s" % sec, files=files, wall_s=round(time.time() - t0, 1),
               constants={k: getattr(ch, k) for k in ("RECEPTORS", "CHER", "CHEB", "TEAM", "E1", "M0", "KI", "KA", "ASTAR",
                                                     "HILL", "RUN", "TUMBLE", "SPEED", "MEMORY", "WINDOW", "MOTOR_MAX")},
               results=res)
    json.dump(out, open(os.path.join(HERE, "results_%s.json" % sec), "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))
