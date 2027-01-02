"""No two cells alike: each of the 2000 Poisson cells of runs.py slope (enzyme seed 1001), its exact long-run
tumbling in food that does not change (exact.py, 100 uM), against the averaged model (every cell = the average cell).
Then: does a cell's own resting tumbling predict how fast it climbed the slope (ep10_poisson_slope.npz)? And the
resting signal's noise: its size (exact) and how long it lasts (from the recorded flat runs).
-> results_percell.json"""
import sys, os, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import chemo as ch, exact as ex

CACHE = os.path.join(HERE, "runs"); os.makedirs(CACHE, exist_ok=True)
t0 = time.time()
sl = np.load(os.path.join(CACHE, "ep10_poisson_slope.npz"))
fl = np.load(os.path.join(CACHE, "ep10_poisson_flat.npz"))
R, B = sl["cher"], sl["cheb"]
T = float(sl["t"][-1])
uniq = {}
tum, rate = np.empty(len(R)), np.empty(len(R))
for i, (r, b) in enumerate(zip(R, B)):
    key = (int(r), int(b))
    if key not in uniq:
        uniq[key] = ex.stationary(100.0, r, b, half=400)
    tum[i], rate[i] = uniq[key]["tumbling"], uniq[key]["tumbles_per_s"]
avg = ex.averaged(100.0)
st_avg = ex.stationary(100.0)
drift = sl["xy"][:, -1, 0] / T
counted_rate = fl["summ"][:, 1] / float(fl["t"][-1])
order = np.argsort(tum)
dec = len(R) // 10
lo_d, hi_d = order[:dec], order[-dec:]


def q(a, p):
    return float(np.quantile(a, p))


# noise: autocorrelation of the signal in 20 recorded resting cells (0.5 s grid, 600 s), average and Poisson
def corr_time(rec):
    A = rec[:, :, 2].astype(float)
    A = A - A.mean(1, keepdims=True)
    v = (A * A).mean()
    ac = [1.0] + [float((A[:, k:] * A[:, :-k]).mean() / v) for k in range(1, 121)]
    for k, a in enumerate(ac):
        if a < math.exp(-1):
            return 0.5 * k, ac
    return None, ac


af = np.load(os.path.join(CACHE, "ep10_average_flat.npz"))
tau, ac = corr_time(af["rec"])
res = dict(
    script="percell.py", cells=int(len(R)), enzyme_seed=1001, food_uM=100.0,
    cher_q10_50_90=[q(R, p) for p in (0.1, 0.5, 0.9)], cheb_q10_50_90=[q(B, p) for p in (0.1, 0.5, 0.9)],
    set_point_q10_50_90=[q(np.array([ch.set_point(r, b) for r, b in zip(R, B)]), p) for p in (0.1, 0.5, 0.9)],
    share_tumbling_exact_q10_50_90=[q(tum, p) for p in (0.1, 0.5, 0.9)],
    share_tumbling_ratio_q90_over_q10=q(tum, 0.9) / q(tum, 0.1),
    tumbles_per_s_exact_q10_50_90=[q(rate, p) for p in (0.1, 0.5, 0.9)],
    tumbles_per_s_ratio_q90_over_q10=q(rate, 0.9) / q(rate, 0.1),
    share_tumbling_mean_over_cells=float(tum.mean()), tumbles_per_s_mean_over_cells=float(rate.mean()),
    averaged_model=dict(share_tumbling=avg["tumbling"], tumbles_per_s=avg["tumbles_per_s"], signal=avg["A"]),
    average_cell_exact=st_avg,
    counted_flat_tumbles_per_s_q10_50_90=[q(counted_rate, p) for p in (0.1, 0.5, 0.9)],
    counted_vs_exact_per_cell_corr=float(np.corrcoef(counted_rate, rate)[0, 1]),
    slope_drift_um_s_by_resting_tumbling=dict(
        least_tumbling_tenth=float(drift[lo_d].mean()), most_tumbling_tenth=float(drift[hi_d].mean()),
        least_tumbling_tenth_se=float(drift[lo_d].std(ddof=1) / math.sqrt(dec)),
        most_tumbling_tenth_se=float(drift[hi_d].std(ddof=1) / math.sqrt(dec)),
        all=float(drift.mean()), least_share_tumbling=float(tum[lo_d].mean()), most_share_tumbling=float(tum[hi_d].mean())),
    signal_noise=dict(sd_over_mean_exact_average_cell=st_avg["sd_A"] / st_avg["mean_A"],
                      measured_for_comparison="0.44 (Keegstra 2017, the blog post's references)",
                      correlation_time_s_recorded=tau, memory_s=ch.MEMORY, recorded_cells=20, grid_s=0.5,
                      source="ep10_average_flat.npz rec (seed 1104)"),
    wall_s=round(time.time() - t0, 1))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(HERE, "results_percell.json"), "w"), indent=1)
