"""The chance section: colonies grown from founder cells, dosed, cleared or grown back. The two-state switch of model.py.

Exact: each cell's line of descent is independent, so the chance that a founder leaves no living cell at the end of
the dose solves the backward (Kolmogorov) equations of the two-type branching process,
    dq_G/dtau = GROW (q_G^2 - q_G) + ASLEEP (q_S - q_G) + kill (1 - q_G),   dq_S/dtau = WAKE (q_G - q_S),
integrated backward from the end (q = 0) through the dose (kill on) and the growth phase (kill off), rtol 1e-12.
P(cleared) = q_G^n0. The same equations with kill off and start (s_G, s_S) give the generating function of the counts
at the dose: P(none asleep at the dose) and the joint table. The averaged (mean, ODE) model is the linear equation for
the means: it gives the mean number asleep at the dose and the mean number alive at the end, never a chance.
Counted: the same colonies run in ezgillespz (model.colonies), COUNTED colonies per setting, seeds fixed below.

Settings (each a named row in results.json):
  main   model.py's defaults: one founder, 9.5 h growth, 3 h dose, sleep rate chosen for the toxin model's share
  live   the live colony's default: 4 founders, 4.15 h growth (about 300 cells), 3 h dose, sleep rate 0.01 per hour
         (raised ~140x above main so a dish of 300 holds a few sleepers: an illustration, said so)
-> chance.json (numbers.json holds the numbers the post quotes) and runs/ep09_fates.npz
usage: chance.py [--quick]   (--quick: 500 colonies, smoke only)
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.integrate import solve_ivp
import model as M

QUICK = "--quick" in sys.argv
COUNTED = 500 if QUICK else 20000
CACHE = os.path.abspath(os.path.join(HERE, "runs"))
SETTINGS = {
    "main": dict(n0=1, asleep=M.ASLEEP, grow_h=M.HOURS_GROW, dose_h=M.HOURS_DOSE, seed=2027),
    "live": dict(n0=4, asleep=0.01, grow_h=4.15, dose_h=3.0, seed=2031),
}
TOL = dict(rtol=1e-12, atol=1e-14, method="DOP853")


def back(q0, hours, asleep, kill):
    """q(hours) from q(0) = q0 under the backward equations (kill per hour on growing cells)."""
    mu, b = M.GROW, M.WAKE

    def f(t, q):
        g, s = q
        return [mu * (g * g - g) + asleep * (s - g) + kill * (1 - g), b * (g - s)]
    return solve_ivp(f, (0, hours), q0, **TOL).y[:, -1]


def exact(p):
    kill = M.KMAX * M.GROW
    qd = back([0.0, 0.0], p["dose_h"], p["asleep"], kill)                 # no survivor of the dose, from G / from S
    qc = back(qd, p["grow_h"], p["asleep"], 0.0)                          # ... from a founder at the start
    none = back([1.0, 0.0], p["grow_h"], p["asleep"], 0.0)                # P(no sleeper at the dose), one founder
    both = back([qd[0], 0.0], p["grow_h"], p["asleep"], 0.0)              # P(no sleeper at dose AND cleared)
    n0 = p["n0"]
    clear, none0, both0 = qc[0] ** n0, none[0] ** n0, both[0] ** n0
    # the averaged model: means, d m / dt = A m
    A = np.array([[M.GROW - p["asleep"], M.WAKE], [p["asleep"], -M.WAKE]])
    from scipy.linalg import expm
    m_dose = expm(A * p["grow_h"]) @ np.array([n0, 0.0])
    Ad = A - np.diag([kill, 0.0])
    m_end = expm(Ad * p["dose_h"]) @ m_dose
    mean_alive_during_dose = {"%g" % h: float((expm(Ad * h) @ m_dose).sum()) for h in (0, 0.5, 1, 1.5, 2, 2.5, 3)
                              if h <= p["dose_h"]}
    lam = np.linalg.eigvals(A).real.max()
    share = p["asleep"] / (lam + M.WAKE)                                  # balanced share asleep: S/G = a/(lam + b)
    return dict(p_cleared=clear, p_none_asleep_at_dose=none0, p_none_asleep_and_cleared=both0,
                p_some_asleep_and_cleared=clear - both0, mean_alive_at_dose=float(m_dose.sum()),
                mean_asleep_at_dose=float(m_dose[1]), mean_alive_at_end=float(m_end.sum()),
                mean_alive_during_dose_by_hours=mean_alive_during_dose,
                balanced_share_asleep=share / (1 + share))


def counted(p, n):
    asleep, alive = M.colonies(n, asleep=p["asleep"], seed=p["seed"]) if p["n0"] == 1 else founders(p, n)
    back_ = alive > 0
    return asleep, alive, dict(colonies=n, seed=p["seed"], cleared=int((~back_).sum()),
                               none_asleep_cleared=int(((asleep == 0) & ~back_).sum()),
                               none_asleep_grew_back=int(((asleep == 0) & back_).sum()),
                               some_asleep_cleared=int(((asleep > 0) & ~back_).sum()),
                               some_asleep_grew_back=int(((asleep > 0) & back_).sum()),
                               mean_asleep_at_dose=float(asleep.mean()),
                               asleep_at_dose_hist={int(k): int(v) for k, v in zip(*np.unique(asleep, return_counts=True))})


def founders(p, n):
    """As model.colonies, with n0 founders and this setting's times."""
    import ezgillespz as gg
    model = gg.NetModel(M.NET % (M.GROW, p["asleep"], M.WAKE, M.KMAX * M.GROW), "colony")
    model.set_scale(40)
    eng = gg.make_engine(model, "generated")
    X = gg.tile(model.x0, n); X[:, 0] = p["n0"]
    g = eng.segment(X, p["seed"], p["grow_h"]); X = g["X"].copy(); a = X[:, 1].copy(); X[:, 2] = 1
    d = eng.segment(X, p["seed"] + 1, p["dose_h"])
    assert g["flag"] is None and d["flag"] is None
    return a, d["X"][:, 0] + d["X"][:, 1]


def main():
    t0 = time.time()
    out = {"script": "chance.py", "quick": QUICK, "rates_per_hour": dict(grow=M.GROW, wake=M.WAKE, kmax=M.KMAX,
                                                                        kill_growing=M.KMAX * M.GROW), "settings": {}}
    fates = {}
    for name, p in SETTINGS.items():
        ex = exact(p)
        asleep, alive, ct = counted(p, COUNTED)
        pc = ct["cleared"] / COUNTED
        z = (pc - ex["p_cleared"]) / np.sqrt(ex["p_cleared"] * (1 - ex["p_cleared"]) / COUNTED)
        zn = ((ct["none_asleep_cleared"] + ct["none_asleep_grew_back"]) / COUNTED - ex["p_none_asleep_at_dose"]) / \
            np.sqrt(ex["p_none_asleep_at_dose"] * (1 - ex["p_none_asleep_at_dose"]) / COUNTED)
        doses = {"%g" % h: exact(dict(p, dose_h=h))["p_cleared"] for h in (1, 2, 3, 4, 6, 8, 12)}
        out["settings"][name] = dict(setting=p, exact=ex, counted=ct, z_cleared=float(z), z_none_asleep=float(zn),
                                     exact_p_cleared_by_dose_hours=doses)
        fates[name + "_asleep_at_dose"] = asleep[:100]; fates[name + "_alive_at_end"] = alive[:100]
        print(name, json.dumps(out["settings"][name], default=float), flush=True)
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "chance%s.json" % ("_quick" if QUICK else "")), "w"), indent=1, default=float)
    if not QUICK:
        np.savez(os.path.join(CACHE, "ep09_fates.npz"), note=np.array(
            "first 100 counted colonies per setting (chance.py, seeds in chance.json): sleepers at the dose, alive at the end"),
                 **fates)


if __name__ == "__main__":
    main()
