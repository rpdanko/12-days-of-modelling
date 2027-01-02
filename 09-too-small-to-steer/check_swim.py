"""Is the swimmer exact when the food it meets changes in time? A check against the exact law.

Set-up where the exact law can be computed: every cell keeps swimming on one heading through its tumbles too (glide
mode), up the slope c = 100 exp(x / 1000 um) uM or down it, so every cell meets the same food c(t) = 100 exp(+-SPEED t
/ 1000), rising or falling 3.3-fold in 60 s. Then (tags, motor) is a Markov chain with time-varying rates, and its law
solves the forward (master) equation, integrated with DOP853 at rtol 1e-10 on every tag count within 9000 of the start
(mass at the edges checked). Compared at t = 10, 20, ..., 60 s: mean and variance of the tags, share of cells tumbling;
z-scores with the exact law's own spread. Pass: every |z| < 4.5 (36 comparisons). A planted fault must fail: the same
swimmer reading the food where the cell was at the last whole 2 s (a fixed 2 s time step).
-> check_swim.txt, check_swim.json"""
import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.integrate import solve_ivp
import chemo as ch

N, T, LAM, SEED = 20000, 60.0, 1000.0, 4242
TIMES = np.arange(10.0, 61.0, 10.0)
food = (1, [100.0, LAM])
me0 = ch.adapted_me(100.0, ch.set_point(ch.CHER, ch.CHEB))
kR, kB, w, ak = ch.derived()
hh = ch.HILL / 2
LO_HI = {1: (me0 - 300, me0 + 9000), -1: (me0 - 9000, me0 + 300)}


def rhs(t, y, sign, me):
    n = len(me)
    p = y.reshape(n, 2)
    c = 100.0 * np.exp(sign * ch.SPEED * t / LAM)
    f = ch.TEAM * ch.E1 * (ch.M0 - me / ch.RECEPTORS) + ch.phi(c)
    a = 1.0 / (1.0 + np.exp(f))
    up = kR * ch.CHER * (1 - a); up[-1] = 0.0
    dn = kB * ch.CHEB * a; dn[0] = 0.0
    rt, tr = np.minimum(w * (a / ak) ** hh, ch.MOTOR_MAX), np.minimum(w * (ak / a) ** hh, ch.MOTOR_MAX)
    d = -p * (up + dn)[:, None]
    d[1:] += p[:-1] * up[:-1, None]
    d[:-1] += p[1:] * dn[1:, None]
    d[:, 0] += -rt * p[:, 0] + tr * p[:, 1]
    d[:, 1] += rt * p[:, 0] - tr * p[:, 1]
    return d.ravel()


def exact(sign):
    lo, hi = LO_HI[sign]
    me = np.arange(lo, hi + 1).astype(float)
    n = len(me)
    t1 = time.time()
    y0 = np.zeros((n, 2)); y0[me0 - lo, 0] = 1.0
    sol = solve_ivp(rhs, (0, T), y0.ravel(), method="DOP853", t_eval=TIMES, rtol=1e-10, atol=1e-14, args=(sign, me))
    print("exact law, sign %+d: %d states, %.0f s, %d rhs calls" % (sign, 2 * n, time.time() - t1, sol.nfev), flush=True)
    assert sol.success, sol.message
    out = []
    for k in range(len(TIMES)):
        p = np.maximum(sol.y[:, k].reshape(n, 2), 0)
        tot = p.sum()
        q = p.sum(1) / tot
        m1 = (q * me).sum(); var = (q * (me - m1) ** 2).sum(); m4 = (q * (me - m1) ** 4).sum()
        out.append(dict(t=float(TIMES[k]), mass=float(tot), edge=float(q[:20].sum() + q[-20:].sum()), mean=float(m1),
                        var=float(var), m4=float(m4), tumbling=float(p[:, 1].sum() / tot)))
    return out


def counted(sign, stale):
    o = ch.swim(np.full(N, ch.CHER), np.full(N, ch.CHEB), food, T, SEED + (sign > 0), me0=np.full(N, float(me0)),
                heading=0.0 if sign > 0 else np.pi, glide=True, stale=stale, dt_all=10.0)
    return o["mm"]                                                   # (N, 7, 2): tags, motor at t = 0, 10, ..., 60


def compare(ref, mm):
    rows, worst = [], 0.0
    for k, r in enumerate(ref):
        tags, mot = mm[:, k + 1, 0].astype(float), mm[:, k + 1, 1].astype(float)
        zm = (tags.mean() - r["mean"]) / np.sqrt(r["var"] / N)
        zv = (tags.var(ddof=1) - r["var"]) / np.sqrt((r["m4"] - r["var"] ** 2) / N)
        pt = min(max(r["tumbling"], 1.0 / N), 1 - 1.0 / N)
        zt = (mot.mean() - r["tumbling"]) / np.sqrt(pt * (1 - pt) / N)
        worst = max(worst, abs(zm), abs(zv), abs(zt))
        rows.append("t %4.0f  tags mean %9.2f (exact %9.2f, z %+6.2f)  var %7.1f (exact %7.1f, z %+6.2f)  tumbling %.4f "
                    "(exact %.4f, z %+6.2f)" % (r["t"], tags.mean(), r["mean"], zm, tags.var(ddof=1), r["var"], zv,
                                                mot.mean(), r["tumbling"], zt))
    return rows, worst


if __name__ == "__main__":
    t0 = time.time()
    import ezgillespz as gg
    lines = [__doc__.split("\n")[0], "engine: chemo.swim = %s, ezgillespz %s, cpu" % (ch.swim.__name__, gg.__version__),
             "%d cells, seeds %d/%d, tags start at %d, window %.1f s" % (N, SEED, SEED + 1, me0, ch.WINDOW)]
    summary = {}
    for sign, name in ((1, "up the slope"), (-1, "down the slope")):
        ref = exact(sign)
        lines.append("%s: exact law %.0f s; mass kept %.6f..%.6f; edge mass max %.2e" % (
            name, time.time() - t0, min(r["mass"] for r in ref), max(r["mass"] for r in ref), max(r["edge"] for r in ref)))
        rows, worst = compare(ref, counted(sign, 0.0))
        print(name, "swimmer worst z %.2f" % worst, flush=True)
        lines += rows + ["%s, swimmer: worst |z| %.2f" % (name, worst)]
        rows, worst_f = compare(ref, counted(sign, 2.0))
        lines += ["%s, planted fault (food read at the last whole 2 s):" % name] + rows + [
            "%s, planted fault: worst |z| %.2f" % (name, worst_f)]
        summary[name] = dict(worst_z=worst, worst_z_fault=worst_f)
    ok = all(v["worst_z"] < 4.5 for v in summary.values())
    caught = all(v["worst_z_fault"] >= 4.5 for v in summary.values())
    lines.append("swimmer %s; planted fault %s; overall %s  (%.0f s)" % ("PASS" if ok else "FAIL",
                 "caught" if caught else "NOT CAUGHT", "PASS" if ok and caught else "FAIL", time.time() - t0))
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(HERE, "check_swim.txt"), "w").write(txt + "\n")
    json.dump(dict(passed=bool(ok and caught), cells=N, seeds=[SEED, SEED + 1], comparisons=36, pass_bar=4.5, engine="%s, ezgillespz %s, cpu" % (ch.swim.__name__, gg.__version__), **summary),
              open(os.path.join(HERE, "check_swim.json"), "w"), indent=1)
