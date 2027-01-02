"""The four rules of chemo.py as a reaction network for ezgillespz (a cell held still, so the food is the same for every
cell and changes only in steps): tags and motor, with each cell's own CheR and CheB as species that never change.

    CheR -> CheR + Me       at kR (1 - A)            (propensity kR CheR (1 - A))
    CheB + Me -> CheB       at kB A / Me             (propensity kB CheB A)
    Run -> Tum              at W (A / AK)^(HILL/2)
    Tum -> Run              at W (AK / A)^(HILL/2)
A = 1 / (1 + exp(TEAM E1 (M0 - Me / RECEPTORS) + PHI)), PHI = TEAM ln((1 + c/KI) / (1 + c/KA)) for the food c of this
segment. A food step = a new model with the new PHI, started from the last segment's counts (as day 8's dose).
The compact kernel with thin=True makes every functional rate exact (ezgillespz.thinning)."""
import numpy as np
import ezgillespz as gg
import chemo as ch

NET = """begin parameters
    1 kR %r
    2 kB %r
    3 W %r
    4 AK %r
    5 HH %r
    6 NREC %r
    7 TE %r
    8 M0 %r
    9 PHI %r
   10 KMX %r
end parameters
begin functions
    1 Act() 1/(1+exp(TE*(M0-Mo/NREC)+PHI))
    2 fR() kR*(1-Act())
    3 fB() kB*Act()/max(Mo,1)
    4 fRT() min(W*(Act()/AK)^HH,KMX)
    5 fTR() min(W*(AK/Act())^HH,KMX)
end functions
begin species
    1 CheR() %d
    2 CheB() %d
    3 Me() %d
    4 Run() 1
    5 Tum() 0
end species
begin reactions
    1 1 1,3 fR
    2 2,3 2 fB
    3 4 5 fRT
    4 5 4 fTR
end reactions
begin groups
    1 Mo 3
end groups
"""


def model(c, memory=ch.MEMORY, cher=ch.CHER, cheb=ch.CHEB, me=None):
    kR, kB, w, ak = ch.derived(memory)
    if me is None:
        me = ch.adapted_me(c, ch.set_point(cher, cheb, memory))
    text = NET % (kR, kB, w, ak, ch.HILL / 2, float(ch.RECEPTORS), ch.TEAM * ch.E1, ch.M0, ch.phi(c), ch.MOTOR_MAX, cher, cheb, me)
    return gg.NetModel(text, "chemo_c%g" % c)


def activity_of(X, c):
    me = X[:, 2].astype(np.float64)
    f = ch.TEAM * ch.E1 * (ch.M0 - me / ch.RECEPTORS) + ch.phi(c)
    return 1.0 / (1.0 + np.exp(f))


def run_schedule(X, levels, durations, dt, seed, memory=ch.MEMORY, bits=None):
    """Run rows of X through food levels (uM) held for durations (s), sampling every dt s. Returns t, A (T, n),
    tumbling (T, n), tumbles per sample interval (T-1, n). Every segment has its own seed."""
    ts, As, tum, nt = [0.0], [activity_of(X, levels[0])], [X[:, 4].copy()], []
    t, k = 0.0, 0
    engines = {}
    for c, d in zip(levels, durations):
        if c not in engines:
            m = model(c, memory)
            if bits is None:
                gg.prepare(m)
                bits = m.scale_bits
            else:
                m.set_scale(bits)
            engines[c] = gg.make_engine(m, "compact", thin=True)
        eng = engines[c]
        for _ in range(int(round(d / dt))):
            out = eng.segment(np.ascontiguousarray(X, dtype=np.int32), seed * 100003 + k, dt, count=True)
            assert out["flag"] is None, out["flag"]
            X = out["X"].copy()
            k += 1
            t += dt
            ts.append(t); As.append(activity_of(X, c)); tum.append(X[:, 4].copy()); nt.append(out["counts"][:, 2].copy())
    return np.array(ts), np.array(As), np.array(tum), np.array(nt), X
