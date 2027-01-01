"""The Gelens et al. 2013 ccdAB toxin-antitoxin model in a growing, dividing cell, for the public ezgillespz package.

The model of Gelens et al. (2013), with a drug that kills at kmax x the cell's own growth rate (our choice), written here as a plain reaction network with constant rates so that the
public growth engine (ezgillespz.growth / growth_we) runs it exactly. Time is in seconds.

The Hill laws in free toxin T (transcription, growth, the dilution-corrected decay of mRNA and antitoxin, the kill) are
made constant by holding T one-hot: species T_0 .. T_TM, exactly one of them is 1 in a living cell. Every reaction that
changes T moves the one-hot index, every rate that depends on T is a constant per index. Nothing else changes in the law.
A cell that reaches T_TM + 1 is parked in the species "Over" (no reaction touches it) and counted: runs must show 0.
A killed cell is parked in "Dead" (its T index is gone, so it neither grows nor makes toxin).

Volume classes follow the lane (class 1 = rate x m_ref / Mass on every two-molecule binding; everything else class 0).
"""
import numpy as np

M_REF, M_BIRTH, M_DIV = 46, 32, 64
DC = 0.00028881                      # growth rate at no free toxin, per second (doubling ln 2 / DC = 40 min)
K5 = 312500000.0                     # 50^5: the Hill constant K = 50 free toxins, power 5
C = dict(tl_A=0.139, tl_T=0.033, aTH=0.005537098560354375, hTH=7.14972e-06, FdA=0.00023104800000000003,
         aA=1.9435215946843855e-05, hA=0.008775, hAT=0.001097, aTAT=6.478405315614617e-07,
         aA1=9.717607973421927e-06, hAA=0.01755, aTHL=0.05537098560354374, hTHL=2.72e-11,
         aATB=9.717607973421927e-05, hATB=4.17e-08, aAB=9.717607973421927e-05, hAB=3.33e-07)
OPS = ["O_F", "O_A", "O_AT", "O_TAT", "O_AA", "O_B", "O_B1", "O_B2"]


def hill(T):
    return K5 / (K5 + float(T) ** 5)


def gam(T):
    """Growth factor: 1 with no free toxin, 0.005 when toxin has stopped the cell."""
    return 0.005 + 0.995 * hill(T)


def gam_arr(T):
    """gam for an array of free-toxin counts (negative = dead or parked: 0)."""
    T = np.asarray(T, np.float64)
    return np.where(T >= 0, 0.005 + 0.995 * K5 / (K5 + np.maximum(T, 0) ** 5), 0.0)


def build(kmax=0.0, TM=800, tx_scale=1.0):
    """(net text, vc, index dict). kmax: kill = kmax x DC x gam(T) per second (0: no drug). tx_scale: checks only."""
    sp = ["M", "A", "AT", "TAT"] + OPS + ["Mass", "Dead", "Over"] + ["T_%d" % i for i in range(TM + 1)]
    ix = {s: k for k, s in enumerate(sp)}
    rx, vc = [], []

    def add(reac, prod, k, c):
        if k > 0:
            rx.append("%d %s %s %.17g" % (len(rx) + 1, ",".join(str(ix[r] + 1) for r in reac) or "0",
                                          ",".join(str(ix[q] + 1) for q in prod) or "0", k))
            vc.append(c)

    def T(i):
        return "T_%d" % i if i <= TM else "Over"

    # reactions that do not see T
    add(["M"], ["M", "A"], C["tl_A"], 0)
    ops = [("O_F", "O_A", "A", None, C["aA"], C["hA"]), ("O_F", "O_AT", "AT", None, C["aA"], C["hAT"]),
           ("O_F", "O_TAT", "TAT", None, C["aTAT"], C["hAT"]), ("O_A", "O_AA", "A", None, C["aA1"], C["hAA"]),
           ("O_A", "O_B", "AT", None, C["aATB"], C["hATB"]), ("O_AT", "O_B", "A", None, C["aAB"], C["hAB"])]
    for a, b, x, _, kon, koff in ops:
        add([x, a], [b], kon, 1)
        add([b], [x, a], koff, 0)
    for i in range(TM + 1):
        t = T(i)
        g = gam(i)
        add(["O_F", t], ["O_F", t, "M"], 0.1333 * tx_scale * hill(i), 0)               # transcription, repressed by free toxin
        add(["M", t], ["M", T(i + 1)], C["tl_T"], 0)                           # toxin made
        add(["AT", t], ["A", T(i + 1)], C["hTH"], 0)                            # AT -> A + T
        add(["AT", t], [T(i + 1)], C["FdA"], 0)                                 # antitoxin in AT degraded
        add(["TAT", t], ["AT", T(i + 1)], C["hTH"], 0)                          # TAT -> T + AT
        add(["TAT", t], [T(i + 2)], C["FdA"], 0)                                # antitoxin in TAT degraded: 2 T
        add(["M", t], [t], 0.00203 - DC * g, 0)                                 # mRNA decay (dilution kept apart)
        add(["A", t], [t], 0.00115524 - DC * g, 0)                              # antitoxin decay (dilution kept apart)
        add(["Mass", t], ["Mass", "Mass", t], DC * g, 0)                        # growth, slowed by free toxin
        add(["O_B", t], ["O_AA", T(i + 1)], C["hTHL"], 0)
        add(["O_B1", t], ["O_B", T(i + 1)], C["hTH"], 0)
        add(["O_B2", t], ["O_B1", T(i + 1)], C["hTH"], 0)
        add([t], ["Dead"], kmax * DC * g, 0)                                    # the drug: kmax x the growth rate
        if i > 0:
            s = T(i - 1)
            add(["A", t], ["AT", s], C["aTH"] * i, 1)                           # A + T -> AT
            add(["AT", t], ["TAT", s], C["aTH"] * i, 1)                         # T + AT -> TAT
            add(["O_AA", t], ["O_B", s], C["aTHL"] * i, 1)
            add(["O_B", t], ["O_B1", s], C["aTH"] * i, 1)
            add(["O_B1", t], ["O_B2", s], C["aTH"] * i, 1)
            add(["O_B2", t], ["TAT", "TAT", "O_F", s], C["aTH"] * i, 1)
            add(["O_AT", t], ["TAT", "O_F", s], C["aTH"] * i, 1)
    x0 = {s: 0 for s in sp}
    x0["O_F"], x0["Mass"], x0["T_0"] = 1, M_BIRTH, 1
    text = ("begin species\n%s\nend species\nbegin reactions\n%s\nend reactions\nbegin groups\n1 MassG %d\nend groups\n"
            % ("\n".join("%d %s() %d" % (k + 1, s, x0[s]) for k, s in enumerate(sp)), "\n".join(rx), ix["Mass"] + 1))
    ix["TM"] = TM
    return text, np.array(vc, np.int32), ix


def free_toxin(X, ix):
    """Free toxin of every walker (rows of X); -1 for a dead or parked cell."""
    t0 = ix["T_0"]
    blk = X[:, t0:t0 + ix["TM"] + 1]
    alive = blk.sum(axis=1) == 1
    return np.where(alive, blk.argmax(axis=1), -1)


def make_split(ix):
    """Division at Mass 64 -> 32 + 32; M A T AT TAT binomial (p 1/2); the operator and Dead / Over copied."""
    t0, TM, im = ix["T_0"], ix["TM"], ix["Mass"]
    counts = [ix[s] for s in ("M", "A", "AT", "TAT")]

    def split(x, rng):
        x1, x2 = x.copy(), x.copy()
        for k in counts:
            a = int(rng.binomial(int(x[k]), 0.5)); x1[k] = a; x2[k] = int(x[k]) - a
        blk = x[t0:t0 + TM + 1]
        if blk.sum() == 1:
            T = int(blk.argmax()); a = int(rng.binomial(T, 0.5))
            x1[t0:t0 + TM + 1] = 0; x2[t0:t0 + TM + 1] = 0
            x1[t0 + a] = 1; x2[t0 + T - a] = 1
        if x[im] != M_DIV:
            raise RuntimeError("division at mass %d" % x[im])
        x1[im] = x2[im] = M_BIRTH
        return x1, x2
    return split


BITS = 48      # the lane's choice for this model: at 40 bits the smallest constant (2.72e-11) rounds by 0.3 %


def engine(kmax=0.0, TM=400, device="cpu", tx_scale=1.0):
    """(model, SplitGrowthEngine, index dict), fixed-point scale 2^48 (the model's rate_rounding says how close)."""
    import ezgillespz as gg
    from ezgillespz.growth_we import SplitGrowthEngine
    text, vc, ix = build(kmax, TM, tx_scale)
    m = gg.NetModel(text, "gelens_kill%g" % kmax)
    gg.prepare(m, 500)
    m.set_scale(BITS)
    eng = SplitGrowthEngine(m, mass="MassG", m_ref=M_REF, divide_at=M_DIV, vc=vc, split=make_split(ix), device=device)
    return m, eng, ix


NAMED = 15     # M A AT TAT, 8 operator states, Mass Dead Over; then T_0 .. T_TM


def pack(X, ix):
    """Full states (n, ns) -> compact (n, 16): the named species, then free toxin (-1 dead, -2 parked past TM)."""
    T = free_toxin(X, ix)
    T = np.where(X[:, ix["Dead"]] > 0, -1, np.where(X[:, ix["Over"]] > 0, -2, T))
    return np.concatenate([X[:, :NAMED], T[:, None]], axis=1).astype(np.int32)


def step(eng, m, ix, C, seed, tau, chunk=20000):
    """Run compact cells C for tau seconds, divisions making two cells (population measure). Returns (compact cells,
    root of each in C, events). Seeds: seed * 1000 + chunk number, one per chunk."""
    outs, roots, ev = [], [], 0
    for k, a in enumerate(range(0, len(C), chunk)):
        o = eng.segment_split(unpack(C[a:a + chunk], ix, m.ns), seed=int(seed) * 1000 + k, tau=float(tau))
        if (np.asarray(o["events"]) < 0).any():
            raise RuntimeError("a walker stopped with a flag (events < 0)")
        outs.append(pack(o["X"], ix)); roots.append(o["root"] + a); ev += int(np.asarray(o["events"]).sum())
    if not outs:
        return C[:0], np.zeros(0, np.int64), 0
    return np.concatenate(outs), np.concatenate(roots), ev


def unpack(C, ix, ns):
    X = np.zeros((len(C), ns), np.int32)
    X[:, :NAMED] = C[:, :NAMED]
    ok = C[:, NAMED] >= 0
    X[np.flatnonzero(ok), ix["T_0"] + C[ok, NAMED]] = 1
    return X
