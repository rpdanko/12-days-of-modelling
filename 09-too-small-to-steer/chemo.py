"""The rules of one E. coli cell, and an exact simulator of cells swimming through food that changes from place to place.

State of a cell: Me, the methyl tags on its receptors (a count); the motor, running or tumbling; its CheR and CheB
(enzyme counts, fixed for the cell); where it is and which way it points. The receptors' signal (kinase activity) is
read off the state, it is not a species:
    A = 1 / (1 + exp(F)),   F = TEAM E1 (M0 - Me / RECEPTORS) + TEAM ln((1 + c / KI) / (1 + c / KA))
with c the attractant (MeAsp, uM) where the cell is now. Four rules:
    1. CheR adds a tag, only to inactive receptors:   Me -> Me + 1   at  kR CheR (1 - A)
    2. CheB removes a tag, only from active ones:     Me -> Me - 1   at  kB CheB A
    3. the motor switches (CheY-P follows A at once):  run -> tumble at W (A / AK)^(HILL/2),  tumble -> run at W (AK / A)^(HILL/2)
       (each capped at MOTOR_MAX)
    4. a tumble ends with a new heading, uniform at random; a running cell swims straight at SPEED.
kR and kB are set by MEMORY (the return time of the tags after a small change) and by the set point ASTAR:
    with the average CheR and CheB, rule 1 and rule 2 balance exactly when A = ASTAR, whatever the food.

EXACT. A swimming cell sees c change along its run, so rules 1-3 have rates that change in time. swim() runs them in
ezgillespz.moving (version 0.2.3 or later), exactly: no time step enters the law.

Food fields (kind, p0, p1, p2, p3, p4):
    0 none   c = p0
    1 slope  c = p0 exp(x / p1)
    2 spot   c = p0 + p1 exp(-((x - p2)^2 + (y - p3)^2) / (2 p4^2))
"""
import math
import numpy as np

# ---- measured (sources in the blog post's references) and chosen numbers ------------------------------
RECEPTORS = 14000      # receptors per standard cell volume (Li & Hazelbauer 2004, RP437, rich medium)
CHER = 140             # CheR per standard cell volume (same table)
CHEB = 240             # CheB per standard cell volume (same table)
TEAM = 6               # receptors that switch together (Shimizu et al. 2010 fit)
E1 = 2.0               # free energy per tag, in kT (Shimizu et al. 2010 fit)
M0 = 0.5               # tags per receptor at which the signal is half on, empty receptors (same fit)
KI = 18.2              # MeAsp dissociation constant, inactive receptor, uM (a published fit, Mello & Tu 2007 via Shimizu 2010; chosen)
KA = 18.2 / 0.0062     # MeAsp dissociation constant, active receptor, uM (same fit)
ASTAR = 1.0 / 3.0      # adapted signal (kinase activity) at 22 C (Shimizu et al. 2010)
HILL = 10.0            # steepness of one motor's response to CheY-P (Cluzel et al. 2000), taking CheY-P as proportional to A
RUN = 1.0              # mean run at rest, s (typical value reported: Saragosti et al. 2012, citing Alon et al. 1998; chosen)
TUMBLE = 0.1           # mean tumble at rest, s (same source; chosen)
SPEED = 20.0           # swimming speed, um/s (chosen inside the 20-30 um/s reported: Saragosti 2012, Mears 2014)
MEMORY = 10.0          # s: chosen. In this model it is also how long a resting cell's signal noise lasts (measured 9.5 s, 12.6 s: Colin 2017, Keegstra 2017)
WINDOW = 0.2           # s: thinning window (any value gives the same law; it only sets the bound's tightness)
MOTOR_MAX = 100.0      # per s: cap on either motor switching rate (chosen: no run or tumble is expected to be shorter than ~10 ms)


def derived(memory=MEMORY, astar=ASTAR):
    """kR, kB per enzyme per second; W and AK of the motor."""
    g = TEAM * E1 / RECEPTORS                           # change of F per tag
    v = 1.0 / (memory * astar * (1 - astar) * g)        # total tag flux (both ways) that gives this return time
    kR, kB = astar * v / CHER, (1 - astar) * v / CHEB
    krt, ktr = 1.0 / RUN, 1.0 / TUMBLE
    w = math.sqrt(krt * ktr)
    ak = astar * (w / krt) ** (2.0 / HILL)
    return kR, kB, w, ak


def phi(c):
    return TEAM * math.log((1 + c / KI) / (1 + c / KA))


def set_point(cher, cheb, memory=MEMORY):
    """The signal this cell returns to, with its own enzyme counts: kR CheR (1 - A) = kB CheB A."""
    kR, kB, _, _ = derived(memory)
    return kR * cher / (kR * cher + kB * cheb)


def adapted_me(c, a):
    """Tags at which the signal is a in food c (rounded to a count)."""
    f = math.log((1 - a) / a)
    return int(round(RECEPTORS * (M0 + (phi(c) - f) / (TEAM * E1))))


def activity(me, c):
    f = TEAM * E1 * (M0 - me / RECEPTORS) + phi(c)
    return 1.0 / (1.0 + math.exp(f))


# ---- the exact swimmer ------------------------------------------------------------------------------------------------


def seeds(seed, n):
    """One 64-bit stream start per cell, each hashed from (seed, cell) so streams start at unrelated places."""
    out = np.empty(n, np.uint64)
    m = (1 << 64) - 1
    for i in range(n):
        z = (seed * 0x9E3779B97F4A7C15 + (i + 1) * 0xD1B54A32D192ED03) & m
        for _ in range(2):
            z = (z + 0x9E3779B97F4A7C15) & m
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
            z ^= z >> 31
        out[i] = z
    return out


def _food(kind, fp, x, y):
    if kind == 1:
        return fp[0] * math.exp(x / fp[1])
    if kind == 2:
        dx, dy = x - fp[2], y - fp[3]
        return fp[0] + fp[1] * math.exp(-(dx * dx + dy * dy) / (2 * fp[4] * fp[4]))
    return fp[0]


# ---- the same cells in the public package: ezgillespz.moving (0.2.3) -------------------------------------------------
NET_MOVING = """begin parameters
    1 kR %r
    2 kB %r
    3 W %r
    4 AK %r
    5 HH %r
    6 NREC %r
    7 TE %r
    8 M0 %r
    9 KI %r
   10 KA %r
   11 KMX %r
end parameters
begin functions
    1 Signal() 1/(1+exp(TE*(M0-Tags/NREC)+6*ln((1+Food/KI)/(1+Food/KA))))
    2 add_tag() kR*(1-Signal())
    3 remove_tag() kB*Signal()/max(Tags,1)
    4 stop_run() min(W*(Signal()/AK)^HH,KMX)
    5 stop_tumble() min(W*(AK/Signal())^HH,KMX)
end functions
begin species
    1 CheR() 140
    2 CheB() 240
    3 Me() 19054
    4 Run() 1
    5 Tumble() 0
    6 Food() 1
end species
begin reactions
    1 1 1,3 add_tag
    2 2,3 2 remove_tag
    3 4 5 stop_run
    4 5 4 stop_tumble
end reactions
begin groups
    1 Tags 3
    2 Food 6
end groups
"""


def food_expr(food, speed=SPEED, heading=0.0, stale=0.0):
    """The food field as an expression in x and y (BioNetGen grammar), for ezgillespz.moving. stale > 0 (checks only,
    a planted fault, glide on one heading along x): the food where the cell was at the last whole `stale` seconds."""
    kind, p = int(food[0]), list(food[1]) + [0.0] * 5
    if kind == 0:
        return "%r" % float(p[0])
    if kind == 1:
        if stale > 0:
            s, d = (1.0 if math.cos(heading) > 0 else -1.0), speed * stale
            return "%r*exp(%r*floor(%r*x/%r)*%r/%r)" % (float(p[0]), s, s, d, d, float(p[1]))
        return "%r*exp(x/%r)" % (float(p[0]), float(p[1]))
    if kind == 2:
        return "%r+%r*exp(-((x-%r)^2+(y-%r)^2)/%r)" % (float(p[0]), float(p[1]), float(p[2]), float(p[3]), 2 * float(p[4]) ** 2)
    raise ValueError("food kind %r" % kind)


def moving_model(memory=MEMORY):
    import ezgillespz as gg
    kR, kB, w, ak = derived(memory)
    return gg.NetModel(NET_MOVING % (kR, kB, w, ak, HILL / 2, float(RECEPTORS), TEAM * E1, M0, KI, KA, MOTOR_MAX), "swimmer")


def swim_ezg(cher, cheb, food, T, seed, start=None, memory=MEMORY, speed=SPEED, dt_all=1.0, K=0, dt_rec=0.05, cap=4000,
             me0=None, heading=None, glide=False, stale=0.0, window=WINDOW, device="cpu"):
    """The swimming cells, run by ezgillespz.moving. The run is cut into segments on the grid of
    recorded times (each segment its own seed, seed * 100003 + k); the state carries over exactly, so the cuts change
    the random numbers, never the law. summ[:, 7] = candidates (events + dropped), summ[:, 8] = events, summ[:, 9] = 0."""
    import ezgillespz as gg
    from ezgillespz import moving
    cher = np.asarray(cher, np.float64); cheb = np.asarray(cheb, np.float64)
    N = len(cher)
    kind, fp = int(food[0]), np.zeros(5)
    fp[:len(food[1])] = food[1]
    x0 = np.zeros(N) if start is None else np.asarray(start[0], np.float64)
    y0 = np.zeros(N) if start is None else np.asarray(start[1], np.float64)
    if heading is None:
        th0 = np.array([2 * math.pi * ((int(s) >> 11) + 0.5) / 2.0 ** 53 for s in seeds(seed + 7919, N)])
    else:
        th0 = np.full(N, float(heading))
    if me0 is None:
        me0 = np.array([adapted_me(_food(kind, fp, x0[i], y0[i]), set_point(cher[i], cheb[i], memory)) for i in range(N)],
                       np.float64)
    me0 = np.asarray(me0, np.float64)
    m = moving_model(memory)
    mo = moving.Motion({"Food": food_expr(food, speed, th0[0], stale)}, speed, moving=None if glide else "Run()",
                       turns=() if glide else [3], log=[2, 3], window=window)
    X = np.tile(m.x0, (N, 1)).astype(np.int32)
    X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4] = cher, cheb, np.rint(me0), 1, 0
    P = np.c_[x0, y0, th0]
    moving.prepare(m, mo, X, P)
    eng = moving.make_engine(m, mo, device)
    # the grid: every dt_all (all cells) and, for the first K, every dt_rec
    step = min(dt_all, dt_rec) if K else dt_all
    nseg = int(round(T / step))
    assert abs(nseg * step - T) < 1e-9 * T, "T must be a whole number of grid steps"
    ka = int(round(dt_all / step)); kr = int(round(dt_rec / step)) if K else 0
    assert abs(ka * step - dt_all) < 1e-9 and (not K or abs(kr * step - dt_rec) < 1e-9 or dt_rec >= T)
    nA = int(round(T / dt_all)) + 1
    nR = int(round(T / dt_rec)) + 1 if K else 1
    xy_all = np.zeros((N, nA, 2), np.float32); mm_all = np.zeros((N, nA, 2), np.float32)
    rec_s = np.zeros((max(K, 1), nR, 5), np.float32)

    def sig(X, P):
        c = _food_np(kind, fp, P[:, 0], P[:, 1])
        f = TEAM * E1 * (M0 - X[:, 2] / RECEPTORS) + TEAM * np.log((1 + c / KI) / (1 + c / KA))
        return 1.0 / (1.0 + np.exp(np.minimum(f, 700)))

    def record(j, X, P):
        if j % ka == 0:
            a = j // ka
            xy_all[:, a] = P[:, :2]; mm_all[:, a, 0] = X[:, 2]; mm_all[:, a, 1] = X[:, 4]
        if K and kr and j % kr == 0 and j // kr < nR:
            r = j // kr
            rec_s[:K, r, 0], rec_s[:K, r, 1] = P[:K, 0], P[:K, 1]
            rec_s[:K, r, 2] = sig(X[:K], P[:K]); rec_s[:K, r, 3] = X[:K, 4]; rec_s[:K, r, 4] = X[:K, 2]

    record(0, X, P)
    evs, cnt, nul, evn = [], np.zeros((N, 4), np.int64), np.zeros(N, np.int64), np.zeros(N, np.int64)
    lcap = int(20 + 220 * step)
    for k in range(nseg):
        o = eng.segment(X, P, seed * 100003 + k, step, t0=k * step, log_cap=lcap)
        assert o["flag"] is None, o["flag"]
        X, P = o["X"], o["P"]
        cnt += o["counts"]; nul += o["nulls"]; evn += o["events"]
        g = np.arange(o["log"].shape[1]) < o["logged"][:, None]
        i = np.nonzero(g)[0]
        evs.append(np.c_[i, o["log"][g]])
        record(k + 1, X, P)
    ev = np.concatenate(evs) if evs else np.zeros((0, 6))
    ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]                  # cell, t, x, y, heading after, reaction (2 or 3)
    # runs and tumbles from the motor switches (each cell starts running at t = 0 at its start)
    cell = ev[:, 0].astype(np.int64)
    first = np.r_[True, cell[1:] != cell[:-1]] if len(ev) else np.zeros(0, bool)
    pt = np.where(first, 0.0, np.r_[0.0, ev[:-1, 1]])
    px = np.where(first, x0[cell], np.r_[0.0, ev[:-1, 2]])
    py = np.where(first, y0[cell], np.r_[0.0, ev[:-1, 3]])
    stop = ev[:, 5] == 2
    dur = ev[:, 1] - pt
    if kind == 2:
        gain = np.hypot(px - fp[2], py - fp[3]) - np.hypot(ev[:, 2] - fp[2], ev[:, 3] - fp[3])
    else:
        gain = ev[:, 2] - px
    summ = np.zeros((N, 10))
    up, dn = stop & (gain > 0), stop & ~(gain > 0)
    summ[:, 1] = np.bincount(cell[stop], minlength=N)
    summ[:, 2] = np.bincount(cell[up], minlength=N); summ[:, 3] = np.bincount(cell[up], dur[up], minlength=N)
    summ[:, 4] = np.bincount(cell[dn], minlength=N); summ[:, 5] = np.bincount(cell[dn], dur[dn], minlength=N)
    tum_end = ~stop
    ttum = np.bincount(cell[tum_end], dur[tum_end], minlength=N)
    last = np.r_[cell[1:] != cell[:-1], True] if len(ev) else np.zeros(0, bool)
    open_t = last & stop                                          # still tumbling at T
    ttum += np.bincount(cell[open_t], T - ev[open_t, 1], minlength=N)
    summ[:, 0] = ttum; summ[:, 6] = X[:, 2]; summ[:, 7] = evn + nul; summ[:, 8] = evn
    # the first K cells' switches: t, x, y, heading, motor after
    rec_e = np.zeros((max(K, 1), cap, 5)); ne = np.zeros(max(K, 1), np.int64)
    for k in range(K):
        e = ev[cell == k][:cap]
        ne[k] = len(e)
        rec_e[k, :len(e), :4] = e[:, 1:5]; rec_e[k, :len(e), 4] = (e[:, 5] == 2)
    return dict(xy=xy_all, mm=mm_all, t_all=np.linspace(0, T, nA), rec=rec_s[:K], t_rec=np.arange(nR) * dt_rec,
                ev=rec_e[:K], nev=ne[:K], summ=summ, me0=me0, th0=th0, engine="ezgillespz %s moving (%s)" % (gg.__version__, device))


def _food_np(kind, fp, x, y):
    if kind == 1:
        return fp[0] * np.exp(x / fp[1])
    if kind == 2:
        return fp[0] + fp[1] * np.exp(-((x - fp[2]) ** 2 + (y - fp[3]) ** 2) / (2 * fp[4] ** 2))
    return np.full(len(x), fp[0])


swim = swim_ezg
