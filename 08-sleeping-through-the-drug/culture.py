"""The toxin model in a growing culture, then the drug: the population share asleep, the bent killing curve, waking.

Population measure (every cell counted, divisions make two cells). Public ezgillespz growth engine, gelens.py's network.
  burn   1,000 fresh cells (no protein, operator free, mass 32) grow for BURN s in 600 s steps; once past CAP cells
         the culture is thinned at random back to CAP after every step (a random subset of a snapshot keeps the
         population measure). Recorded per step: cells, share with free toxin >= 5 .. 200, mean growth factor.
  doses  NSNAP snapshots, one every 3,600 s of further (capped) growth. Each snapshot gets the drug: kill = KMAX x the
         cell's own growth rate; 300 s steps for DOSE_H hours; the dead are dropped; cells still grow and divide.
         Recorded: living cells, split by free toxin < 50 (growing) and >= 50 (asleep). Pooled over snapshots and
         replicates, S(t) = living / start (snapshots share a history, so the se is over replicates).
  wash   the survivors at WASH_AT_H hours of each dose are washed (no drug) and followed in 300 s steps until each
         has divided once (at most WAIT_H hours): the time from the wash to its first division.
usage: culture.py REP [--kmax 5] [--cap 50000] [--quick]    seed 9100 + REP
Resumable: state in runs/work/pop_k<kmax>_r<REP>/ after every step; stops cleanly near 780 s; the next call goes
on; done.json when finished. Limits: 840 s, 1 GiB (compact states, 20,000 cells per engine call).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import gelens

ap = argparse.ArgumentParser()
ap.add_argument("rep", type=int)
ap.add_argument("--kmax", type=float, default=5.0)
ap.add_argument("--cap", type=int, default=50000)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
SEED = 9100 + a.rep
Q = a.quick
BURN, STEP_B = (1800.0, 600.0) if Q else (36000.0, 600.0)
NSNAP = 2 if Q else 12
DOSE_H, STEP_D, WASH_AT_H, WAIT_H = (1.0, 300.0, 0.5, 1.0) if Q else (24.0, 300.0, 6.0, 48.0)
CAP = 2000 if Q else a.cap
N0 = 200 if Q else 1000
TM = 1500                      # free toxin counts held one-hot; a cell past it stops the run (400 was passed once)
XS = (5, 10, 25, 50, 100, 200)
WORK = os.path.abspath(os.path.join(HERE, "runs", "work",
                                    "pop_k%g_r%d%s" % (a.kmax, a.rep, "_quick" if Q else "")))
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
NAMED = gelens.NAMED


def save(name, **kw):
    tmp = os.path.join(WORK, name + ".tmp.npz")
    np.savez(tmp, **kw); os.replace(tmp, os.path.join(WORK, name + ".npz"))


def load(name):
    p = os.path.join(WORK, name + ".npz")
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def pause(where):
    print("paused in %s" % where, flush=True); sys.exit(0)


def grow(eng, m, ix, C, k):
    """One 600 s burn step, capped. Returns cells and the record row."""
    C, _, ev = gelens.step(eng, m, ix, C, SEED * 100 + k, STEP_B)
    if (C[:, NAMED] == -2).any():
        raise RuntimeError("a cell passed TM free toxins")
    if len(C) > CAP:
        C = C[np.sort(np.random.default_rng([SEED, k]).choice(len(C), CAP, replace=False))]
    T = C[:, NAMED]
    row = [(k + 1) * STEP_B, len(C), ev, float(np.mean(gelens.gam_arr(T)))] + [float((T >= x).mean()) for x in XS]
    return C, row


def main():
    if os.path.exists(os.path.join(WORK, "done.json")):
        print("done already:", WORK); return
    m, eng, ix = gelens.engine(0.0, TM)
    md, engd, _ = gelens.engine(a.kmax, TM)
    print("network: %d species, %d reactions, scale 2^%d, worst rounding %.2e (drug: %.2e)"
          % (m.ns, m.nr, m.scale_bits, m.rate_rounding, md.rate_rounding), flush=True)
    st = load("state") or dict(C=np.tile(gelens.pack(np.asarray(m.x0, np.int32)[None, :], ix), (N0, 1)),
                               k=np.array(0), rec=np.zeros((0, 4 + len(XS))), snap=np.array(0), phase=np.array("burn"),
                               D=np.zeros((0, NAMED + 1), np.int32), kd=np.array(0), W=np.zeros((0, NAMED + 1), np.int32),
                               wroot_t=np.zeros(0), kw=np.array(0))
    C, k, rec, snap, phase = st["C"], int(st["k"]), st["rec"], int(st["snap"]), str(st["phase"])
    D, kd, W, wroot_t, kw = st["D"], int(st["kd"]), st["W"], st["wroot_t"], int(st["kw"])
    nb, nd, nw = int(round(BURN / STEP_B)), int(round(DOSE_H * 3600 / STEP_D)), int(round(WAIT_H * 3600 / STEP_D))
    per_hour = int(round(3600 / STEP_B))
    doses = load("doses") or dict(rec=np.zeros((0, 6)), starts=np.zeros((0, NAMED + 1), np.int32),
                                  wash=np.zeros((0, 3)))
    drec, starts, wash = doses["rec"], doses["starts"], doses["wash"]
    if drec.shape[1] == 5:                       # a record from before the ceiling column was added
        drec = np.hstack([drec, np.zeros((len(drec), 1))])

    def keep():
        save("state", C=C, k=np.array(k), rec=rec, snap=np.array(snap), phase=np.array(phase), D=D, kd=np.array(kd),
             W=W, wroot_t=wroot_t, kw=np.array(kw))
        save("doses", rec=drec, starts=starts, wash=wash)

    while snap < NSNAP:
        if phase == "burn":
            target = nb + snap * per_hour
            while k < target:
                if time.time() - T0 > 780:
                    keep(); pause("burn step %d of %d" % (k, target))
                C, row = grow(eng, m, ix, C, k); k += 1
                rec = np.vstack([rec, row])
                print("burn %d: t %.0f s, %d cells, %.3g events, share T>=50 %.2e" % (k, row[0], row[1], row[2], row[7]), flush=True)
            if snap == 0:
                save("snap0", C=C)                                  # the culture at the first dose (families start here)
            D, kd, phase = C.copy(), 0, "dose"
            W, wroot_t, kw = D[:0].copy(), np.zeros(0), 0
            starts = np.vstack([starts, D[D[:, NAMED] >= 25]])        # the start states with free toxin >= 25
            T = D[:, NAMED]
            drec = np.vstack([drec, [snap, 0.0, len(D), (T < 50).sum(), (T >= 50).sum(), 0]])
            over_tot = 0
            keep()
        if phase == "dose":
            over_tot = int(drec[-1, 5]) if len(drec) else 0
            while kd < nd:
                if time.time() - T0 > 780:
                    keep(); pause("dose %d step %d of %d" % (snap, kd, nd))
                over = 0
                if len(D):
                    D, _, ev = gelens.step(engd, md, ix, D, SEED * 100 + 50000 + snap * 1000 + kd, STEP_D)
                    over = int((D[:, NAMED] == -2).sum())     # a cell past the toxin ceiling: taken out and counted
                    D = D[D[:, NAMED] >= 0]
                kd += 1
                over_tot += over
                T = D[:, NAMED]
                drec = np.vstack([drec, [snap, kd * STEP_D, len(D), (T < 50).sum(), (T >= 50).sum(), over_tot]])
                if kd * STEP_D == WASH_AT_H * 3600:
                    W, wroot_t, kw = D.copy(), np.full(len(D), np.nan), 0
                if kd % 12 == 0:
                    print("dose %d: %.1f h, alive %d" % (snap, kd * STEP_D / 3600, len(D)), flush=True)
            phase = "wash"; keep()
        if phase == "wash":
            while kw < nw and len(W) and np.isnan(wroot_t).any():
                if time.time() - T0 > 780:
                    keep(); pause("wash %d step %d" % (snap, kw))
                todo = np.flatnonzero(np.isnan(wroot_t))
                out, root, _ = gelens.step(eng, m, ix, W[todo], SEED * 100 + 90000 + snap * 1000 + kw, STEP_D)
                kw += 1
                n_by_root = np.bincount(root, minlength=len(todo))
                divided = n_by_root > 1
                wroot_t[todo[divided]] = kw * STEP_D
                first = np.unique(root, return_index=True)[1]               # undivided ones go on as they are
                W[todo[~divided]] = out[first][~divided]
            for j in range(len(wroot_t)):
                wash = np.vstack([wash, [snap, j, wroot_t[j]]])
            snap += 1; phase = "burn"; keep()
            print("snapshot %d done: %d washed, first divisions at %s s" % (snap - 1, len(wroot_t), list(wroot_t)), flush=True)
    done = dict(rep=a.rep, seed=SEED, kmax=a.kmax, cap=CAP, burn_s=BURN, snapshots=NSNAP, dose_h=DOSE_H,
                wash_at_h=WASH_AT_H, wait_h=WAIT_H, quick=Q,
                burn_columns="t_s cells events mean_gam " + " ".join("share_T>=%d" % x for x in XS),
                dose_columns="snapshot t_s alive growing(T<50) asleep(T>=50) past_the_ceiling_so_far",
                toxin_ceiling=TM, ceiling_note="a cell whose free toxin passes the ceiling is taken out and counted; the curve is read only where that count is 0", wash_columns="snapshot survivor t_first_division_s (nan: none in wait)")
    save("final", burn_rec=rec, dose_rec=drec, wash=wash, starts=starts)
    json.dump(done, open(os.path.join(WORK, "done.json"), "w"), indent=1)
    print("DONE", json.dumps(done))


if __name__ == "__main__":
    main()
