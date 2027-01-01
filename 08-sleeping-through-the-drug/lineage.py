"""The toxin model along single lines of descent (the lineage measure: follow one daughter at every division, as in a
mother machine). How much of its time one line spends asleep, how long each sleep lasts, and whether it comes back.

L lines start at the model's fresh cell; each 60 s step runs them in the public growth engine (divisions make two
cells) and keeps one cell per line at random (at most one division fits in 60 s, so this is the lineage law).
BURN s are run first and not counted, then KEEP s are recorded: free toxin T, antitoxin A, mRNA M and mass every 60 s
(int16, every line), so films can pick a line with a sleep. Asleep = free toxin >= 50 (growth below half).
usage: lineage.py CHUNK [--quick]      seed 9500 + CHUNK; L 500 lines per chunk
Resumable: runs/work/lin_c<CHUNK>/ after every 50 steps; stops cleanly near 780 s; done.json when finished.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import gelens

ap = argparse.ArgumentParser()
ap.add_argument("chunk", type=int)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
SEED = 9500 + a.chunk
L = 50 if a.quick else 500
BURN, KEEP, STEP = (600.0, 1200.0, 60.0) if a.quick else (30000.0, 200000.0, 60.0)
TM = 1500                      # free toxin counts held one-hot; a cell past it stops the run (400 was passed once)
WORK = os.path.abspath(os.path.join(HERE, "runs", "work",
                                    "lin_c%d%s" % (a.chunk, "_quick" if a.quick else "")))
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def main():
    if os.path.exists(os.path.join(WORK, "done.json")):
        print("done already:", WORK); return
    m, eng, ix = gelens.engine(0.0, TM)
    print("network: %d species, %d reactions, scale 2^%d, worst rounding %.2e" % (m.ns, m.nr, m.scale_bits, m.rate_rounding), flush=True)
    nb, nk = int(round(BURN / STEP)), int(round(KEEP / STEP))
    p = os.path.join(WORK, "state.npz")
    if os.path.exists(p):
        s = dict(np.load(p)); C, k, rec = s["C"], int(s["k"]), s["rec"]
    else:
        C = np.tile(gelens.pack(np.asarray(m.x0, np.int32)[None, :], ix), (L, 1)); k = 0
        rec = np.zeros((nk, L, 4), np.int16)                       # T, A, M, Mass per kept step
    cols = [gelens.NAMED, ix["A"], ix["M"], ix["Mass"]]
    while k < nb + nk:
        if time.time() - T0 > 780:
            np.savez(p + ".tmp.npz", C=C, k=np.array(k), rec=rec); os.replace(p + ".tmp.npz", p)
            print("paused at step %d of %d" % (k, nb + nk)); sys.exit(0)
        D, root, ev = gelens.step(eng, m, ix, C, SEED * 1000000 + k, STEP, chunk=L)
        if (D[:, gelens.NAMED] == -2).any():
            raise RuntimeError("a cell passed TM free toxins")
        rng = np.random.default_rng([SEED, k])
        order = rng.permutation(len(root))
        _, first = np.unique(root[order], return_index=True)
        C = D[order[first]]                                        # one cell per line, in line order
        if k >= nb:
            rec[k - nb] = np.clip(C[:, cols], -32768, 32767).astype(np.int16)
        k += 1
        if k % 50 == 0:
            np.savez(p + ".tmp.npz", C=C, k=np.array(k), rec=rec); os.replace(p + ".tmp.npz", p)
            T = C[:, gelens.NAMED]
            print("step %d/%d: T max %d, asleep now %d of %d, events last step %.3g" % (k, nb + nk, T.max(), (T >= 50).sum(), L, ev), flush=True)
    T = rec[:, :, 0].astype(np.int64)
    asleep = T >= 50
    ep = []                                                        # sleep episodes: (line, start step, length in steps)
    for j in range(L):
        x = np.concatenate([[False], asleep[:, j], [False]]).astype(np.int8)
        d = np.diff(x); st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        ep += [(j, int(s_), int(e_ - s_), bool(s_ > 0 and e_ < len(T))) for s_, e_ in zip(st, en)]
    np.savez(os.path.join(WORK, "final.npz"), rec=rec, episodes=np.array(ep, np.int64).reshape(-1, 4),
             columns=np.array("T A M Mass"), step_s=np.array(STEP))
    done = dict(chunk=a.chunk, seed=SEED, lines=L, burn_s=BURN, keep_s=KEEP, step_s=STEP,
                share_time_T_ge={str(x): float((T >= x).mean()) for x in (5, 10, 25, 50, 100, 200, 400)},
                share_per_line_T_ge50=[float(v) for v in asleep.mean(axis=0)],
                episodes=len(ep), complete_episodes=sum(e[3] for e in ep),
                lines_with_sleep=int(asleep.any(axis=0).sum()), quick=a.quick)
    json.dump(done, open(os.path.join(WORK, "done.json"), "w"), indent=1)
    print("DONE", json.dumps({k_: v for k_, v in done.items() if k_ != "share_per_line_T_ge50"}))


if __name__ == "__main__":
    main()
