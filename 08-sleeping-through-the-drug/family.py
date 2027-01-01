"""Recorded families of the toxin model for the films: every cell descended from one founder, with its free toxin and
mass every 60 s, its parent, birth, end and fate.

Founders are cells drawn at random from the culture at the first dose of culture.py replicate 0 (snap0.npz,
balanced growth, population measure). Families are searched in batches of B founders, run together in the public
growth engine (60 s steps, seeds (SEED, batch, step)); the first family that meets the pick rule is kept, and its
batch is run again with the same seeds (the same walkers) to record that family cell by cell. The film's last phase
(after the wash) then runs the family alone with new seeds, which is the same law (the process is Markov).
  family  B cells grow for PRE_H = 4 h, then the drug (kmax 5) for DOSE_H = 3 h, all in the same batch.
          pick: a cell of the family had free toxin >= PICK_T (50: growth at or below half) when the drug came, AND
          a cell of the family is alive when the drug is washed away, AND the family has <= 64 cells at the dose.
          The picked family then runs 2 h more after the wash.                         -> runs/ep09_family.npz
  tree    B cells grow for PRE_H = 5 h (about 8 divisions), no drug. pick: a cell with free toxin >= PICK_T (50)
          for PICK_STEPS x 60 s in a row, <= 400 cells. Nothing runs after it.          -> runs/ep09_tree.npz
Fields: tgrid (K,) s; parent (n,) (-1 founder); born, end (n,) s; fate (n,) 0 alive at the end, 1 divided, 2 killed;
T (n, K) free toxin (-1 when not alive); mass (n, K) (0 when not alive); dose [on, off] s (empty for tree); kmax;
seed; picked (the rule and how many families were searched); how.
usage: family.py family|tree [--more HOURS]      seeds 9700 (family) / 9800 (tree). "--more H" re-runs the same picked family (same seeds, so the shared part is the same record) with H hours after the
wash instead of 2, to ep09_<mode>_more.npz: the first file is left as it is, and the cells in both keep their numbers.
Resumable search: the batch counter is kept in runs/work/<mode>_search.json.
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import gelens

MODE = sys.argv[1]
assert MODE in ("family", "tree")
SEED = 9700 if MODE == "family" else 9800
B = 200
STEP = 60.0
PRE_H = 4.0 if MODE == "family" else 5.0     # tree: 5 h from one cell is about 8 divisions
DOSE_H = 3.0
AFTER_H = 2.0 if MODE == "family" else 0.0   # tree: none, or 2 more hours triple the cells to draw
MORE = float(sys.argv[sys.argv.index("--more") + 1]) if "--more" in sys.argv else 0.0
if MORE:                                     # "--more H": the same run with H hours after the wash instead of 2,
    AFTER_H = MORE                           # written beside the first file; the cells it shares keep their numbers
KMAX = 5.0
MAXCELLS = 64 if MODE == "family" else 400
PICK_T = 50                                  # free toxin that counts as asleep (growth at or below half)
PICK_STEPS = 10                              # tree only: 60 s steps in a row with such a cell (the
                                             # model's own stops are short: median 9 min over 1,000 lines)
TM = 1500
CACHE = os.path.abspath(os.path.join(HERE, "runs"))
WORK = os.path.join(CACHE, "ep09_work")
SNAP = os.path.join(WORK, "pop_k5_r0", "snap0.npz")
NAMED = gelens.NAMED
T0 = time.time()


def run_phases(phases, founders, b, ix, record_tree=None):
    """Run every founder's family through `phases` [(engine, model, steps)] in one batch.
    Returns per-family summaries and, for record_tree, that family's cells (id -> record) and its living cells."""
    C, tree = founders.copy(), np.arange(len(founders))
    ids = np.where(tree == record_tree, 0, -1) if record_tree is not None else None
    rec = {0: dict(parent=-1, born=0.0, end=None, fate=0, T={}, mass={})} if record_tree is not None else {}
    nxt, k = 1, 0
    n_f = len(founders)
    asleep_steps, run_now = np.zeros(n_f, np.int64), np.zeros(n_f, np.int64)
    cells_at, asleep_at = np.zeros(n_f, np.int64), np.zeros(n_f, bool)
    for ph, (eng, m, steps) in enumerate(phases):
        if ph:                                                      # the state when this phase starts
            cells_at = np.bincount(tree, minlength=n_f)
            asleep_at = np.bincount(tree[C[:, NAMED] >= PICK_T], minlength=n_f) > 0
        for _ in range(steps):
            if len(C) == 0:
                k += 1; continue
            D, root, _ = gelens.step(eng, m, ix, C, int(SEED) * 100000 + b * 1000 + k, STEP, chunk=max(len(C), 1))
            if (D[:, NAMED] == -2).any():
                raise RuntimeError("a cell passed TM free toxins")
            n_in = len(C)
            newtree = tree[root]
            if record_tree is not None:
                newids = np.full(len(D), -1)
                for i in np.flatnonzero(newtree == record_tree):
                    r = root[i]
                    if i < n_in and not (root[n_in:] == r).any():
                        newids[i] = ids[r]                          # no division: the same cell goes on
                    else:                                           # a division: the mother ends, two new cells
                        mom = ids[r]
                        if rec[mom]["end"] is None:
                            rec[mom]["end"], rec[mom]["fate"] = (k + 0.5) * STEP, 1
                        newids[i] = nxt
                        rec[nxt] = dict(parent=mom, born=(k + 0.5) * STEP, end=None, fate=0, T={}, mass={}); nxt += 1
                for i in np.flatnonzero((newtree == record_tree) & (D[:, NAMED] < 0)):
                    if rec[newids[i]]["end"] is None:
                        rec[newids[i]]["end"], rec[newids[i]]["fate"] = (k + 1) * STEP, 2
                ids = newids
            alive = D[:, NAMED] >= 0
            C, tree = D[alive], newtree[alive]
            if record_tree is not None:
                ids = ids[alive]
                for i in np.flatnonzero(tree == record_tree):
                    rec[ids[i]]["T"][k + 1] = int(C[i, NAMED]); rec[ids[i]]["mass"][k + 1] = int(C[i, ix["Mass"]])
            k += 1
            sl = np.bincount(tree[C[:, NAMED] >= PICK_T], minlength=n_f) > 0
            run_now = np.where(sl, run_now + 1, 0); asleep_steps = np.maximum(asleep_steps, run_now)
    live = np.bincount(tree, minlength=n_f)
    if phases[0][2] == k:                                           # one phase only (tree): "at" = at the end
        cells_at, asleep_at = live, np.bincount(tree[C[:, NAMED] >= PICK_T], minlength=n_f) > 0
    return dict(live_at_end=live, cells_at_dose=cells_at, asleep_at_dose=asleep_at,
                longest_asleep_steps=asleep_steps, C=C, tree=tree, ids=ids, steps=k), rec


def main():
    out_path = os.path.join(CACHE, "ep09_%s%s.npz" % (MODE, "_more" if MORE else ""))
    if os.path.exists(out_path):
        print("done already:", out_path); return
    if not os.path.exists(SNAP):
        sys.exit("no snap0.npz yet (culture.py 0 must reach its first dose)")
    pool = np.load(SNAP)["C"]
    m, eng, ix = gelens.engine(0.0, TM)
    md, engd, _ = gelens.engine(KMAX, TM)
    npre, ndose = int(round(PRE_H * 3600 / STEP)), int(round(DOSE_H * 3600 / STEP))
    phases = [(eng, m, npre)] + ([(engd, md, ndose)] if MODE == "family" else [])
    st_p = os.path.join(WORK, "%s_search.json" % MODE)
    st = json.load(open(st_p)) if os.path.exists(st_p) else dict(b=0, hit=None)
    while st["hit"] is None:
        if time.time() - T0 > 650:
            json.dump(st, open(st_p, "w")); print("search paused at batch %d" % st["b"]); sys.exit(0)
        b = st["b"]
        founders = pool[np.random.default_rng([SEED, b]).choice(len(pool), B, replace=False)]
        try:
            s, _ = run_phases(phases, founders, b, ix)
        except RuntimeError as e:                 # a cell in this batch passed our free-toxin ceiling: skip the batch
            st["skipped"] = st.get("skipped", 0) + 1; st["b"] = b + 1
            json.dump(st, open(st_p, "w")); print("batch %d skipped (%s)" % (b, e), flush=True); continue
        if MODE == "family":
            ok = s["asleep_at_dose"] & (s["live_at_end"] > 0) & (s["cells_at_dose"] <= MAXCELLS)
        else:
            ok = (s["longest_asleep_steps"] >= PICK_STEPS) & (s["live_at_end"] > 0) & (s["live_at_end"] <= MAXCELLS)
        print("batch %d: %d families, asleep at the dose %d, of those alive after it %d, meeting the whole rule %d"
              % (b, B, int(s["asleep_at_dose"].sum()), int((s["asleep_at_dose"] & (s["live_at_end"] > 0)).sum()),
                 int(ok.sum())), flush=True)
        if ok.any():
            st["hit"] = dict(batch=b, tree=int(np.flatnonzero(ok)[0]), searched=b * B + int(np.flatnonzero(ok)[0]) + 1)
        st["b"] = b + 1
        json.dump(st, open(st_p, "w"))
    b, j = st["hit"]["batch"], st["hit"]["tree"]
    founders = pool[np.random.default_rng([SEED, b]).choice(len(pool), B, replace=False)]
    s, rec = run_phases(phases, founders, b, ix, record_tree=j)
    k0 = s["steps"]
    C, ids = s["C"][s["tree"] == j], list(s["ids"][s["tree"] == j])
    DT = 300.0 if MORE else STEP                                    # the after-the-wash step (--more: 5 min)
    k_after = k0                                                    # the first index of the after-the-wash part
    t_of = lambda kk, half=0.0: (min(kk, k_after) * STEP + max(0, kk - k_after) * DT + half * (STEP if kk < k_after else DT))
    n_wash = len(C)                                                 # --more stops an hour after the first division,
    k_div = None                                                    # or the family would double away for days
    for _ in range(int(round(AFTER_H * 3600 / DT))):                # after the wash: the family alone, new seeds
        if k_div is not None and (k0 - k_div) * DT >= 3600:
            break
        if len(C) == 0:
            k0 += 1; continue
        D, root, _ = gelens.step(eng, m, ix, C, int(SEED) * 100000 + 999000 + k0, DT, chunk=max(len(C), 1))
        n_in = len(C)
        newids = np.full(len(D), -1)
        for i in range(len(D)):
            r = root[i]
            if i < n_in and not (root[n_in:] == r).any():
                newids[i] = ids[r]
            else:
                mom = ids[r]
                if rec[mom]["end"] is None:
                    rec[mom]["end"], rec[mom]["fate"] = t_of(k0, 0.5), 1
                nid = max(rec) + 1
                rec[nid] = dict(parent=mom, born=t_of(k0, 0.5), end=None, fate=0, T={}, mass={}); newids[i] = nid
        for i in np.flatnonzero(D[:, NAMED] < 0):
            if rec[newids[i]]["end"] is None:
                rec[newids[i]]["end"], rec[newids[i]]["fate"] = t_of(k0 + 1), 2
        alive = D[:, NAMED] >= 0
        C, ids = D[alive], list(newids[alive])
        k0 += 1
        if MORE and k_div is None and len(C) > n_wash:
            k_div = k0; print("the survivor divided at %.1f h after the wash" % ((k0 - k_after) * DT / 3600), flush=True)
        for i in range(len(C)):
            rec[ids[i]]["T"][k0] = int(C[i, NAMED]); rec[ids[i]]["mass"][k0] = int(C[i, ix["Mass"]])
    K = k0 + 1
    keys = sorted(rec)
    pos = {i: a for a, i in enumerate(keys)}
    Tarr = np.full((len(keys), K), -1, np.int16); Marr = np.zeros((len(keys), K), np.int16)
    for a, i in enumerate(keys):
        for kk, v in rec[i]["T"].items():
            Tarr[a, kk] = min(v, 32767)
        for kk, v in rec[i]["mass"].items():
            Marr[a, kk] = v
    Tarr[0, 0], Marr[0, 0] = founders[j, NAMED], founders[j, ix["Mass"]]
    rule = ("a cell with free toxin >= %d when the drug came, at least one cell alive when it was washed away, "
            "<= %d cells at the dose" % (PICK_T, MAXCELLS)) if MODE == "family" else (
            "a cell with free toxin >= %d for >= %g min in a row, <= %d cells" % (PICK_T, PICK_STEPS, MAXCELLS))
    tgrid = np.concatenate([np.arange(k_after + 1) * STEP, k_after * STEP + DT * np.arange(1, K - k_after)]) if K > k_after else np.arange(K) * STEP
    np.savez(out_path, tgrid=tgrid,
             parent=np.array([pos.get(rec[i]["parent"], -1) for i in keys]),
             born=np.array([rec[i]["born"] for i in keys]),
             end=np.array([rec[i]["end"] if rec[i]["end"] is not None else tgrid[-1] for i in keys]),
             fate=np.array([rec[i]["fate"] for i in keys]), T=Tarr, mass=Marr,
             dose=np.array([PRE_H * 3600, (PRE_H + DOSE_H) * 3600]) if MODE == "family" else np.zeros(0),
             kmax=np.array(KMAX if MODE == "family" else 0.0), seed=np.array(SEED),
             picked=np.array("family %d of batch %d: the first of %d searched that met the rule (%s); %d batches of "
                             "%d were skipped because a cell in them passed our free-toxin ceiling of %d"
                             % (j, b, st["hit"]["searched"], rule, st.get("skipped", 0), B, TM)),
             how=np.array("family.py %s; founders drawn from culture.py r0 snap0 (balanced growth); public "
                          "ezgillespz growth engine, 60 s steps (%g s after the wash); births at the middle, deaths at the end of their step"
                          % (MODE, DT)))
    print("wrote", out_path, "cells", len(keys), "steps", K, "| alive at the end",
          int((np.array([rec[i]["fate"] for i in keys]) == 0).sum()))


if __name__ == "__main__":
    main()
