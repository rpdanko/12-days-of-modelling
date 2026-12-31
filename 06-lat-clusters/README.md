# Simulating LAT clusters around a single T cell receptor

When a single T cell receptor (TCR) binds its target, it can set off a cluster of the adaptor protein LAT, which passes the signal on.
Whether a given receptor succeeds is partly a matter of chance. This is a rule-based model of that step, simulated exactly on a lattice
with ezgillespz. For day 6 this page is the post as well as the code.

[![Four snapshots of one simulation, centered on the T cell receptor, at 5, 15, 30 and 60 seconds. The largest cluster of phosphorylated LAT, in orange, holds 10, 11, 18 and 72 molecules.](lat_clusters.png)](lat_clusters.mp4?raw=true)

**[Download the film](lat_clusters.mp4?raw=true)** (22 seconds, 5 MB, with music). It shows one simulated minute around a TCR (cyan), which drifts across the
membrane. LAT is slate blue. Phosphorylated LAT is orange, and paler the larger its cluster. The plot follows the largest cluster in this
run and 15 others. Four of the 16 reached 50 LAT within the minute, and the run shown is the one of those four whose peak size was closest
to their median.

## The model

The model has 750 LAT molecules on a lattice of 30 nm sites. The TCR phosphorylates LAT close to it, and phosphorylated LATs that touch can
bond, with up to four bonds each. LAT without bonds is quickly dephosphorylated, so most small clusters fall apart, but some grow. Every
hop and every reaction is its own event, at its own random time, so there is no time step to choose.

It builds on the model of White et al. (2025), who proposed that the delay before a cluster forms helps T cells tell foreign peptides from
self. We fitted ours to their results for wild-type LAT only, so the mutants are predictions:

| LAT | Receptors that set off a cluster of 50 or more LAT within two minutes | Runs | Median delay |
|---|---|---|---|
| Wild type | 42.5% | 320 | 35 s |
| G131D, whose key site Y132 is phosphorylated faster | 69% | 224 | 13 s |
| Y132F, which lacks that site | none | 96 | |

This is the same order as in White et al.'s model, although the match is not complete (see below).

The lab's first model of LAT aggregation (Nag et al., 2009) treated the membrane as well mixed and predicted that LAT with three binding
sites could form a gel. The new model gives every molecule a place on the membrane. For now the proteins that link LATs together (Grb2, SOS1
and PLCγ1) are implicit, as in White et al.'s model. Because ours is a set of rules, they can be added as molecules with their own binding
sites.

## Run it

| File | What it does | Needs |
|---|---|---|
| `lat.bngl` | the model: 89 rules in the BioNetGen language, with comments | |
| `model.py` | runs eight receptors for two minutes each and prints how their largest clusters grow and shrink | [ezgillespz](../README.md#run-them) |
| `runs.py` | all 640 runs behind the table; writes `numbers.json` | [ezgillespz](../README.md#run-them) |

```
python model.py
```

`model.py` takes about a minute and `runs.py` about half an hour. Tested on the CPU with ezgillespz 0.2.2.

## Change one thing

In `model.py`, `MUTANT` picks the LAT. The mutants differ from wild type in a single rule, the phosphorylation of Y132. Guess before you run
it: how many of the eight receptors will set off a large cluster if Y132 is phosphorylated about three times faster?

```python
MUTANT = "WT"        # try "G131D" (Y132 is phosphorylated faster), then "Y132F" (no Y132 at all)
```

## What to keep in mind

- Wild type clusters too often: 42.5% of receptors, against 27% in White et al.
- Clusters stay smaller than in White et al.'s model, and the delay varies less from one receptor to the next. Part of the difference is a
  feedback that ours leaves out: in their model, a growing cluster captures new LAT faster.
- Their model also matches the measured wild-type delays (McAffee et al., 2022) better than ours, which forms almost no clusters in the
  first 13 seconds.
- Five numbers were fitted: how fast separate clusters join, how fast LATs within one cluster bond, how fast a docked LAT is phosphorylated, and
  two that set how bonds protect LAT from dephosphorylation. The fit was to the cluster sizes and delays in our own re-run of White et
  al.'s model, not to measurements. How LAT docks on the receptor was chosen by us.
- The lattice engine is an experimental part of ezgillespz, so the way it is called may change.

## Sources

- W. L. White, H. K. Yirdaw, A. J. Ben-Sasson, J. T. Groves, D. Baker and H. Y. Kueh. Proofreading and single-molecule sensitivity in T cell receptor signaling by condensate nucleation. PNAS 122(22) (2025). https://doi.org/10.1073/pnas.2422787122
- D. B. McAffee and colleagues. Discrete LAT condensates encode antigen information from single pMHC:TCR binding events. Nature Communications 13 (2022). https://doi.org/10.1038/s41467-022-35093-9. The measured delays.
- W.-L. Lo and colleagues. Slow phosphorylation of a tyrosine residue in LAT optimizes T cell ligand discrimination. Nature Immunology 20, 1481-1493 (2019). https://doi.org/10.1038/s41590-019-0502-2. G131D.
- A. Nag, M. I. Monine, J. R. Faeder and B. Goldstein. Aggregation of membrane proteins by cytosolic cross-linkers: theory and simulation of the LAT-Grb2-SOS1 system. Biophysical Journal 96, 2604-2623 (2009). https://doi.org/10.1016/j.bpj.2009.01.019

## Credits and license

The model is by Jim Faeder. The lattice engine is by Robin Danko.

The music in `lat_clusters.mp4` is an excerpt from "Effervescence" by [Scott Buckley](https://www.scottbuckley.com.au), released under
[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/). Everything else in this folder is under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which `model.py` and `runs.py` need to run. Its University of Pittsburgh
license allows non-commercial research and teaching at not-for-profit educational institutions; for anything else, ask the University. To
cite it:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
