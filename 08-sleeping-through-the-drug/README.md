# Sleeping through the drug

Give a culture of bacteria an antibiotic that kills growing cells, and a few survive without being resistant: they were asleep. This is the
code behind the blog post [Sleeping through the drug](https://rpdanko.github.io/blog/sleeping-through-the-drug/).

![The first 100 of 20,000 simulated colonies, each grown from one cell and given the same drug for three hours. 67 of these 100 were cleared; the exact chance is 64 in 100.](fates_wide.png)

| File | What it does | Needs |
|---|---|---|
| `model.py` | grows colonies from one cell with a simple stand-in (cells grow, fall asleep, wake, and the drug kills growing cells), doses them and counts the cleared ones | [ezgillespz](../README.md#run-them) |
| `chance.py` | the chance that a colony is cleared, exactly and by counting colonies, with the averaged equation beside it | [ezgillespz](../README.md#run-them), scipy |
| `check_chance.py` | the exact chance against counted colonies on fresh seeds (printout: `check_chance.txt`) | [ezgillespz](../README.md#run-them), scipy |
| `gelens.py` | the toxin-antitoxin cell of Gelens et al. (2013), as a reaction network for ezgillespz's growth engine | [ezgillespz](../README.md#run-them) |
| `culture.py` | a growing culture of toxin cells: the share asleep, the drug, the bent killing curve, waking after the wash | [ezgillespz](../README.md#run-them) |
| `lineage.py` | single lines of descent: how long a sleep lasts | [ezgillespz](../README.md#run-them) |
| `family.py` | how the family in the films was found (the first of 3,516 with a survivor) | [ezgillespz](../README.md#run-them) |
| `wake_shape.py` | do the survivors wake at a steady rate? (printout: `wake_shape.txt`) | scipy |
| `numbers.json` | every number in the post, with the script and seed that made it | |
| `live/demo.html` | the colony you can dose and wash in your browser, with `colony.js` and `colony.css` | a browser, nothing else |
| `live/test_colony.js` | checks the live colony against exact chances and `numbers.json`, with planted mistakes it must catch | Node.js |

`check_exact.txt` is the printout of our check of `gelens.py` against an exact calculation of the same model (three starting states, and a
deliberately wrong copy that the check rejects). The script behind it reads a reference we have not published, so only its printout is here.

```
python model.py
```

It takes a few seconds and prints how many of 2,000 colonies were cleared: about 64 in 100, the exact chance. Tested on the CPU with the public ezgillespz.

## Change one thing

In `model.py`, `ASLEEP` is how often a growing cell falls asleep. Guess before you run it: if cells fall asleep more often, how many colonies get through?

```python
ASLEEP = 6.57e-5     # how often a growing cell falls asleep, per hour: try 1e-4, then 1e-3
```

## What to keep in mind

- The toxin-antitoxin rates are the estimates of Gelens et al. (2013), not measurements on persisters. How the drug kills (at 5 times the cell's growth rate) and the lowest growth rate are our choices.
- In the stand-in, how often a cell falls asleep is chosen to give as many sleepers as the toxin cells; how often it wakes is measured (Windels et al. 2019).
- Our cells fall asleep only by chance while they grow. Most persisters studied so far were made by a stress before the drug, such as hunger.
- The live colony's cells fall asleep far more often than in `model.py`, so that a small dish shows some sleepers.

## Sources

- L. Gelens, L. Hill, A. Vandervelde, J. Danckaert and R. Loris. A general model for toxin-antitoxin module dynamics can explain persister cell formation in E. coli. PLoS Computational Biology 9, e1003190 (2013).
- E. M. Windels and colleagues. Enrichment of persisters enabled by a beta-lactam-induced filamentation method reveals their stochastic single-cell awakening. Communications Biology 2, 426 (2019).
- A. J. Lee and colleagues. Robust, linear correlations between growth rates and beta-lactam-mediated lysis rates. PNAS 115, 4069-4074 (2018).
- N. Q. Balaban and colleagues. Definitions and guidelines for research on antibiotic persistence. Nature Reviews Microbiology 17, 441-448 (2019).

The blog post lists the others.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which the scripts need to run. Its University of
Pittsburgh license allows non-commercial research and teaching at not-for-profit educational institutions; for anything else, ask
the University. To cite it:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
