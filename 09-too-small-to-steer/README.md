# Too small to steer

E. coli is too small to tell which way the food is, and it can't turn toward it. It still finds food, by tumbling less while things get better.
This is the code behind the blog post [Too small to steer](https://rpdanko.github.io/blog/too-small-to-steer/).

![How soon a simulated cell will tumble, after food comes at time 0 and stays: it drops several hundred times at once, then climbs back over about a minute. Faint lines are 60 single cells, the bright line the average of 2,000.](comeback_wide.png)

The swimming cells need **ezgillespz 0.2.3 or later** (`ezgillespz.moving`): if you installed it for an earlier day, run `git pull` in its folder and install it again.

| File | What it does | Needs |
|---|---|---|
| `model.py` | lets 200 cells loose in a slope of food, and 200 in food that is the same everywhere, and measures how fast they drift | [ezgillespz](../README.md#run-them) |
| `chemo.py` | the four rules and their constants (each marked measured or chosen), the food, and `swim()`, which runs the cells in `ezgillespz.moving` | [ezgillespz](../README.md#run-them) |
| `runs.py`, `runstats.py` | the post's runs: the slope, the spot of food, the memory, and how long runs last | [ezgillespz](../README.md#run-them) |
| `check_swim.py` | the swimmers against the exact law of the same model while the food changes along the way, with a planted mistake it must catch (printout: `check_swim.txt`) | [ezgillespz](../README.md#run-them), scipy |
| `pathway.py` | the same rules for a cell held still, as a reaction network | [ezgillespz](../README.md#run-them) |
| `step.py`, `pulse.py` | cells held still that get food for good, or for one second | [ezgillespz](../README.md#run-them), scipy |
| `exact.py`, `percell.py` | the exact law of one cell at rest, and each cell's own tumbling from its enzyme numbers (`percell.py` reads what `runs.py slope` saves) | scipy |
| `numbers.json` | every number in the post, with the script and seed that made it | |
| `live/demo.html` | the six swimmers you can lure in your browser, with `swim.js` and `swim.css` | a browser, nothing else |
| `live/test_swim.js` | checks the live swimmers against exact laws and `numbers.json`, with planted mistakes it must catch | Node.js |

```
python model.py
```

It takes a few seconds and prints the drift: about 7.8 micrometers a second up the slope, and none without one. Every tag and every tumble is simulated
singly and exactly in ezgillespz. It runs on the CPU, or on an NVIDIA GPU with `--device gpu`.

## Change one thing

In `model.py`, `MEMORY` is how long the tags take to catch up with a change in food. Guess before you run it: if the memory is ten times shorter, do the cells still climb?

```python
MEMORY = 10.0        # seconds the tags take to catch up with a change in food: try 1, then 100
```

## What to keep in mind

- The memory (10 seconds), the speed, the length of runs and tumbles at rest, the cap on the motor and the uniform new direction are our choices. The receptor teams and the binding constants are published fits.
- The enzyme numbers are averages over a culture of one strain. We spread them from cell to cell only as chance alone would; real cells may vary more.
- Our cells swim dead straight between tumbles. Water turns real ones, so a long memory helps ours climb more than it may help them.
- The signal of a real cell wanders far more at rest than ours does: about 40% against about 2%.

## Sources

- T. S. Shimizu, Y. Tu and H. C. Berg. A modular gradient-sensing network for chemotaxis in Escherichia coli revealed by responses to time-varying stimuli. Molecular Systems Biology 6, 382 (2010).
- M. Li and G. L. Hazelbauer. Cellular stoichiometry of the components of the chemotaxis signaling complex. Journal of Bacteriology 186, 3687-3694 (2004).
- P. Cluzel, M. Surette and S. Leibler. An ultrasensitive bacterial motor revealed by monitoring signaling proteins in single cells. Science 287, 1652-1655 (2000).
- H. Park and colleagues. Interdependence of behavioural variability and response to small stimuli in bacteria. Nature 468, 819-823 (2010).
- J. Saragosti, P. Silberzan and A. Buguin. Modeling E. coli tumbles by rotational diffusion. Implications for chemotaxis. PLoS ONE 7, e35412 (2012).
- J. E. Segall, S. M. Block and H. C. Berg. Temporal comparisons in bacterial chemotaxis. PNAS 83, 8987-8991 (1986).

The blog post lists the others.

## License

The files in this folder are under the MIT license (see [`LICENSE`](../LICENSE)).

This does not cover ezgillespz, which is not included here and which the scripts need to run. Its University of
Pittsburgh license allows non-commercial research and teaching at not-for-profit educational institutions; for anything else, ask
the University. To cite it:

Danko R, Kutuva A, Faeder JR. ezgillespz: exact stochastic simulation of BioNetGen models on GPUs and CPUs.
https://github.com/rpdanko/ezgillespz ©2026, University of Pittsburgh.

The code and text were made with the help of Claude, an AI model by Anthropic.
