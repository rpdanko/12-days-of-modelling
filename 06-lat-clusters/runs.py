"""All the runs behind the numbers in the README.   Needs ezgillespz.   python runs.py   -> numbers.json"""
import json, time
import numpy as np
from model import simulate

BATCHES = {"WT": (8, 40, 720000), "G131D": (7, 32, 721000), "Y132F": (2, 48, 722000)}     # batches, runs in each, first seed

numbers = {}
for mutant, (batches, runs, seed) in BATCHES.items():
    t0 = time.time()
    largest = np.vstack([simulate(mutant, runs, 120, seed + b) for b in range(batches)])
    hit = largest.max(1) >= 50
    n, k = len(hit), int(hit.sum())
    delay = (largest[hit] >= 50).argmax(1) + 1                                             # seconds until 50 LAT
    numbers[mutant] = dict(runs=n, reached_50=k, share=round(k / n, 3), error=round((k / n * (1 - k / n) / n) ** 0.5, 3),
                           reached_100=int((largest.max(1) >= 100).sum()),
                           delay_10_50_90=[float(q) for q in np.percentile(delay, [10, 50, 90])] if k else None)
    print(mutant, numbers[mutant], "%.0f s" % (time.time() - t0), flush=True)
json.dump(numbers, open("numbers.json", "w"), indent=1)
