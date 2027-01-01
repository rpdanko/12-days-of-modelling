"""Do the waking times after the wash look like a steady rate (exponential)? results.json toxin_population.wake_after_wash,
Kolmogorov-Smirnov against an exponential with the same mean, censored at the 48 h we watched. Seconds; -> wake_shape.txt"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy import stats
w = json.load(open(os.path.join(HERE, "numbers.json")))["toxin_population"]["wake_after_wash"]
t = np.array(sorted(w["times_h"])); n_cens = w["survivors"] - w["divided_within_wait"]
mean = t.mean()
ks = stats.kstest(t, "expon", args=(0, mean))
lines = ["waking after the wash: %d survivors, %d divided within 48 h, %d never did" % (w["survivors"], len(t), n_cens),
         "times (h): " + ", ".join("%.1f" % x for x in t),
         "mean %.1f h, median %.1f h, longest %.1f h; an exponential has median = 0.693 x mean = %.1f h" % (mean, np.median(t), t.max(), 0.693 * mean),
         "KS against an exponential of the same mean (the %d that divided): D %.3f, p %.3f" % (len(t), ks.statistic, ks.pvalue),
         "a steady rate would be 1 / mean = %.3f per hour (Windels measured 0.31-0.35 per hour in their set-up)" % (1 / mean)]
open(os.path.join(HERE, "wake_shape.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
