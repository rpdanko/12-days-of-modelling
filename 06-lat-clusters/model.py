"""LAT clusters around one T cell receptor, on a lattice.   Needs ezgillespz.   python model.py"""
import os, re, tempfile
import xml.etree.ElementTree as ET
import numpy as np
from ezgillespz.nf import bngl_reader, gstore_lattice

MUTANT = "WT"        # try "G131D" (Y132 is phosphorylated faster), then "Y132F" (no Y132 at all)
RUNS = 8             # receptors, each on its own piece of membrane
SECONDS = 120

SIDE, SITE = 50, 0.03                       # the membrane is 50 x 50 sites of 0.03 micrometers, with one molecule per site
SPEED = {"LAT": 0.043125, "T": 0.0043}      # how fast LAT and the receptor drift, um^2 per second
HERE = os.path.dirname(os.path.abspath(__file__))


def rules(mutant):
    """The rules in lat.bngl. The mutants differ in one of them, the phosphorylation of Y132."""
    text = open(os.path.join(HERE, "lat.bngl")).read()
    line = re.search(r"  phos132: .* (\S+)\n", text)
    if mutant == "G131D":
        text = text.replace(line[0], line[0].replace(line[1], "399.668"))
    elif mutant == "Y132F":
        text = text.replace(line[0], "")
    elif mutant != "WT":
        raise ValueError("MUTANT is WT, G131D or Y132F, not %r" % mutant)
    return text


def lattice(mutant):
    with tempfile.TemporaryDirectory() as folder:
        xml = os.path.join(folder, "lat.xml")
        ET.ElementTree(bngl_reader.xml_tree(rules(mutant))).write(xml)
        return gstore_lattice.LatticeModel(xml, shape=(SIDE, SIDE), h=SITE, D=SPEED, one_bond_per_pair=True,
                                           x0={"T(d,d,d,d,s~on)": [(SIDE // 2, SIDE // 2)]})      # the receptor starts in the middle


def simulate(mutant, runs, seconds, seed):
    """The number of LAT in the largest cluster of each run, once per second."""
    model = lattice(mutant)
    sim = gstore_lattice.Engine(model, n=runs, seed=seed)
    lat = model.gm.mtype == model.gm.ti["LAT"]
    largest = np.zeros((runs, seconds), int)
    for t in range(seconds):
        sim.run(1.0)
        largest[:, t] = [np.bincount(sim.labels(r)[lat]).max() for r in range(runs)]
    assert not np.any(sim.flags())          # the engine raises a flag if anything went wrong
    return largest


if __name__ == "__main__":
    largest = simulate(MUTANT, RUNS, SECONDS, seed=6)
    print("%s: LAT in the largest cluster, every 10 seconds" % MUTANT)
    print("seconds" + "".join("%5d" % t for t in range(10, SECONDS + 1, 10)))
    for r in range(RUNS):
        print("run %d  " % (r + 1) + "".join("%5d" % n for n in largest[r, 9::10]) + ("   reached 50" if largest[r].max() >= 50 else ""))
    print("%d of %d receptors set off a cluster of 50 or more LAT" % ((largest.max(1) >= 50).sum(), RUNS))
