"""Step 6: leak-free train / val / test sets, then re-test the range check.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT PREVENTS CHEATING ("DATA LEAKAGE"):
- Motive: If we used the exact same real BOSCH wafer runs to generate both our training wafers
  and our test wafers, the AI could memorize background heater curves from training and get
  artificially high test scores ("data leakage").
- How we prevent it: `split_runs` divides the real BOSCH wafer recordings FIRST into three
  completely separate buckets (60% `train`, 20% `val`, 20% `test`) with zero overlap.
- Builds 4 datasets saved in `src/investigation_os/synthetic/`:
  1. `train.npz` (2,500 wafers): used to teach the HealthyBaseline and XGBoost model.
  2. `val.npz` (600 wafers): used to compare models (Linear vs. XGBoost) and tune settings.
  3. `test_balanced.npz` (800 wafers, 80 per defect + 160 healthy): tests every defect & size evenly.
  4. `test_realistic.npz` (1,500 wafers, only 6.6% faulty / 93.4% healthy): tests how the AI
     behaves on a real factory floor where most wafers are healthy.

Each real BOSCH run belongs to one group only, so heater traces, drift and noise
are never shared between train, val and test. The healthy template comes from train.
Usage: python split_dataset.py <folder with the .nc files> [check]
"""
import sys
import numpy as np
from normal_run_generator import NormalRunGenerator, load_real, HEATERS
from inject_faults import make_wafer, SimpleDetector, SIZES, ETCH, NON_ETCH
from make_dataset import build, save

def split_runs(keys, seed=1):
    keys = sorted(keys)
    np.random.default_rng(seed).shuffle(keys)
    a, b = int(0.6 * len(keys)), int(0.8 * len(keys))
    return dict(train=keys[:a], val=keys[a:b], test=keys[b:])

class GroupGenerator(NormalRunGenerator):
    """Draws only from the given runs; the template always comes from train."""
    def __init__(self, runs, heat, keys, train_keys):
        self.template = np.median(np.stack([runs[k] for k in train_keys]), axis=0)
        dev = np.stack([runs[k] for k in keys]) - self.template
        self.trend = np.median(dev, axis=2)
        self.noise = dev - self.trend[:, :, None, :]
        self.heat = [heat[k] for k in keys]

def plan(per_class, none):
    """per_class wafers for each of the 8 defects (etch sizes equal), plus None."""
    p = [(d, SIZES[i % 4]) for d in ETCH for i in range(per_class)]
    p += [(d, "medium") for d in NON_ETCH for _ in range(per_class)]
    p += [("None", "medium")] * none
    return [p[i] for i in np.random.default_rng(0).permutation(len(p))]

def realistic_plan(total=1500, fault_rate=0.066):
    faulty = round(total * fault_rate)
    classes = ETCH + NON_ETCH
    p = [(classes[i % 8], SIZES[(i // 8) % 4]) for i in range(faulty)]
    p += [("None", "medium")] * (total - faulty)
    return [p[i] for i in np.random.default_rng(0).permutation(len(p))]

#        name: (run group, plan, first seed, id prefix)
SETS = dict(train=("train", plan(240, 580), 200000, "TR"),
            val=("val", plan(60, 120), 300000, "VA"),
            test_realistic=("test", realistic_plan(), 400000, "TE"),
            test_balanced=("test", plan(80, 160), 500000, "TB"))

def retest(gens, n=300, n_healthy=1500):
    det = SimpleDetector(gens["train"])          # range and limit from train only
    gen = gens["test"]
    print(f"{'defect':12}" + "".join(f"{s:>9}" for s in SIZES))
    for d in ETCH:
        row = [np.mean([det.flags(make_wafer(gen, i, d, s)[0]) for i in range(n)]) for s in SIZES]
        print(f"{d:12}" + "".join(f"{v:9.0%}" for v in row))
    healthy = [make_wafer(gen, i) for i in range(30000, 30000 + n_healthy)]
    for blip in (False, True):
        v = [det.flags(r) for r, _, l in healthy if l["harmless_blip"] == blip]
        print("false alarms,", "with blip" if blip else "plain healthy", f"{np.mean(v):.1%}")

if __name__ == "__main__":
    runs, heat = load_real(sys.argv[1])
    groups = split_runs(runs)
    assert not (set(groups["train"]) & set(groups["val"]) | set(groups["train"]) & set(groups["test"])
                | set(groups["val"]) & set(groups["test"]))
    gens = {g: GroupGenerator(runs, heat, k, groups["train"]) for g, k in groups.items()}
    print("real runs per group:", {g: len(k) for g, k in groups.items()})
    retest(gens)
    if "check" in sys.argv[2:]:              # re-test only, leave saved files alone
        sys.exit()
    for name, (group, p, first, prefix) in SETS.items():
        out = build(gens[group], first, p, prefix)
        save(name, *out)
        bad = sum(r["defect"] != "None" for r in out[-1])
        print(f"saved {name}: {len(p)} wafers, {bad / len(p):.1%} faulty")