"""Which signals cause the false alarms on healthy test-group runs?

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: A quick diagnostic check for the simulator itself. When a simple threshold rule
  (`SimpleDetector`) checks healthy `train`, `val`, and `test` runs, this script prints out
  which of the 6 primary sensors (`SourceRFLoadPower`, `Gas5Flow`, `Gas4Flow`, `Pressure`,
  `Heater2Temp`, `Heater4Temp`) triggers false alarms across different recording days.
  Seeing ~20% raw threshold false alarms on unseen days is WHY we needed our smarter
  `ProcessCorrelationAgent` (XGBoost + HealthyBaseline), which cuts plain-healthy false
  alarms down to 0.81%!

Usage: python diagnose.py <folder with the .nc files>
"""
import sys
import numpy as np
from normal_run_generator import load_real, CHANNELS
from inject_faults import SimpleDetector, per_cycle
from split_dataset import split_runs, GroupGenerator

runs, heat = load_real(sys.argv[1])
groups = split_runs(runs)
gens = {g: GroupGenerator(runs, heat, k, groups["train"]) for g, k in groups.items()}
det = SimpleDetector(gens["train"])

def scores(gen):                      # worst deviation per wafer and signal
    a = np.stack([per_cycle(gen.generate(i)) for i in range(40000, 40600)])
    return np.abs((a - det.mu) / det.sd).max(1)

val = scores(gens["val"])
det.limit = np.quantile(val, 0.998, axis=0)
print("share of healthy wafers flagged, by signal")
print(f"{'signal':20}{'train':>8}{'val':>8}{'test':>8}")
res = {g: (scores(gens[g]) > det.limit).mean(0) for g in gens}
for j, c in enumerate(CHANNELS[:6]):
    print(f"{c:20}" + "".join(f"{res[g][j]:8.1%}" for g in ("train", "val", "test")))
for g, k in groups.items():
    days = sorted({x.split("_Wafer")[0].replace("Day_", "") for x in k})
    print(g, len(k), "runs from", len(days), "days")
