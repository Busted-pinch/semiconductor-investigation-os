"""Step 5: 50-wafer sample = map + sensor run (with gaps) + control run + labels.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: Combines Steps 2, 3, and 4 into one complete dataset builder (`build` and `save`).
  For each wafer, it generates the faulty sensor run, adds realistic missing sensor gaps
  (`0.4%` random blanks + `2%` dead channels), generates the matching `64 x 64` wafer map,
  and checks `cause_hidden` (whether a dead offline sensor happened to be the exact sensor
  where the fault occurred, making the fault invisible in sensor logs!).
- Two separate files are saved per split:
  1. `<name>.npz`: compressed number arrays (`sensors`, `waferMap`, `wafer_id`, `channels`, etc.).
  2. `<name>_labels.csv`: the ground-truth answer sheet (`parameter`, `signals`, `fault_type`,
     `start_s`, `size`, `harmless_blip`, `dead_channels`, `cause_hidden`) kept strictly separate
     so our evaluation scripts can grade the AI AFTER predictions are finished.

Needs normal_run_generator.py, inject_faults.py and wafer_maps.py in the same folder.
Usage: python make_dataset.py <folder with the two BOSCH .nc files>
"""
import sys, csv, json
import numpy as np
from normal_run_generator import NormalRunGenerator, load_real, add_missing, CHANNELS
from inject_faults import make_wafer, SIZES, ETCH, NON_ETCH
from wafer_maps import make_map

# 5 etch classes x 4 sizes x 2 = 40, plus 3 x 2 non-etch, plus 4 None
PLAN = ([(d, s) for d in ETCH for s in SIZES for _ in range(2)]
        + [(d, "medium") for d in NON_ETCH for _ in range(2)]
        + [("None", "medium")] * 4)

def build(gen, first_seed=100000, plan=PLAN, prefix="W"):
    sensors, controls, maps, masks, rows = [], [], [], [], []
    for i, (defect, size) in enumerate(plan):
        seed = first_seed + i
        run, control, lab = make_wafer(gen, seed, defect, size)
        # which signals the fault really changed (found before gaps are added)
        changed = [c for j, c in enumerate(CHANNELS)
                   if defect in ETCH and not np.array_equal(run[:, j], control[:, j])]
        noisy = add_missing(run, [seed, 3])          # own random stream
        dead = [c for j, c in enumerate(CHANNELS) if np.isnan(noisy[:, j]).all()]
        wmap, mlab = make_map(seed, defect)
        sensors.append(noisy); controls.append(control); maps.append(wmap)
        masks.append(mlab.pop("mask"))
        rows.append(dict(
            wafer_id=f"{prefix}{i:04d}", seed=seed, defect=defect, location=mlab["location"],
            failureType=mlab["wm811k_label"],            # WM-811K field name and spelling
            location_coordinates="" if mlab["x1"] == "" else
                json.dumps([mlab[k] for k in ("x1", "y1", "x2", "y2")]),
            parameter=";".join(lab["parameter"]), signals=";".join(changed),
            fault_type=lab["fault_type"],
            start_s="" if lab["start_s"] is None else round(float(lab["start_s"]), 1),
            size=lab["size"], harmless_blip=lab["harmless_blip"],
            dead_channels=";".join(dead),
            cause_hidden=bool(set(changed) & set(dead))))
    return (np.stack(sensors).astype(np.float32), np.stack(controls).astype(np.float32),
            np.stack(maps), np.stack(masks), rows)

def save(name, sensors, controls, maps, masks, rows):
    np.savez_compressed(f"{name}.npz", sensors=sensors, controls=controls, waferMap=maps, masks=masks,
                        wafer_id=np.array([r["wafer_id"] for r in rows]),
                        failureType=np.array([r["failureType"] for r in rows]),
                        location_coordinates=np.array(      # NaN for None wafers
                            [json.loads(r["location_coordinates"] or "[NaN,NaN,NaN,NaN]")
                             for r in rows], dtype=np.float32),
                        channels=np.array(CHANNELS))
    with open(f"{name}_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    gen = NormalRunGenerator(*load_real(sys.argv[1]))
    sensors, controls, maps, masks, rows = build(gen)
    save("sample50", sensors, controls, maps, masks, rows)
    print("wafers:", len(rows))
    print("shapes:", sensors.shape, controls.shape, maps.shape)
    print(f"missing values: {np.isnan(sensors).mean():.2%}")
    print("wafers with a dead channel:", sum(bool(r["dead_channels"]) for r in rows))
    print("cause hidden by a dead channel:", sum(r["cause_hidden"] for r in rows))
    print("harmless blips:", sum(r["harmless_blip"] for r in rows))
    print("etch wafers with no changed signal:",
          sum(r["defect"] in ETCH and not r["signals"] for r in rows))
