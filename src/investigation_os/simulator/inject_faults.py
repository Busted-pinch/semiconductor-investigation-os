"""Step 3: inject the approved faults into healthy runs, with matched control runs.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: To test if our Process Correlation Agent can truly find WHICH machine sensor broke
  and WHEN it broke, we need wafers where we know the 100% exact ground-truth cause.
- How it works: Takes a healthy 10-minute run from `normal_run_generator.py`, keeps an untouched
  copy (`control`) for verification, and injects real physics-based machine faults for the
  5 plasma-etch defect classes (`Center`, `Edge-Ring`, `Edge-Loc`, `Loc`, `Random`) at 4
  difficulty levels (`hard` = tiny change, `small`, `medium`, `large` = big obvious change).
- Why `NON_ETCH` (`Donut`, `Near-full`, `Scratch`) gets NO sensor change: In real factories,
  those 3 defects happen outside plasma etching (for example, a robot arm scratching the wafer).
  Keeping their etch sensors completely normal teaches our AI NOT to blame the etch machine when
  the etch machine did nothing wrong!
- Why 20% of healthy (`None`) wafers get a `harmless_blip`: Real machines have tiny, brief
  1-cycle hiccups that do NOT ruin the wafer. Adding `harmless_blip` forces our AI to ignore
  harmless noise instead of crying wolf on every tiny wiggle.

Needs normal_run_generator.py in the same folder.
Usage: python inject_faults.py <folder with the two BOSCH .nc files>
Data: Sayyed et al., BOSCH plasma-etching dataset, CC BY 4.0 (derived, modified).
"""
import sys, os
import numpy as np
from normal_run_generator import NormalRunGenerator, load_real, CHANNELS, HZ

C = {c: i for i, c in enumerate(CHANNELS)}
TEMPS = [C["Heater2Temp"], C["Heater4Temp"]]
SIZES = ("hard", "small", "medium", "large")
RF_PCT = dict(zip(SIZES, (0.0025, 0.005, 0.015, 0.04)))
FLOW_PCT = dict(zip(SIZES, (0.0025, 0.005, 0.02, 0.05)))
PRESSURE_PCT = dict(zip(SIZES, (0.0125, 0.05, 0.10, 0.20)))
RANDOM_PCT = dict(zip(SIZES, (0.0025, 0.05, 0.10, 0.20)))
TEMP_UNITS = dict(zip(SIZES, (0.2, 1.5, 3.0, 5.0)))
ETCH = ("Center", "Edge-Loc", "Edge-Ring", "Loc", "Random")
NON_ETCH = ("Donut", "Near-full", "Scratch")          # sensors stay normal
RUN_S = 600

def window(start, end, ramp=False, bump=False):
    """0..1 shape of a fault over the 3000 samples.

    STUDY GUIDE — THE 3 FAULT SHAPES:
    - `ramp=True` ("drift"): starts at 0 at `start` seconds and climbs steadily in a straight
      line up to 1 at `end` seconds (gradual wear or slow overheating).
    - `bump=True` ("smooth bump"): rises smoothly from 0 up to 1 in the middle and smoothly
      returns back down to 0 at `end` seconds (temporary temperature disturbance).
    - Default (`ramp=False, bump=False` -> "step" or "spike"): jumps straight to 1 between
      `start` and `end` seconds (sudden shift if it stays to 600s; brief spike if short).
    """
    w = np.zeros(RUN_S * HZ)
    a, b = int(start * HZ), int(end * HZ)
    if ramp:
        w[a:b] = np.linspace(0, 1, b - a)
    elif bump:
        w[a:b] = np.sin(np.linspace(0, np.pi, b - a))
    else:
        w[a:b] = 1
    return w

def make_wafer(gen, seed, defect="None", size="medium", blip_size="hard"):
    """Return (sensor run, control run, labels). Control = same run, no fault."""
    control = gen.generate(seed)
    run = control.copy()
    rng = np.random.default_rng([seed, 1])
    sign = rng.choice([-1, 1])
    lab = dict(seed=seed, defect=defect, parameter=[], fault_type="none",
               start_s=None, size="none", harmless_blip=False)
    gas = C[rng.choice(["Gas5Flow", "Gas4Flow"])]

    def scale(ch, pct, w, s=sign):
        run[:, ch] *= 1 + s * pct * w

    if defect == "Center":
        kind = str(rng.choice(["step", "drift"]))
        start = rng.uniform(60, 450 if kind == "step" else 300)
        w = window(start, RUN_S, ramp=kind == "drift")
        if rng.random() < 0.5:
            scale(C["SourceRFLoadPower"], RF_PCT[size], w)
            # our rule: reflected power moves by the same fraction
            scale(C["SourceRFReflectedPower"], RF_PCT[size], w)
            param = "rf_power"
        else:
            scale(gas, FLOW_PCT[size], w)
            param = "gas_flow"
        lab.update(parameter=[param], fault_type=kind, start_s=start)
    elif defect == "Edge-Ring":
        start = rng.uniform(60, 300)
        run[:, TEMPS] += sign * TEMP_UNITS[size] * window(start, RUN_S, ramp=True)[:, None]
        lab.update(parameter=["temperature"], fault_type="drift", start_s=start)
    elif defect == "Edge-Loc":
        start = rng.uniform(60, 500)
        w = window(start, start + rng.uniform(30, 90), bump=True)
        run[:, TEMPS] += sign * TEMP_UNITS[size] * w[:, None]
        lab.update(parameter=["temperature"], fault_type="spike", start_s=start)
    elif defect == "Loc":
        kind = str(rng.choice(["step", "spike"]))
        start = rng.uniform(60, 450)
        end = RUN_S if kind == "step" else start + rng.uniform(6, 30)
        scale(C["Pressure"], PRESSURE_PCT[size], window(start, end))
        lab.update(parameter=["pressure"], fault_type=kind, start_s=start)
    elif defect == "Random":
        starts = np.sort(rng.uniform(60, 570, rng.integers(3, 9)))
        for t in starts:
            w = window(t, t + rng.uniform(6, 12))
            s = rng.choice([-1, 1])
            scale(C["Pressure"], RANDOM_PCT[size], w, s)
            scale(gas, RANDOM_PCT[size], w, s)
        lab.update(parameter=["pressure", "gas_flow"], fault_type="spike",
                   start_s=float(starts[0]))
    elif defect == "None" and rng.random() < 0.2:
        ch = rng.choice(["SourceRFLoadPower", "Pressure", "Gas5Flow"])
        small = {"SourceRFLoadPower": RF_PCT, "Pressure": PRESSURE_PCT,
                 "Gas5Flow": FLOW_PCT}[ch][blip_size]
        t = rng.uniform(60, 570)
        scale(C[ch], small / 2, window(t, t + rng.uniform(6, 12)))
        lab["harmless_blip"] = True
    # keep the sensor's 0.1 resolution, or a model could spot faults by the decimals
    run[:, TEMPS] = np.round(run[:, TEMPS], 1)
    control[:, TEMPS] = np.round(control[:, TEMPS], 1)
    if defect in ETCH:
        lab["size"] = size
    return run, control, lab

# ---------- checks ----------
def per_cycle(run):
    cyc = run.reshape(100, 30, -1)
    m = cyc.mean(axis=1)
    for name in ("Gas5Flow", "Gas4Flow"):          # gases pulse: read the "on" level
        m[:, C[name]] = np.quantile(cyc[:, :, C[name]], 0.9, axis=1)
    m[:, TEMPS] -= m[:10, TEMPS].mean(axis=0)     # temperature: change from start
    return m[:, :6]                               # the six main signals

class SimpleDetector:
    """Flags a run if any main signal leaves the range healthy runs stay in."""
    def __init__(self, gen):
        a = np.stack([per_cycle(gen.generate(i)) for i in range(10000, 10600)])
        self.mu = a.mean(0)
        floor = 0.0005 * np.abs(self.mu)
        floor[:, 4:] = 0.05
        self.sd = np.maximum(a.std(0), floor) + 1e-9
        b = np.stack([per_cycle(gen.generate(i)) for i in range(20000, 20600)])
        self.limit = np.quantile(np.abs((b - self.mu) / self.sd).max(1), 0.998, axis=0)

    def flags(self, run):
        return bool((np.abs((per_cycle(run) - self.mu) / self.sd).max(0) > self.limit).any())

def plot(gen, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = {"SourceRFLoadPower": "Center", "Gas5Flow": "Center", "Heater2Temp": "Edge-Ring"}
    cases = []
    for defect in ETCH:
        for seed in range(500):
            run, ctl, lab = make_wafer(gen, seed, defect, "large")
            names = {"rf_power": ["SourceRFLoadPower"], "temperature": ["Heater2Temp"],
                     "pressure": ["Pressure"], "gas_flow": ["Gas5Flow", "Gas4Flow"]}
            changed = [n for p in lab["parameter"] for n in names[p]
                       if not np.allclose(run[:, C[n]], ctl[:, C[n]])]
            seen = [c[0] for c in cases]
            tag = defect + (" " + lab["parameter"][0] if defect == "Center" else "")
            if tag not in seen:
                cases.append((tag, changed, run, ctl, lab))
            if defect != "Center" or len([c for c in cases if c[0].startswith("Center")]) == 2:
                break
    panels = [(t, n, r, c, l) for t, ch, r, c, l in cases for n in ch]
    fig, ax = plt.subplots(len(panels), 1, figsize=(10, 2.4 * len(panels)), sharex=True)
    x = np.arange(100) * 6
    for a, (tag, n, r, c, l) in zip(ax, panels):
        a.plot(x, c[:, C[n]].reshape(100, 30).mean(1), label="control (healthy)", lw=2.5, alpha=.5)
        a.plot(x, r[:, C[n]].reshape(100, 30).mean(1), label="faulty", lw=1.2)
        a.axvline(l["start_s"], color="grey", ls=":")
        a.set_title(f"{tag}: {n}, large {l['fault_type']}")
        a.ticklabel_format(useOffset=False, axis="y")
    ax[0].legend(); ax[-1].set_xlabel("seconds (one point per 6 s cycle)")
    fig.tight_layout(); fig.savefig(out, dpi=100)

if __name__ == "__main__":
    gen = NormalRunGenerator(*load_real(sys.argv[1]))
    det = SimpleDetector(gen)
    N = 300
    print(f"{'defect':12}" + "".join(f"{s:>9}" for s in SIZES))
    for d in ETCH:
        row = [np.mean([det.flags(make_wafer(gen, i, d, s)[0]) for i in range(N)]) for s in SIZES]
        print(f"{d:12}" + "".join(f"{v:9.0%}" for v in row))
    healthy = [make_wafer(gen, i) for i in range(30000, 31500)]
    for blip in (False, True):
        v = [det.flags(r) for r, _, l in healthy if l["harmless_blip"] == blip]
        print("false alarms,", "with blip" if blip else "plain healthy", f"{np.mean(v):.1%}")
    plot(gen, os.path.join(os.path.dirname(os.path.abspath(__file__)), "healthy_vs_faulty.png"))