"""Step 2: generate healthy etch runs using BOSCH process data as the template.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: Public semiconductor datasets give us EITHER wafer defect pictures (WM-811K) OR
  machine sensor recordings (BOSCH, SECOM), never both together for the same wafer. To train
  and test our multi-agent system, we first need thousands of realistic HEALTHY 10-minute
  plasma-etch machine recordings before adding known faults in `inject_faults.py`.
- How we keep it realistic: Instead of inventing fake sine waves from scratch, we read real
  sensor recordings from a real BOSCH plasma-etching machine (`data/BOSCH/Process_data.nc`).
  In BOSCH etching, gases pulse on and off roughly every 6 seconds (30 readings at 5 readings
  per second) for 100 cycles = 600 seconds (10 minutes = 3,000 readings per sensor).
- What `add_missing` adds: Real factory sensors occasionally drop single readings or go
  completely offline. We copy the 0.4% single-reading dropout rate measured from the real
  SECOM factory dataset, plus a 2% chance that a whole sensor channel is dead (all `NaN`).

Data: Sayyed et al., "A Multi-Model Dataset for BOSCH Plasma-Etching", CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes made: active etch phase
cut into 6 s cycles and recombined into synthetic runs. OES data not used.

Usage: python normal_run_generator.py <folder with the two .nc files>
"""
import sys, os
import numpy as np
from netCDF4 import Dataset

# The 10 exact machine sensors tracked for every wafer:
# - First 6 are the main physical chamber controls (RF power, two etching/passivation gases,
#   vacuum pressure, and two wafer-holder heaters).
# - Last 4 are secondary electrical readings that naturally react to changes in the plasma.
CHANNELS = ["SourceRFLoadPower", "Gas5Flow", "Gas4Flow", "Pressure",
            "Heater2Temp", "Heater4Temp",
            # linked secondary signals
            "SourceRFReflectedPower", "PlatenDcBias",
            "PlatenRFReflectedPower", "PlatenRFTuningCapacitor"]
HEATERS = [CHANNELS.index("Heater2Temp"), CHANNELS.index("Heater4Temp")]
# 5 readings per second (HZ = 5, meaning 1 reading every 0.2 seconds).
# 1 cycle = 6 seconds = 30 readings. 100 cycles = 600 seconds (10 minutes) = 3,000 readings.
CYCLE, N_CYCLES, HZ = 30, 100, 5          # 30 samples = one 6 s cycle
# Motive for HELD_OUT_DAYS: Keep 2 full days of real BOSCH runs completely untouched so we
# can compare our generated runs against real unseen wafers to prove our simulator is realistic.
HELD_OUT_DAYS = ("2024_08_21", "2024_08_22")   # never used for learning
SKIP = ("Day_2024_08_07_Wafer_08",)       # unusually long run

def load_real(folder):
    """Return {wafer: array (100 cycles, 30 samples, channels)}."""
    with Dataset(os.path.join(folder, "Dictionary_process.nc")) as d:
        dec = np.asarray(d["data"][:])
    runs = {}
    heat = {}   # heaters as one unbroken trace: they do not follow the gas cycle
    with Dataset(os.path.join(folder, "Process_data.nc")) as ds:
        for key, g in ds.groups.items():
            if key in SKIP:
                continue
            names = [str(x).replace("Stat3_Etch_MV_", "") for x in g["feature"][:]]
            x = dec[np.asarray(g["data"][:])].astype(float)
            x = x[:, [names.index(c) for c in CHANNELS]]
            sf6 = x[:, CHANNELS.index("Gas5Flow")]
            on = np.where(np.diff((sf6 > sf6.max() / 2).astype(int)) == 1)[0] + 1
            # cut every cycle at its own SF6 switch-on: real cycles are not exactly 6 s
            if len(on) >= N_CYCLES and on[N_CYCLES - 1] + CYCLE <= len(x):
                runs[key] = np.stack([x[i:i + CYCLE] for i in on[:N_CYCLES]])
                trace = x[on[0]:on[0] + CYCLE * N_CYCLES][:, HEATERS]
                pad = CYCLE * N_CYCLES - len(trace)
                heat[key] = np.pad(trace, ((0, pad), (0, 0)), mode="edge")
    return runs, heat

class NormalRunGenerator:
    """Builds new healthy 10-minute wafer runs by recombining pieces of real BOSCH runs.

    STUDY GUIDE — HOW THIS WORKS IN PLAIN NUMBERS:
    Every real run is broken into 3 parts:
      1. `template`: the typical ("median", meaning middle value when sorted) shape across all runs,
         which preserves the normal first-60-second machine warm-up curve.
      2. `trend`: the slow start-to-finish drift of one randomly chosen real run.
      3. `noise`: the tiny second-by-second wiggles of all 10 sensors picked TOGETHER from a
         real cycle so natural links between sensors are preserved.
    Heaters (`Heater2Temp`, `Heater4Temp`) warm smoothly rather than pulsing every 6 seconds,
    so we copy a real unbroken 10-minute heater curve and shift it slightly (-0.1, 0.0, or +0.1).
    """
    def __init__(self, runs, heat):
        train = np.stack([v for k, v in runs.items()
                          if not any(d in k for d in HELD_OUT_DAYS)])
        self.heat = [v for k, v in heat.items()
                     if not any(d in k for d in HELD_OUT_DAYS)]
        self.template = np.median(train, axis=0)   # per cycle, keeps the start-up
        dev = train - self.template
        self.trend = np.median(dev, axis=2)        # slow drift per run
        self.noise = dev - self.trend[:, :, None, :]

    def generate(self, seed):
        """One healthy run, shape (3000, channels). Same seed = same run."""
        rng = np.random.default_rng(seed)
        trend = self.trend[rng.integers(len(self.trend))]
        # noise comes from the same cycle number of a random real run;
        # whole cycles are drawn together, so channels stay linked
        pick = rng.integers(len(self.noise), size=N_CYCLES)
        noise = self.noise[pick, np.arange(N_CYCLES)]
        run = (self.template + trend[:, None, :] + noise).reshape(-1, len(CHANNELS))
        # temperature: one real training run's trace, nudged by 0 or +/-0.1
        run[:, HEATERS] = (self.heat[rng.integers(len(self.heat))]
                           + rng.choice([-0.1, 0.0, 0.1], size=2))
        return run

def add_missing(run, seed, gap_rate=0.004, dead_prob=0.02):
    """SECOM-style gaps (NaN). Apply last, after any fault is injected.
    0.4% = SECOM's typical column; the dead-channel chance is our own choice."""
    rng = np.random.default_rng(seed)
    out = run.copy()
    out[rng.random(out.shape) < gap_rate] = np.nan
    out[:, rng.random(out.shape[1]) < dead_prob] = np.nan
    return out

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, heat = load_real(sys.argv[1])
    gen = NormalRunGenerator(runs, heat)
    real = np.stack([v.reshape(-1, len(CHANNELS)) for k, v in runs.items()
                     if any(d in k for d in HELD_OUT_DAYS)])
    sim = np.stack([gen.generate(i) for i in range(len(real))])
    print("learned from", len(gen.trend), "runs, compared with", len(real))
    print(f"{'channel':20}{'real mean':>11}{'sim mean':>11}{'real std':>10}{'sim std':>10}")
    for i, c in enumerate(CHANNELS):
        r, s = real[..., i], sim[..., i]
        print(f"{c:25}{r.mean():11.3f}{s.mean():11.3f}{r.std():10.3f}{s.std():10.3f}")
    print("RF power after start-up (cycle 10 on): real std %.2f, sim std %.2f"
          % (real[:, 300:, 0].std(), sim[:, 300:, 0].std()))
    t = np.arange(150) / HZ
    fig, ax = plt.subplots(len(CHANNELS), 1, figsize=(9, 19), sharex=True)
    for i, (a, c) in enumerate(zip(ax, CHANNELS)):
        a.plot(t, real[0, 1500:1650, i], label="real (unseen run)", lw=2.5, alpha=.5)
        a.plot(t, sim[0, 1500:1650, i], "--", label="simulated", lw=1.2)
        a.set_title(c)
        a.ticklabel_format(useOffset=False, axis="y")
    ax[0].legend(); ax[-1].set_xlabel("seconds (5 cycles from mid-run)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_vs_simulated.png")
    fig.savefig(out, dpi=110)

    # temperature differs from run to run, so compare many whole runs
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    t = np.arange(CYCLE * N_CYCLES) / HZ
    for a, i in zip(ax, HEATERS):
        for k in range(len(real)):
            a.plot(t, real[k, :, i], color="C0", alpha=.25, lw=1)
            a.plot(t, sim[k, :, i], color="C1", alpha=.25, lw=1)
        a.set_title(CHANNELS[i] + ": real unseen runs (blue), simulated (orange)")
    ax[-1].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(out), "temperature_all_runs.png"), dpi=110)
