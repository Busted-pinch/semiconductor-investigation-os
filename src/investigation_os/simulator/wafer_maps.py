"""Step 4: synthetic wafer maps (8 defect patterns + None) with location labels.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: Every simulated sensor recording needs a matching `64 x 64` grid picture of the
  silicon wafer (called a "wafer map") showing where chips passed or failed, using the exact
  same number code as the real WM-811K dataset:
    * `0` = empty space outside the round silicon circle
    * `1` = healthy working chip ("good die")
    * `2` = broken chip ("failed die")
- What it outputs: Both the `64 x 64` wafer grid AND its location description (like
  `"edge, 12 o'clock"`) plus bounding-box coordinates `[x1, y1, x2, y2]` for the Vision Agent.
  (Important: Our Process Correlation Agent NEVER sees these maps or coordinates!)

Encoding follows WM-811K: 0 = off wafer, 1 = good die, 2 = failed die.
Shapes and parameter ranges are our own assumptions; not yet checked against WM-811K.
Usage: python wafer_maps.py   (writes wafer_map_preview.png)
"""
import numpy as np

CLASSES = ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
           "Near-full", "Random", "Scratch", "None")

def clock(x, y):
    """Position as a clock face, 12 = top of the map."""
    h = int(round(np.degrees(np.arctan2(x, -y)) / 30)) % 12
    return f"{h or 12} o'clock"

def make_map(seed, defect="None", n=64):
    """Return (n x n uint8 map, labels). Same seed and defect = same map."""
    if defect not in CLASSES:
        raise ValueError(f"unknown defect: {defect}")
    rng = np.random.default_rng([seed, 2])       # separate stream from the sensors
    a = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(a, a)                     # y grows downwards, as imshow draws
    r, th = np.hypot(x, y), np.arctan2(y, x)
    wafer = r <= 1
    p = np.full((n, n), rng.uniform(0.005, 0.05))   # background failures everywhere
    theta = rng.uniform(-np.pi, np.pi)
    dense = rng.uniform(0.6, 0.95)               # failure chance inside the pattern
    wobble = 1 + 0.15 * np.sin(rng.integers(2, 6) * th + rng.uniform(0, 6.3))
    arc = lambda half: np.abs(np.angle(np.exp(1j * (th - theta)))) <= half
    loc = "none"

    if defect == "Center":
        cx, cy = rng.uniform(-0.1, 0.1, 2)
        region = np.hypot(x - cx, y - cy) <= rng.uniform(0.2, 0.45) * wobble
        loc = "center"
    elif defect == "Donut":
        inner = rng.uniform(0.25, 0.45)
        region = (r >= inner * wobble) & (r <= (inner + rng.uniform(0.18, 0.3)) * wobble)
        loc = "middle ring"
    elif defect == "Edge-Ring":
        region = (r >= 1 - rng.uniform(0.08, 0.16) * wobble) & arc(rng.uniform(0.8, 1.0) * np.pi)
        loc = "full edge"
    elif defect == "Edge-Loc":
        half = rng.uniform(0.25, 0.8)
        fade = np.cos(np.clip(np.angle(np.exp(1j * (th - theta))) / half, -1, 1) * np.pi / 2)
        region = arc(half) & (r >= 1 - rng.uniform(0.15, 0.3) * np.sqrt(np.abs(fade)))
        loc = "edge, " + clock(np.cos(theta), np.sin(theta))
    elif defect == "Loc":
        d = rng.uniform(0.3, 0.6)
        cx, cy = d * np.cos(theta), d * np.sin(theta)
        region = np.hypot(x - cx, y - cy) <= rng.uniform(0.13, 0.27) * wobble
        loc = "local, " + clock(cx, cy)
    elif defect == "Scratch":
        # a thin, slightly curved line
        start = rng.uniform(-0.5, 0.5, 2)
        heading, bend = rng.uniform(0, 2 * np.pi), rng.uniform(-1.2, 1.2)
        length = rng.uniform(0.6, 1.3)
        t = np.linspace(-0.5, 0.5, 200)
        ang = heading + bend * t
        path = start + np.cumsum(np.c_[np.cos(ang), np.sin(ang)], axis=0) * length / 200
        path -= path.mean(0) - start
        dist = np.sqrt((x[..., None] - path[:, 0]) ** 2 + (y[..., None] - path[:, 1]) ** 2).min(-1)
        region = dist <= rng.uniform(1.0, 2.0) / n
        mx, my = path[(np.hypot(*path.T) <= 1)].mean(0)
        loc = "line, " + ("center" if np.hypot(mx, my) < 0.2 else clock(mx, my))
    else:
        region = np.zeros_like(wafer)
        if defect == "Random":
            p[:] = rng.uniform(0.15, 0.4)
            loc = "scattered"
        elif defect == "Near-full":
            p[:] = rng.uniform(0.8, 0.97)
            loc = "whole wafer"

    p = np.where(region, dense, p)
    m = np.where(wafer, 1, 0).astype(np.uint8)
    m[wafer & (rng.random((n, n)) < p)] = 2
    # true pattern area, as pixel coordinates: x = column, y = row, origin top-left
    if defect in ("Random", "Near-full"):
        mask = wafer.copy()
    else:
        mask = region & wafer
    ys, xs = np.nonzero(mask)
    xy = dict.fromkeys(("cx", "cy", "xmin", "ymin", "xmax", "ymax"), "")
    if len(xs):
        xy = dict(cx=round(float(xs.mean()), 1), cy=round(float(ys.mean()), 1),
                  xmin=int(xs.min()), ymin=int(ys.min()),
                  xmax=int(xs.max()), ymax=int(ys.max()))
    # [x1, y1, x2, y2] as fractions of the map, the Vision agent's output format
    box = [None] * 4
    if len(xs):
        box = [round(float(v) / n, 4) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]
    xy.update(zip(("x1", "y1", "x2", "y2"), ("" if v is None else v for v in box)))
    wm = "none" if defect == "None" else defect      # WM-811K spelling
    return m, dict(defect=defect, wm811k_label=wm, location=loc, mask=mask, **xy)

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(len(CLASSES), 6, figsize=(12, 19))
    for i, c in enumerate(CLASSES):
        for k in range(6):
            m, lab = make_map(k, c)
            ax[i, k].imshow(m, cmap=ListedColormap(["white", "#cfd8dc", "#c62828"]),
                            vmin=0, vmax=2, interpolation="nearest")
            ax[i, k].set_title(f"{c}\n{lab['location']}", fontsize=8)
            ax[i, k].axis("off")
    fig.tight_layout()
    fig.savefig("wafer_map_preview.png", dpi=90)
