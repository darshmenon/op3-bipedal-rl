"""Pure scoring rules: per-run results -> per-command summary -> pass/fail against the old checkpoint.

A run is the dict from summarize_gait (world-frame net distance and heading included) plus "cmd_x", "cmd_yaw",
"seconds" (measured part of the run) and "fell".
"""
import numpy as np

MIN_TRAVEL = 0.5        # straight commands: mean net distance / commanded distance
HEADING_FLOOR_DEG = 45  # mean heading error allowed per command: this, or the old checkpoint's if larger ...
HEADING_CAP_DEG = 90    # ... but never more than this
MAX_IMBALANCE = 0.15    # load imbalance and ground-time gap of a run still counted as even
MIN_EVEN_RUNS = 0.8     # share of all runs that must be upright, travelling and even


def run_figures(r):
    """Travel ratio (None when turning is asked: the straight-line distance then means nothing), heading error, even."""
    asked = abs(r["cmd_x"]) * r["seconds"]
    travel = r["net_distance_m"] / asked if r["cmd_yaw"] == 0 else None
    heading = abs(r["heading_change_deg"] - np.degrees(r["cmd_yaw"] * r["seconds"]))
    even = (not r["fell"] and r["speed_mps"] / r["cmd_x"] >= 0.5 and (travel is None or travel >= MIN_TRAVEL)
            and r["load_imbalance"] <= MAX_IMBALANCE and abs(r["ground_left"] - r["ground_right"]) <= MAX_IMBALANCE)
    return travel, float(heading), bool(even)


def summarize(runs):
    """{(cmd_x, cmd_yaw): figures} plus totals. Heading error is the mean of absolute values, so +/- cannot cancel."""
    out = {}
    for key in sorted({(r["cmd_x"], r["cmd_yaw"]) for r in runs}):
        rs = [r for r in runs if (r["cmd_x"], r["cmd_yaw"]) == key]
        f = [run_figures(r) for r in rs]
        out[key] = dict(
            n=len(rs), falls=sum(r["fell"] for r in rs),
            travel=None if key[1] != 0 else float(np.mean([x[0] for x in f])),
            heading_err=float(np.mean([x[1] for x in f])),
            speed_err=float(np.mean([abs(r["speed_mps"] - r["cmd_x"]) for r in rs])),
            imbalance=float(np.mean([r["load_imbalance"] for r in rs])),
            even=sum(x[2] for x in f))
    return out


def failures(new, old):
    """Reasons the new checkpoint must not replace the old one (empty list = keep new). Both are summarize() output."""
    if set(new) != set(old):
        raise ValueError("new and old were scored on different commands")
    why = []
    total = lambda s, k: sum(v[k] for v in s.values())
    if total(new, "falls") > total(old, "falls"):
        why.append(f"falls {total(new, 'falls')} > old {total(old, 'falls')}")
    for key, v in new.items():
        o, name = old[key], f"cmd x={key[0]:+.2f} yaw={key[1]:+.2f}"
        if v["falls"] > o["falls"] + 1:
            why.append(f"{name}: falls {v['falls']} vs old {o['falls']}")
        if v["travel"] is not None and v["travel"] < MIN_TRAVEL:
            why.append(f"{name}: travels {v['travel']:.2f} of the commanded distance")
        limit = min(max(HEADING_FLOOR_DEG, o["heading_err"]), HEADING_CAP_DEG)
        if v["heading_err"] > limit:
            why.append(f"{name}: heading error {v['heading_err']:.0f} deg > {limit:.0f}")
        if v["speed_err"] > 1.2 * o["speed_err"] + 0.005:
            why.append(f"{name}: speed error {v['speed_err']:.3f} vs old {o['speed_err']:.3f}")
    n = total(new, "n")
    if total(new, "even") < MIN_EVEN_RUNS * n:
        why.append(f"only {total(new, 'even')}/{n} runs upright, travelling and even")
    mean = lambda s: float(np.mean([v["imbalance"] for v in s.values()]))
    if mean(new) > mean(old) - 0.15:
        why.append(f"load imbalance {mean(new):.3f} not 0.15 below old {mean(old):.3f}")
    return why


def rank(summary, old):
    """Sort key for choosing among checkpoints (lower is better)."""
    return (len(failures(summary, old)), sum(v["falls"] for v in summary.values()),
            -sum(v["even"] for v in summary.values()), float(np.mean([v["heading_err"] for v in summary.values()])))
