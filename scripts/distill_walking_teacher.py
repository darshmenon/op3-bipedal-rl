"""Copy the classical walking controller into a neural policy: behaviour cloning, then DAgger (simulation).

Writes checkpoints model_<iteration>.pt (0 = behaviour cloning) and report.md to logs/<experiment>.

Usage: distill_walking_teacher.py --experiment op3_distill [--iterations 5]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import eval_walking_teacher as ev  # noqa: E402
from checkpoint_keep_rule import summarize  # noqa: E402
from op3_rl import walking_distill as wd  # noqa: E402
from op3_rl.walking_teacher import WalkParams  # noqa: E402

TEACHER = dict(x_gain=0.8, ramp_s=0.0)
SELECT_SEEDS, FINAL_SEEDS = (1000,), (7, 42, 123)


def score(params, student, seeds, push=None):
    runs = [ev.rollout(params, x, w, s, student=student, push_interval_s=push) for x, w in ev.COMMANDS for s in seeds]
    return summarize(runs)


def table(s) -> str:
    out = "| x | yaw | falls | travel | heading err deg | imbalance | even |\n|---|---|---|---|---|---|---|\n"
    for (x, w), v in s.items():
        travel = "-" if v["travel"] is None else f"{v['travel']:.2f}"
        out += f"| {x:+.2f} | {w:+.2f} | {v['falls']}/{v['n']} | {travel} | {v['heading_err']:.0f} | {v['imbalance']:.3f} | {v['even']}/{v['n']} |\n"
    return out


def quality(s) -> float:
    travel = [abs(v["travel"] - 1) for v in s.values() if v["travel"] is not None]
    return float(np.mean([v["imbalance"] for v in s.values()]) + np.mean(travel))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--iterations", type=int, default=5, help="DAgger iterations after behaviour cloning")
    ap.add_argument("--bc_steps", type=int, default=9000, help="env steps (x16 envs) of teacher data")
    ap.add_argument("--dagger_steps", type=int, default=3000, help="env steps (x16 envs) per DAgger iteration")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pushes", action="store_true",
                    help="random 10-30 N pushes about every 4 s while collecting data and in the selection and pushed scores")
    args = ap.parse_args()
    torch.set_num_threads(2)
    out = ROOT / "logs" / args.experiment
    out.mkdir(parents=True, exist_ok=False)
    params = WalkParams(**TEACHER)
    push = 4.0 if args.pushes else None
    wd.set_seed(args.seed)
    net, collector = wd.make_network(), wd.Collector(params, push_interval_s=push)
    x = y = None
    rows = []
    for it in range(args.iterations + 1):
        start = time.time()
        wd.set_seed(args.seed + it)
        nx, ny, falls = collector.collect(args.bc_steps if it == 0 else args.dagger_steps, None if it == 0 else net)
        x, y = (nx, ny) if x is None else (torch.cat([x, nx]), torch.cat([y, ny]))
        loss = wd.train_actor(net, x, y, epochs=args.epochs, seed=args.seed + it)
        path = out / f"model_{it}.pt"
        torch.save({"model_state_dict": net.state_dict(), "iter": it, "teacher": TEACHER}, path)
        s = score(params, ev.load_policy(path), SELECT_SEEDS, push)
        failed, q = ev.verdict(s), quality(s)
        rows.append((len(failed), q, it, s))
        falls_eval = sum(v["falls"] for v in s.values())
        print(f"iteration {it}: samples {len(x)}, falls while collecting {falls}, loss {loss:.4f}, "
              f"seed-1000 falls {falls_eval}, failed checks {len(failed)}, quality {q:.3f}, {time.time() - start:.0f} s", flush=True)
    best = min(rows, key=lambda r: r[:2])[2]
    report = [f"# {args.experiment} (simulation)", "", "## Selection, seed 1000",
              "| iteration | failed checks | mean imbalance + speed error |", "|---|---|---|"]
    report += [f"| {r[2]} | {r[0]} | {r[1]:.3f} |" for r in rows]
    finals = [("teacher", None), ("behaviour cloning (iteration 0)", 0)] + ([(f"selected: iteration {best}", best)] if best else [])
    for name, it in finals:
        s = score(params, None if it is None else ev.load_policy(out / f"model_{it}.pt"), FINAL_SEEDS)
        why = ev.verdict(s)
        report += ["", f"## {name}, seeds 7/42/123", table(s), "PASS" if not why else "FAIL: " + "; ".join(why)]
        if args.pushes:
            sp = score(params, None if it is None else ev.load_policy(out / f"model_{it}.pt"), FINAL_SEEDS, push)
            report += ["", f"## {name}, seeds 7/42/123, with pushes", table(sp),
                       f"falls {sum(v['falls'] for v in sp.values())} of {sum(v['n'] for v in sp.values())}"]
    report += ["", f"Selected checkpoint: model_{best}.pt"]
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report), flush=True)


if __name__ == "__main__":
    main()
