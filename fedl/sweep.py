"""Named experiment groups, run in one process per shard (data loaded once per process).

  CUDA_VISIBLE_DEVICES=0 python -m fedl.sweep --group grid --shard 0 --nshards 2
Finished runs are skipped, so a shard can be restarted. `--list` prints the configs of a group.
The chosen hyperparameters (after the lr sweep and the C x E grid) are in CHOSEN.
"""
import argparse
import itertools
import json
import os

from .common import RESULTS, get_device, set_deterministic
from .train import run_config

R = 1000                       # communication rounds for every main experiment
# Chosen hyperparameters come from results/choices.json (written by `python -m fedl.choose` from the
# validation scores of the lr sweep and the C x E grid). Defaults are only used before that exists.
_CH = os.path.join(RESULTS, "choices.json")
_ch = json.load(open(_CH)) if os.path.exists(_CH) else {}
CHOSEN = dict(C=_ch.get("C", 0.1), E=_ch.get("E", 5), B=32, lr=_ch.get("lr", 0.1))
DP_LR = {float(k): v for k, v in _ch.get("dp_lr", {}).items()}
DP_LR_ORACLE = {float(k): v for k, v in _ch.get("dp_lr_cleanval_oracle", {}).items()}
DP_LR_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0]   # 0.003, 0.01 added after 0.03 won at the grid edge
CLIP_B = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
B_LIST = [0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


def group(name):
    c = CHOSEN
    out = []
    if name == "lr":
        for lr, s in itertools.product([0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 3.0], [0, 1]):
            out.append(dict(name=f"lr{lr}_s{s}", C=0.1, E=5, B=32, lr=lr, rounds=R, seed=s))
    elif name == "lr_e1":     # check: was the lr (tuned at E=5) also right for the chosen E?
        for lr, s in itertools.product([0.1, 1.0], [0, 1]):
            out.append(dict(name=f"lre1_lr{lr}_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=lr, rounds=R, seed=s,
                            trace_rounds=0))
    elif name == "grid":
        for C, E, s in itertools.product([0.02, 0.05, 0.1], [1, 5, 10, 20], [0, 1, 2]):
            out.append(dict(name=f"grid_C{C}_E{E}_s{s}", C=C, E=E, B=c["B"], lr=c["lr"], rounds=R, seed=s))
    elif name == "batch":
        for B, s in itertools.product([8, 16, 64, 0], [0, 1]):
            out.append(dict(name=f"batch_B{B}_s{s}", C=c["C"], E=c["E"], B=B, lr=c["lr"], rounds=R, seed=s))
    elif name == "final":
        for s in range(5):
            out.append(dict(name=f"final_s{s}", **c, rounds=R, seed=s))
    elif name == "dp_lr":     # lr tuned per noise scale on the perturbed val split (seed 0 only)
        for b, lr in itertools.product(B_LIST[1:], DP_LR_GRID):
            out.append(dict(name=f"dplr_b{b}_lr{lr}", C=c["C"], E=c["E"], B=c["B"], lr=lr, rounds=R, seed=0, b=b,
                            trace_rounds=0))
    elif name == "dp":        # main DP sweep, lr = DP_LR[b] (b = 0 uses the chosen lr)
        for b, s in itertools.product(B_LIST, [0, 1, 2]):
            lr = c["lr"] if b == 0 else DP_LR[b]
            out.append(dict(name=f"dp_b{b}_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=lr, rounds=R, seed=s, b=b))
    elif name == "dp_oracle":  # diagnostic: lr chosen on the CLEAN val split (not available to private clients),
        for b, s in itertools.product(B_LIST[1:], [0, 1, 2]):   # only where it differs from DP_LR
            if b in DP_LR_ORACLE and DP_LR_ORACLE[b] != DP_LR[b]:
                out.append(dict(name=f"dporacle_b{b}_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=DP_LR_ORACLE[b], rounds=R,
                                seed=s, b=b, trace_rounds=0))
    elif name == "dp_fixedlr":   # same lr for every b (shows why per-b tuning matters)
        for b in B_LIST[1:]:
            out.append(dict(name=f"dpfix_b{b}_s0", **c, rounds=R, seed=0, b=b, trace_rounds=0))
    elif name == "dp_clip":
        for b, s in itertools.product([0.05, 0.1, 0.3, 0.5, 1.0, 2.0], [0, 1, 2]):
            out.append(dict(name=f"dpclip_b{b}_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=DP_LR[b], rounds=R, seed=s,
                            b=b, clip=True, trace_rounds=0))
    elif name == "dp_fresh":
        for b, s in itertools.product([0.1, 0.3, 1.0], [0, 1]):
            out.append(dict(name=f"dpfresh_b{b}_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=DP_LR[b], rounds=R, seed=s,
                            b=b, noise_mode="fresh", trace_rounds=0))
    elif name == "partition":
        for p, E, s in itertools.product(["natural", "iid", "pathological"], [1, 5, 20], [0, 1]):
            out.append(dict(name=f"part_{p}_E{E}_s{s}", C=c["C"], E=E, B=c["B"], lr=c["lr"], rounds=R,
                            seed=s, partition=p))
    elif name == "controls":
        for s in [0, 1]:
            out.append(dict(name=f"ctl_shuffle_s{s}", **c, rounds=R, seed=s, shuffle_labels=True))
            out.append(dict(name=f"ctl_nodedup_s{s}", **c, rounds=R, seed=s, dedup=False))
            out.append(dict(name=f"ctl_uniformw_s{s}", **c, rounds=R, seed=s, weighting="uniform"))
    elif name == "central":   # centralized SGD: 1 client with all data, 1 round = 1 epoch
        for s in [0, 1, 2]:
            out.append(dict(name=f"central_s{s}", C=1.0, E=1, B=c["B"], lr=c["lr"], rounds=200, seed=s,
                            partition="pooled", trace_rounds=0))
    # ---- late lr tuning (2026-11-30, protocol committed in PLAN.md section 6 before running)
    elif name == "late_lr":
        for lr, s in itertools.product([0.01, 0.03, 0.1, 0.3, 1.0], [0, 1, 2]):     # centralized
            out.append(dict(name=f"ctune_lr{lr}_s{s}", C=1.0, E=1, B=c["B"], lr=lr, rounds=200, seed=s,
                            partition="pooled", trace_rounds=0))
        for b, lr in itertools.product(CLIP_B, DP_LR_GRID):                           # clipped DP
            out.append(dict(name=f"cliplr_b{b}_lr{lr}", C=c["C"], E=c["E"], B=c["B"], lr=lr, rounds=R, seed=0, b=b,
                            clip=True, trace_rounds=0))
        for lr in DP_LR_GRID:                                                         # b = 0 reference
            out.append(dict(name=f"b0lr_lr{lr}_s0", C=c["C"], E=c["E"], B=c["B"], lr=lr, rounds=R, seed=0, trace_rounds=0))
    elif name == "late_final":
        for b, s in itertools.product(CLIP_B, [0, 1, 2]):
            for pre, m in [("cliptuned", _ch["clip_lr"]), ("cliporacle", _ch["clip_lr_cleanval_oracle"])]:
                out.append(dict(name=f"{pre}_b{b}_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=m[str(b)], rounds=R, seed=s,
                                b=b, clip=True, trace_rounds=0))
        for s in [0, 1, 2]:
            out.append(dict(name=f"b0tuned_s{s}", C=c["C"], E=c["E"], B=c["B"], lr=_ch["b0_lr"], rounds=R, seed=s,
                            trace_rounds=0))
    elif name == "ray":
        out.append(dict(name="ray_C0.04_s0", C=0.04, E=c["E"], B=c["B"], lr=c["lr"], rounds=R, seed=0, executor="ray"))
    elif name == "ray_twin":
        for s in [0, 1, 2]:
            out.append(dict(name=f"seq_C0.04_s{s}", C=0.04, E=c["E"], B=c["B"], lr=c["lr"], rounds=R, seed=s))
    else:
        raise ValueError(name)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, nargs="+")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    cfgs = [cfg for g in a.group for cfg in group(g)]
    mine = cfgs[a.shard::a.nshards]
    if a.list:
        for cfg in mine:
            print(cfg)
        print(len(mine), "of", len(cfgs))
        return
    set_deterministic()
    device = get_device(a.allow_cpu)
    for cfg in mine:
        run_config(cfg, device, verbose=False)
        print("finished", cfg["name"], flush=True)
    print("SHARD DONE", a.group, a.shard, flush=True)


if __name__ == "__main__":
    main()
