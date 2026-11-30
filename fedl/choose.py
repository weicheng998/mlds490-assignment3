"""Hyperparameter selection from finished sweeps, using VALIDATION accuracy only (never test).

  python -m fedl.choose        -> results/choices.json

Score of a configuration = mean over seeds of the mean aggregated val accuracy over the last 20 rounds
("tail20"), which is less noisy than the single best round.
  lr       : group "lr"   (C=0.1, E=5, B=32)
  C, E     : group "grid" (C <= 0.1 as the handout requires)
  dp_lr[b] : group "dp_lr", one seed per (b, lr); score = tail20 val accuracy on the PERTURBED val split,
             i.e. what the clients themselves could measure.
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from .common import RESULTS, save_json


def load(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "runs", pattern, "summary.json"))):
        d = json.load(open(f))
        d["cfg"] = json.load(open(os.path.join(os.path.dirname(f), "config.json")))
        out.append(d)
    return out


def score_by(runs, keyf, metric="tail20_val_acc"):
    g = defaultdict(list)
    for r in runs:
        g[keyf(r["cfg"])].append(r[metric] if not r.get("diverged_round") else 0.0)
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in g.items()}


def main():
    path = os.path.join(RESULTS, "choices.json")
    ch = json.load(open(path)) if os.path.exists(path) else {}
    lr_runs = load("lr[0-9]*_s*")   # not "lr*": that also matched the lre1_* check runs (bug I had)
    if lr_runs:
        sc = score_by(lr_runs, lambda c: c["lr"])
        ch["lr_scores"] = {str(k): v for k, v in sorted(sc.items())}
        ch["lr"] = max(sc, key=lambda k: sc[k][0])
    grid = load("grid_C*")
    if grid:
        sc = score_by(grid, lambda c: (c["C"], c["E"]))
        ch["grid_scores"] = {f"C={k[0]},E={k[1]}": v for k, v in sorted(sc.items())}
        best = max(sc, key=lambda k: sc[k][0])
        ch["C"], ch["E"] = best
    dpl = load("dplr_b*")
    if dpl:
        sc = score_by(dpl, lambda c: (c["b"], c["lr"]))
        ch["dp_lr_scores"] = {f"b={k[0]},lr={k[1]}": v for k, v in sorted(sc.items())}
        ch["dp_lr"] = {}
        for b in sorted({k[0] for k in sc}):
            cand = {k[1]: sc[k][0] for k in sc if k[0] == b}
            ch["dp_lr"][str(b)] = max(cand, key=cand.get)
        # DIAGNOSTIC ONLY (not used for any run): which lr the CLEAN val split would have chosen.
        # A client under the privacy model only has its perturbed val data, so this is an oracle.
        scc = score_by(dpl, lambda c: (c["b"], c["lr"]), metric="tail20_val_acc_clean")
        ch["dp_lr_scores_cleanval"] = {f"b={k[0]},lr={k[1]}": v for k, v in sorted(scc.items())}
        ch["dp_lr_cleanval_oracle"] = {}
        for b in sorted({k[0] for k in scc}):
            cand = {k[1]: scc[k][0] for k in scc if k[0] == b}
            ch["dp_lr_cleanval_oracle"][str(b)] = max(cand, key=cand.get)
    ct = load("ctune_lr*")      # centralized: best-epoch val accuracy (it is early-stopped on val, test uses best.pt)
    if ct:
        sc = score_by(ct, lambda c: c["lr"], metric="best_val_acc")
        ch["central_lr_scores"] = {str(k): v for k, v in sorted(sc.items())}
        ch["central_lr"] = max(sc, key=lambda k: sc[k][0])
    cl = load("cliplr_b*")      # clipped DP: same rule as dp_lr, on the perturbed (and clipped) val split
    if cl:
        for key, metric in [("clip_lr", "tail20_val_acc"), ("clip_lr_cleanval_oracle", "tail20_val_acc_clean")]:
            sc = score_by(cl, lambda c: (c["b"], c["lr"]), metric=metric)
            ch[key + "_scores"] = {f"b={k[0]},lr={k[1]}": v for k, v in sorted(sc.items())}
            ch[key] = {str(b): max((k for k in sc if k[0] == b), key=lambda k: sc[k][0])[1] for b in sorted({k[0] for k in sc})}
    b0 = load("b0lr_lr*")
    if b0:
        sc = score_by(b0, lambda c: c["lr"])
        ch["b0_lr_scores"] = {str(k): v for k, v in sorted(sc.items())}
        ch["b0_lr"] = max(sc, key=lambda k: sc[k][0])
    save_json(ch, path)
    print(json.dumps({k: v for k, v in ch.items() if not k.endswith("scores")}, indent=1))


if __name__ == "__main__":
    main()
