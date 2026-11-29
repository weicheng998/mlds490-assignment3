"""Train one FedAvg configuration (or a list of them in one process).

  python -m fedl.train --name main_s0 --C 0.1 --E 5 --B 32 --lr 0.1 --rounds 1000 --seed 0
  python -m fedl.train --name ray_s0 --executor ray --C 0.04 ...

Writes results/runs/<name>/{config.json, metrics.csv, summary.json, perclient.json, [trace.json, ray_log.json]}
and checkpoints/<name>/{final.pt, best.pt}. This module never opens the test file.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from .common import RESULTS, ROOT, evaluate, get_device, make_model, save_json, set_deterministic, sub_seed
from .data import get_split, perturb, repartition
from .fedavg import Federation, num_selected, run_fedavg

DEFAULTS = dict(C=0.1, E=5, B=32, lr=0.1, rounds=500, seed=0, partition="natural", b=0.0, clip=False,
                noise_mode="once", noise_seed=None, dedup=True, shuffle_labels=False, weighting="samples",
                executor="seq", trace_rounds=10, dtype="float32", eval_every=1, sort=True)
CKPT = os.path.join(ROOT, "checkpoints")
_SPLIT_CACHE = {}


def build_split(cfg):
    key = cfg["dedup"]
    if key not in _SPLIT_CACHE:
        _SPLIT_CACHE[key] = get_split(dedup_data=cfg["dedup"])[0]
    split = repartition(_SPLIT_CACHE[key], cfg["partition"], seed=0)
    if cfg["shuffle_labels"]:
        rng = np.random.default_rng(sub_seed(cfg["seed"], 31337))
        split = [dict(c, ytr=rng.permutation(c["ytr"]), yva=rng.permutation(c["yva"])) for c in split]
    if cfg["b"] > 0:
        nseed = cfg["seed"] if cfg["noise_seed"] is None else cfg["noise_seed"]
        # noise_mode "once": clients train on this single noisy copy.
        # noise_mode "fresh" (ablation): clients train on Xtr_clean + new noise every epoch (inside
        # local_update); the single noisy copy is then only used for the logged train/val metrics.
        if cfg["noise_mode"] not in ("once", "fresh"):
            raise ValueError(cfg["noise_mode"])
        split = perturb(split, cfg["b"], nseed, clip=cfg["clip"] and cfg["noise_mode"] == "once")
    return split


def run_config(cfg, device, out_root=RESULTS, force=False, verbose=True):
    cfg = {**DEFAULTS, **cfg}
    name = cfg["name"]
    out = os.path.join(out_root, "runs", name)
    if not force and os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] {name} already done")
        return json.load(open(os.path.join(out, "summary.json")))
    os.makedirs(out, exist_ok=True)
    dtype = torch.float64 if cfg["dtype"] == "float64" else torch.float32
    split = build_split(cfg)
    fed = Federation(split, device, dtype)
    m = num_selected(cfg["C"], fed.K)
    executor = None
    if cfg["executor"] == "ray":
        from .ray_runner import RayExecutor
        executor = RayExecutor(split, cfg, use_gpu=device.type == "cuda", m=m, count_actors=True)
    save_json(dict(cfg, m=m, device=str(device), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
              os.path.join(out, "config.json"))
    fcsv = open(os.path.join(out, "metrics.csv"), "w", newline="")
    writer = [None]

    def log(row):
        if writer[0] is None:
            keys = list(row.keys()) + [k for k in ("weight_sum", "m", "local_loss_first", "local_loss_last",
                                                   "t_round", "t_train", "clients") if k not in row]
            writer[0] = csv.DictWriter(fcsv, fieldnames=keys, restval="")
            writer[0].writeheader()
        writer[0].writerow(row)
        fcsv.flush()

    t0 = time.time()
    if verbose:
        print(f"[run] {name}: C={cfg['C']} (m={m}) E={cfg['E']} B={cfg['B']} lr={cfg['lr']} R={cfg['rounds']} "
              f"seed={cfg['seed']} part={cfg['partition']} b={cfg['b']} clip={cfg['clip']} "
              f"noise={cfg['noise_mode']} exec={cfg['executor']}", flush=True)
    try:
        res = run_fedavg(cfg, fed, executor=executor, log=log, trace_rounds=cfg["trace_rounds"], verbose=verbose)
    finally:
        fcsv.close()
        if executor is not None:
            save_json(executor.log, os.path.join(out, "ray_log.json"))
            executor.close()
    ck = os.path.join(CKPT, name)
    os.makedirs(ck, exist_ok=True)
    torch.save(res["w_final"].cpu(), os.path.join(ck, "final.pt"))
    torch.save(res["w_best"].cpu(), os.path.join(ck, "best.pt"))
    if res["trace"]:
        save_json(res["trace"], os.path.join(out, "trace.json"))
    # per-client validation accuracy of the final and the best global model
    model = make_model(device, dtype)
    per = {}
    for which in ("final", "best"):
        w = res["w_" + which]
        per[which] = [evaluate(model, w, fed.Xva[k], fed.yva[k])[1] for k in range(fed.K)]
    per["n_val"] = fed.n_val.tolist()
    save_json(per, os.path.join(out, "perclient.json"))
    good = [r for r in res["rows"] if "val_acc" in r]
    last = good[-1]
    tail = good[-min(20, len(good) - 1):] if len(good) > 1 else good
    summ = dict(name=name, best_round=res["best_round"], best_val_acc=res["best_val"],
                final=last, tail20_val_acc=float(np.mean([r["val_acc"] for r in tail])),
                tail20_train_acc=float(np.mean([r["train_acc"] for r in tail])),
                seconds=time.time() - t0, m=m, diverged_round=res["diverged_round"])
    if fed.has_clean:
        summ["tail20_val_acc_clean"] = float(np.mean([r["val_acc_clean"] for r in tail]))
    save_json(summ, os.path.join(out, "summary.json"))
    if verbose:
        print(f"[done] {name}: final val {last['val_acc']:.4f} best val {res['best_val']:.4f} "
              f"@{res['best_round']} ({time.time() - t0:.0f}s)", flush=True)
    return summ


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k.replace('_', '-')}", type=int, default=int(v))
        elif v is None:
            p.add_argument(f"--{k.replace('_', '-')}", type=int, default=None)
        else:
            p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    set_deterministic()
    device = get_device(a.allow_cpu)
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            cfg[k] = bool(cfg[k])
    cfg["name"] = a.name
    run_config(cfg, device, force=a.force)


if __name__ == "__main__":
    main()
