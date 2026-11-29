"""Lower bounds: majority class and local-only training (each client alone, no communication).
(The centralized upper bound is `python -m fedl.sweep --group central`, i.e. one client with all data.)

  python -m fedl.baselines            -> results/baselines/local_only.json, majority.json
"""
import argparse

import numpy as np
import torch

from .common import RESULTS, evaluate, get_device, init_weights, make_model, save_json, set_deterministic, sub_seed
from .data import get_split
from .fedavg import Federation, local_update
from .sweep import CHOSEN


def majority(split):
    ytr = np.concatenate([c["ytr"] for c in split]); yva = np.concatenate([c["yva"] for c in split])
    cls = int(np.bincount(ytr, minlength=62).argmax())
    # local majority: each client predicts its own most frequent train class on its own val
    loc = sum(int((c["yva"] == np.bincount(c["ytr"], minlength=62).argmax()).sum()) for c in split) / len(yva)
    return dict(majority_class=cls, train_acc=float((ytr == cls).mean()), val_acc=float((yva == cls).mean()),
                local_majority_val_acc=loc)


def local_only(split, device, epochs=150, seed=0, lr=None, B=None):
    lr, B = lr or CHOSEN["lr"], B or CHOSEN["B"]
    fed = Federation(split, device)
    model = make_model(device)
    w0 = init_weights(seed, device)
    own = np.zeros((fed.K, epochs)); pooled = np.zeros((fed.K, epochs)); train = np.zeros((fed.K, epochs))
    eval_pooled = [9, 19, 29, 49, 99, epochs - 1]
    for k in range(fed.K):
        w = w0
        for e in range(epochs):
            w, _, _ = local_update(model, w, fed.Xtr[k], fed.ytr[k], 1, B, lr, sub_seed(seed, e, k))
            own[k, e] = evaluate(model, w, fed.Xva[k], fed.yva[k])[1]
            train[k, e] = evaluate(model, w, fed.Xtr[k], fed.ytr[k])[1]
            if e in eval_pooled:
                pooled[k, e] = evaluate(model, w, fed.Xva_all, fed.yva_all)[1]
    wv = fed.n_val / fed.n_val.sum()
    curve = (own * wv[:, None]).sum(0)          # sample-weighted own-val accuracy per epoch
    best_e = int(curve.argmax())
    pe = min(eval_pooled, key=lambda e: abs(e - best_e))
    return dict(epochs=epochs, lr=lr, B=B, seed=seed, own_val_curve=curve.tolist(),
                train_curve=(train * (fed.n / fed.n.sum())[:, None]).sum(0).tolist(),
                best_epoch=best_e + 1, own_val_acc_at_best=float(curve[best_e]),
                own_val_acc_per_client_at_best=own[:, best_e].tolist(),
                pooled_val_acc_mean_at=dict(epoch=pe + 1, acc=float(pooled[:, pe].mean())),
                pooled_val_curve={str(e + 1): float(pooled[:, e].mean()) for e in eval_pooled})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--epochs", type=int, default=150)
    a = p.parse_args()
    set_deterministic()
    device = get_device(a.allow_cpu)
    split, _, _ = get_split()
    save_json(majority(split), f"{RESULTS}/baselines/majority.json")
    for s in [0, 1]:
        r = local_only(split, device, epochs=a.epochs, seed=s)
        save_json(r, f"{RESULTS}/baselines/local_only_s{s}.json")
        print(f"local-only seed {s}: best epoch {r['best_epoch']} own-val {r['own_val_acc_at_best']:.4f} "
              f"pooled-val {r['pooled_val_acc_mean_at']}")


if __name__ == "__main__":
    main()
