"""Held-out test evaluation of finished runs (only this module and fedl.datastats open test_data.npy).

  python -m fedl.evaluate --all            # every run in results/runs without test.json
  python -m fedl.evaluate --run main_s0
Writes results/runs/<name>/test.json with accuracy / loss of best.pt and final.pt on the full test set,
on the 3,603 test images that are not exact copies of a training image, per-class accuracy, and,
for DP runs, the accuracy on a perturbed copy of the test set (diagnostic).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from .common import RESULTS, ROOT, evaluate, get_device, make_model, predict, save_json, set_deterministic, sub_seed
from .data import img_hash, laplace_noise, load_raw

TEST_NOISE_TAG = 555


def test_tensors(device):
    clients, (Xt, yt) = load_raw()
    train_hashes = {img_hash(x) for X, _ in clients for x in X}
    overlap = np.array([img_hash(x) in train_hashes for x in Xt])
    return Xt, yt, overlap


def evaluate_run(name, device, cache, force=False):
    out = os.path.join(RESULTS, "runs", name, "test.json")
    if os.path.exists(out) and not force:
        return json.load(open(out))
    cfg = json.load(open(os.path.join(RESULTS, "runs", name, "config.json")))
    Xt, yt, overlap = cache
    X = torch.as_tensor(Xt, device=device); y = torch.as_tensor(yt, device=device)
    model = make_model(device)
    res = dict(name=name, n_test=int(len(yt)), n_overlap=int(overlap.sum()))
    for which in ("best", "final"):
        p = os.path.join(ROOT, "checkpoints", name, f"{which}.pt")
        if not os.path.exists(p):
            continue
        w = torch.load(p, map_location=device).to(torch.float32)
        loss, acc = evaluate(model, w, X, y)
        pred = predict(model, w, X).cpu().numpy()
        correct = pred == yt
        per_class = [float(correct[yt == c].mean()) if (yt == c).any() else None for c in range(62)]
        d = dict(acc=acc, loss=loss, acc_no_overlap=float(correct[~overlap].mean()),
                 acc_overlap=float(correct[overlap].mean()), per_class=per_class)
        if cfg.get("b", 0) > 0:   # diagnostic: test images perturbed with the same mechanism
            rng = np.random.default_rng(sub_seed(cfg["seed"], TEST_NOISE_TAG))
            Xn = Xt + laplace_noise(rng, cfg["b"], Xt.shape)
            if cfg.get("clip"):
                Xn = np.clip(Xn, 0, 1)
            d["acc_noisy_test"] = evaluate(model, w, torch.as_tensor(Xn, device=device), y)[1]
        res[which] = d
    save_json(res, out)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="*", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    set_deterministic()
    device = get_device(a.allow_cpu)
    cache = test_tensors(device)
    names = a.run
    if a.all:
        names = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(RESULTS, "runs", "*", "summary.json")))
    for n in names:
        r = evaluate_run(n, device, cache, force=a.force)
        if "best" in r:
            print(f"{n:40s} test acc best {r['best']['acc']:.4f}  final {r['final']['acc']:.4f}")


if __name__ == "__main__":
    main()
