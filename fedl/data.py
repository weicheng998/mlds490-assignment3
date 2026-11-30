"""Data: loading, de-duplication, per-client 80/20 split, re-partitioning, Laplace perturbation.

All images stay in the handout's orientation (background 1.0). The model inverts them itself.
"""
import hashlib
import os
from collections import defaultdict

import numpy as np

from .common import DATA_DIR, sub_seed

SPLIT_SEED = 20260   # the 80/20 split is part of the problem definition: fixed for every run
NOISE_TAG = 777      # separates the noise RNG stream from everything else


def load_train(data_dir=DATA_DIR):
    """-> list of 100 clients (X float32 [n,28,28], y int64 [n]). Does not touch the test file."""
    tr = np.load(os.path.join(data_dir, "train_data.npy"), allow_pickle=True)
    return [(np.asarray(c["images"], dtype=np.float32), np.asarray(c["labels"], dtype=np.int64)) for c in tr]


def load_raw(data_dir=DATA_DIR):
    """-> clients, (X_test, y_test). Only for fedl.evaluate (test accuracy) and fedl.datastats (description)."""
    te = np.load(os.path.join(data_dir, "test_data.npy"), allow_pickle=True)
    test = (np.asarray(te[0]["images"], dtype=np.float32), np.asarray(te[0]["labels"], dtype=np.int64))
    return load_train(data_dir), test


def img_hash(x):
    return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()


def duplicate_groups(clients):
    """Groups of exact-duplicate train images, each as a list of (client, local index)."""
    d = defaultdict(list)
    for k, (X, _) in enumerate(clients):
        for i, x in enumerate(X):
            d[img_hash(x)].append((k, i))
    return [g for g in d.values() if len(g) > 1]


def dedup(clients):
    """Remove every exact duplicate except its first occurrence (client order, then index order)."""
    drop = defaultdict(set)
    for g in duplicate_groups(clients):
        for k, i in g[1:]:
            drop[k].add(i)
    out = []
    for k, (X, y) in enumerate(clients):
        keep = np.array([i for i in range(len(y)) if i not in drop[k]], dtype=np.int64)
        out.append((X[keep], y[keep]))
    return out, sum(len(v) for v in drop.values())


def split_clients(clients, val_frac=0.2, seed=SPLIT_SEED):
    """Per-client random split. n_val = round(val_frac * n_k). Returns list of dicts with indices kept too."""
    out = []
    for k, (X, y) in enumerate(clients):
        rng = np.random.default_rng(sub_seed(seed, k))
        n = len(y)
        n_val = int(round(val_frac * n))
        perm = rng.permutation(n)
        va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
        out.append(dict(Xtr=X[tr], ytr=y[tr], Xva=X[va], yva=y[va], idx_tr=tr, idx_va=va))
    return out


def get_split(dedup_data=True, data_dir=DATA_DIR):
    clients = load_train(data_dir)
    removed = 0
    if dedup_data:
        clients, removed = dedup(clients)
    return split_clients(clients), removed


def _reassign(Xs, ys, sizes, order):
    X, y = np.concatenate(Xs)[order], np.concatenate(ys)[order]
    cuts = np.concatenate([[0], np.cumsum(sizes)])
    return [(X[cuts[k]:cuts[k + 1]], y[cuts[k]:cuts[k + 1]]) for k in range(len(sizes))]


def repartition(split, mode, seed=0):
    """Change the problem structure while keeping the pooled train and pooled val sets identical.

    natural      : the users' own data (default).
    pooled       : a single client with everything (centralized training baseline).
    iid          : pooled train shuffled and dealt back with the same client sizes.
    pathological : pooled train sorted by label, cut into 2K shards, every client gets 2 shards
                   (McMahan et al. 2017) -> ~2 classes per client.
    Val is re-dealt IID in both cases (it does not affect training; aggregated val is the same pool).
    """
    if mode == "natural":
        return split
    if mode == "pooled":   # centralized baseline: one "client" holding all train data
        cat = lambda key: np.concatenate([c[key] for c in split])
        return [dict(Xtr=cat("Xtr"), ytr=cat("ytr"), Xva=cat("Xva"), yva=cat("yva"))]
    rng = np.random.default_rng(sub_seed(seed, 4242))
    K = len(split)
    tr_sizes = [len(c["ytr"]) for c in split]
    va_sizes = [len(c["yva"]) for c in split]
    Xtr = [c["Xtr"] for c in split]; ytr = [c["ytr"] for c in split]
    if mode == "iid":
        tr = _reassign(Xtr, ytr, tr_sizes, rng.permutation(sum(tr_sizes)))
    elif mode == "pathological":
        yall = np.concatenate(ytr)
        order = np.argsort(yall, kind="stable")
        n = len(order)
        shards = np.array_split(order, 2 * K)
        sp = rng.permutation(2 * K)
        new_order = np.concatenate([np.concatenate([shards[sp[2 * k]], shards[sp[2 * k + 1]]]) for k in range(K)])
        sizes = [len(shards[sp[2 * k]]) + len(shards[sp[2 * k + 1]]) for k in range(K)]
        assert sum(sizes) == n
        tr = _reassign(Xtr, ytr, sizes, new_order)
    else:
        raise ValueError(mode)
    va = _reassign([c["Xva"] for c in split], [c["yva"] for c in split], va_sizes,
                   rng.permutation(sum(va_sizes)))
    return [dict(Xtr=tr[k][0], ytr=tr[k][1], Xva=va[k][0], yva=va[k][1]) for k in range(K)]


def laplace_noise(rng, b, shape):
    return rng.laplace(0.0, b, size=shape).astype(np.float32)


def perturb(split, b, seed, clip=False):
    """Laplace mechanism X' = X + Lap(0, b), drawn ONCE per client dataset (train and val split).

    Each client has its own noise stream (seed, NOISE_TAG, client), separate from the training RNG,
    so b = 0 leaves every other random number unchanged. Clipping to [0,1] is optional (post-processing).
    """
    if b == 0:
        return split
    out = []
    for k, c in enumerate(split):
        rng = np.random.default_rng(sub_seed(seed, NOISE_TAG, k))
        Xtr = c["Xtr"] + laplace_noise(rng, b, c["Xtr"].shape)
        Xva = c["Xva"] + laplace_noise(rng, b, c["Xva"].shape)
        if clip:
            Xtr, Xva = np.clip(Xtr, 0, 1), np.clip(Xva, 0, 1)
        d = dict(c)
        d.update(Xtr=Xtr, Xva=Xva, Xtr_clean=c["Xtr"], Xva_clean=c["Xva"])
        out.append(d)
    return out
