"""FedAvg (McMahan et al. 2017) written from scratch.

Server: global flat weight vector w. Each round t:
  S_t  = m clients drawn uniformly without replacement, m = max(1, floor(C*K + 1e-9))
  w_k  = LocalUpdate(k, w)              E epochs of minibatch SGD (batch B, lr) on client k's train split
  w   <- sum_{k in S_t} (n_k / sum_{j in S_t} n_j) * w_k       (results sorted by client id first)
Aggregated metrics are those of the GLOBAL model on the union of all clients' train / val splits.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import HIDDEN, IN_DIM, NUM_CLASSES, evaluate, init_weights, load_flat, make_model, sub_seed

SAMPLE_TAG = 99


def num_selected(C, K):
    """m = max(1, floor(C*K)), with a tolerance so that e.g. 0.29*100 = 28.999999999999996 gives 29."""
    if not (0 < C <= 1):
        raise ValueError(f"C must be in (0, 1], got {C}")
    return max(1, int(math.floor(C * K + 1e-9)))


def laplace_torch(shape, b, gen, device, dtype):
    u = torch.rand(shape, generator=gen, dtype=torch.float64) - 0.5
    return (-b * torch.sign(u) * torch.log1p(-2 * u.abs())).to(device=device, dtype=dtype)


def unflatten(w):
    """Views (W1, b1, W2, b2) into the flat vector, in nn.Module parameter order."""
    H, D, K = HIDDEN, IN_DIM, NUM_CLASSES
    o = np.cumsum([0, H * D, H, K * H, K])
    return w[o[0]:o[1]].view(H, D), w[o[1]:o[2]], w[o[2]:o[3]].view(K, H), w[o[3]:o[4]]


def _sgd_step_manual(Wv, xb, yb, lr):
    """One SGD step on mean cross-entropy, hand-written backprop for 784-128-62 (in place on the views).

    About 3x faster than autograd on the deepdish CPUs for this tiny model. Checked against autograd
    to float64 precision in `python -m fedl.validate --tests manual_grad` and indirectly in the
    FedAvg == centralized-GD test (whose reference uses autograd).
    """
    W1, b1, W2, b2 = Wv
    n = xb.shape[0]
    x = (1.0 - xb).reshape(n, IN_DIM)
    h = torch.relu(torch.addmm(b1, x, W1.t()))
    z = torch.addmm(b2, h, W2.t())
    logp = torch.log_softmax(z, 1)
    loss_sum = -logp.gather(1, yb[:, None]).sum()
    d = (logp.exp() - F.one_hot(yb, NUM_CLASSES).to(z.dtype)) / n
    dh = (d @ W2) * (h > 0)
    W2.sub_(lr * (d.t() @ h)); b2.sub_(lr * d.sum(0))
    W1.sub_(lr * (dh.t() @ x)); b1.sub_(lr * dh.sum(0))
    return loss_sum


def _sgd_step_autograd(model, params, xb, yb, lr):
    loss = F.cross_entropy(model(xb), yb)
    grads = torch.autograd.grad(loss, params)
    with torch.no_grad():
        for p, g in zip(params, grads):
            p.sub_(lr * g)
    return loss.detach() * len(yb)


def local_update(model, w_global, X, y, epochs, batch_size, lr, seed, fresh_b=0.0, impl="manual"):
    """Client side of FedAvg: E epochs of plain minibatch SGD starting from the global weights.

    batch_size <= 0 means full batch (one GD step per epoch, natural order -> exact GD).
    Mini-batches: a new random permutation every epoch (seeded), last batch may be smaller.
    fresh_b > 0 is the ablation "new Laplace noise every epoch" (X is then the clean data).
    Returns new flat weights and the mean training loss of the first and the last epoch
    (loss of each batch measured before its step).
    """
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    bs = n if batch_size <= 0 or batch_size >= n else batch_size
    if impl == "manual":
        w = w_global.detach().clone()
        Wv = unflatten(w)
        step = lambda xb, yb: _sgd_step_manual(Wv, xb, yb, lr)
    else:
        load_flat(model, w_global.detach().clone())
        params = list(model.parameters())
        step = lambda xb, yb: _sgd_step_autograd(model, params, xb, yb, lr)
    ep_losses = []
    with torch.no_grad() if impl == "manual" else torch.enable_grad():
        for _ in range(epochs):
            Xe = X if fresh_b <= 0 else X + laplace_torch(X.shape, fresh_b, gen, X.device, X.dtype)
            order = torch.randperm(n, generator=gen).to(X.device) if bs < n else None
            tot = torch.zeros((), device=X.device, dtype=X.dtype)
            for i in range(0, n, bs):
                if order is None:
                    xb, yb = Xe, y
                else:
                    idx = order[i:i + bs]
                    xb, yb = Xe[idx], y[idx]
                tot = tot + step(xb, yb)
            ep_losses.append(tot)
    if impl != "manual":
        w = torch.nn.utils.parameters_to_vector(params).detach().clone()
    return w, ep_losses[0].item() / n, ep_losses[-1].item() / n


class Federation:
    """Per-client tensors on the device + pooled train/val tensors for the aggregated metrics."""

    def __init__(self, split, device, dtype=torch.float32):
        self.K = len(split)
        T = lambda a, dt=dtype: torch.as_tensor(a, dtype=dt, device=device)
        self.Xtr = [T(c["Xtr"]) for c in split]
        self.ytr = [T(c["ytr"], torch.long) for c in split]
        self.Xva = [T(c["Xva"]) for c in split]
        self.yva = [T(c["yva"], torch.long) for c in split]
        self.n = np.array([len(c["ytr"]) for c in split], dtype=np.int64)
        self.n_val = np.array([len(c["yva"]) for c in split], dtype=np.int64)
        self.Xtr_all, self.ytr_all = torch.cat(self.Xtr), torch.cat(self.ytr)
        self.Xva_all, self.yva_all = torch.cat(self.Xva), torch.cat(self.yva)
        self.has_clean = "Xtr_clean" in split[0]
        if self.has_clean:   # DP runs: clean copies, only for diagnostics (never used for training)
            self.Xtr_clean = [T(c["Xtr_clean"]) for c in split]
            self.Xtr_all_clean = torch.cat(self.Xtr_clean)
            self.Xva_all_clean = torch.cat([T(c["Xva_clean"]) for c in split])
        self.device, self.dtype = device, dtype


class SequentialExecutor:
    """Runs the selected clients one after another in this process."""

    def __init__(self, fed, cfg):
        self.fed, self.cfg = fed, cfg
        self.model = make_model(fed.device, fed.dtype)

    def __call__(self, w, selected, rnd):
        out = []
        for k in selected:
            t0 = time.time()
            X = self.fed.Xtr_clean[k] if self.cfg.get("noise_mode") == "fresh" else self.fed.Xtr[k]
            wk, l0, l1 = local_update(self.model, w, X, self.fed.ytr[k], self.cfg["E"], self.cfg["B"],
                                      self.cfg["lr"], sub_seed(self.cfg["seed"], rnd, k),
                                      fresh_b=self.cfg["b"] if self.cfg.get("noise_mode") == "fresh" else 0.0)
            out.append(dict(k=int(k), w=wk, n=int(self.fed.n[k]), loss_first=l0, loss_last=l1,
                            t0=t0, t1=time.time()))
        return out

    def close(self):
        pass


def aggregate(results, weighting="samples", sort=True):
    """Weighted average of client weights. Returns (w, weights array)."""
    if sort:
        results = sorted(results, key=lambda r: r["k"])
    n = np.array([r["n"] for r in results], dtype=np.float64)
    a = n / n.sum() if weighting == "samples" else np.full(len(n), 1.0 / len(n))
    assert abs(a.sum() - 1.0) < 1e-12, f"aggregation weights sum to {a.sum()}"
    # accumulate in float64 (then cast back): averaging identical float32 models is then exact
    w = None
    for ak, r in zip(a, results):
        term = r["w"].double() * float(ak)
        w = term if w is None else w + term
    return w.to(results[0]["w"].dtype), a


def run_fedavg(cfg, fed, executor=None, log=None, trace_rounds=0, w0=None, verbose=True):
    """cfg keys: C, E, B, lr, rounds, seed, [weighting, eval_every, noise_mode, b, sort]."""
    model = make_model(fed.device, fed.dtype)
    w = init_weights(cfg["seed"], fed.device, fed.dtype) if w0 is None else w0.clone()
    executor = executor or SequentialExecutor(fed, cfg)
    rng = np.random.default_rng(sub_seed(cfg["seed"], SAMPLE_TAG))
    m = num_selected(cfg["C"], fed.K)
    rows, trace = [], []
    best = dict(val_acc=-1.0, round=0, w=w.clone())
    eval_every = cfg.get("eval_every", 1)

    def metrics(wc):
        trl, tra = evaluate(model, wc, fed.Xtr_all, fed.ytr_all)
        val, vaa = evaluate(model, wc, fed.Xva_all, fed.yva_all)
        d = dict(train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa)
        if fed.has_clean:
            d["train_acc_clean"] = evaluate(model, wc, fed.Xtr_all_clean, fed.ytr_all)[1]
            d["val_loss_clean"], d["val_acc_clean"] = evaluate(model, wc, fed.Xva_all_clean, fed.yva_all)
        return d

    row0 = dict(round=0, **metrics(w))
    rows.append(row0)
    if log:
        log(row0)
    t_start = time.time()
    for rnd in range(1, cfg["rounds"] + 1):
        sel = np.sort(rng.choice(fed.K, size=m, replace=False))
        t0 = time.time()
        res = executor(w, sel, rnd)
        t_train = time.time() - t0
        for r in res:
            r["w"] = r["w"].to(device=fed.device, dtype=fed.dtype)
        assert sorted(r["k"] for r in res) == list(sel), "executor returned the wrong clients"
        w_new, a = aggregate(res, cfg.get("weighting", "samples"), cfg.get("sort", True))
        if rnd <= trace_rounds:
            trace.append(trace_round(model, fed, w, w_new, res, a, rnd))
        if not torch.isfinite(w_new).all():   # divergence (too large lr): record it and stop, keep last finite w
            print(f"  [diverged] non-finite weights at round {rnd}", flush=True)
            rows.append(dict(round=rnd, diverged=1))
            return dict(w_final=w, w_best=best["w"], best_round=best["round"], best_val=best["val_acc"],
                        rows=rows, trace=trace, diverged_round=rnd)
        w = w_new
        if rnd % eval_every == 0 or rnd == cfg["rounds"]:
            row = dict(round=rnd, **metrics(w), weight_sum=float(a.sum()), m=len(res),
                       local_loss_first=float(np.mean([r["loss_first"] for r in res])),
                       local_loss_last=float(np.mean([r["loss_last"] for r in res])),
                       t_round=time.time() - t0, t_train=t_train, clients=" ".join(map(str, sel)))
            rows.append(row)
            if log:
                log(row)
            if row["val_acc"] > best["val_acc"]:
                best = dict(val_acc=row["val_acc"], round=rnd, w=w.clone())
            if verbose and (rnd % max(1, cfg["rounds"] // 10) == 0):
                print(f"  round {rnd:5d}  train {row['train_acc']:.4f}  val {row['val_acc']:.4f}  "
                      f"({time.time() - t_start:.0f}s)", flush=True)
    return dict(w_final=w, w_best=best["w"], best_round=best["round"], best_val=best["val_acc"],
                rows=rows, trace=trace, diverged_round=None)


@torch.no_grad()
def trace_round(model, fed, w_old, w_new, res, a, rnd):
    """Everything about one round, for the first-10-rounds trace."""
    res = sorted(res, key=lambda r: r["k"])
    deltas = torch.stack([r["w"] - w_old for r in res])
    norms = deltas.norm(dim=1)
    unit = deltas / norms[:, None].clamp_min(1e-12)
    cos = (unit @ unit.T).cpu().numpy()
    g_delta = w_new - w_old
    per = []
    for r, ak in zip(res, a):
        k = r["k"]
        before = evaluate(model, w_old, fed.Xtr[k], fed.ytr[k])
        after_local = evaluate(model, r["w"], fed.Xtr[k], fed.ytr[k])
        after_global = evaluate(model, w_new, fed.Xtr[k], fed.ytr[k])
        per.append(dict(k=k, n=r["n"], weight=float(ak), loss_before=before[0], acc_before=before[1],
                        loss_local=after_local[0], acc_local=after_local[1],
                        loss_global_after=after_global[0], acc_global_after=after_global[1],
                        n_classes=int(len(torch.unique(fed.ytr[k])))))
    gb = evaluate(model, w_old, fed.Xva_all, fed.yva_all)
    ga = evaluate(model, w_new, fed.Xva_all, fed.yva_all)
    tb = evaluate(model, w_old, fed.Xtr_all, fed.ytr_all)
    ta = evaluate(model, w_new, fed.Xtr_all, fed.ytr_all)
    mean_delta = (deltas * torch.tensor(a, device=deltas.device, dtype=deltas.dtype)[:, None]).sum(0)
    return dict(round=rnd, clients=per, weight_sum=float(np.sum(a)), update_norms=norms.cpu().tolist(),
                cos=cos.tolist(), global_update_norm=float(g_delta.norm()),
                agg_check=float((mean_delta - g_delta).abs().max()),
                train_loss_before=tb[0], train_loss_after=ta[0], val_loss_before=gb[0], val_loss_after=ga[0],
                val_acc_before=gb[1], val_acc_after=ga[1])
