"""Validation experiments. Each test writes its prediction and the measured numbers to
results/validation/<test>.json and prints a one-line verdict.

  python -m fedl.validate                       # all tests that do not need finished runs
  python -m fedl.validate --tests gd_equiv laplace
  python -m fedl.validate --tests dup_leak      # needs the ctl_nodedup_s* runs
  (--allow-cpu for a local smoke run; ray_equiv needs Ray and, on deepdish, the GPU)
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from .common import (RESULTS, ROOT, evaluate, get_device, init_weights, load_flat, make_model, predict,
                     save_json, set_deterministic, sub_seed)
from .data import duplicate_groups, get_split, img_hash, laplace_noise, load_raw, perturb, split_clients
from .fedavg import Federation, aggregate, laplace_torch, local_update, num_selected, run_fedavg

OUT = f"{RESULTS}/validation"
REGISTRY = {}


def test(fn):
    REGISTRY[fn.__name__] = fn
    return fn


def report(name, ok, **d):
    d = dict(test=name, passed=bool(ok), **d)
    save_json(d, f"{OUT}/{name}.json")
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {d.get('summary', '')}", flush=True)
    return d


_SPLIT = {}


def split_cached():
    if "s" not in _SPLIT:
        _SPLIT["s"] = get_split()[0]
    return _SPLIT["s"]


# ------------------------------------------------------------------------------------------------
@test
def gd_equiv(device):
    """FedAvg with C=1, E=1, full batch == one centralized full-batch GD step per round (float64).

    Reference: torch.optim.SGD + autograd on the pooled train set (independent of local_update).
    Negative controls: uniform weights, E=2. Prediction for E=2: deviation from 2 GD steps grows as lr^2.
    """
    dt = torch.float64
    split = split_cached()
    fed = Federation(split, device, dt)
    lr, R = 0.1, 20

    def central(w0, steps, lr_):
        m = make_model(device, dt)
        load_flat(m, w0.clone())
        opt = torch.optim.SGD(m.parameters(), lr=lr_)
        ws = []
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(m(fed.Xtr_all), fed.ytr_all).backward()
            opt.step()
            ws.append(torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone())
        return ws

    w0 = init_weights(0, device, dt)
    ref = central(w0, R, lr)
    diffs = {}
    # FedAvg, one round at a time, compared with the GD reference after every round
    w = w0.clone(); per_round = []
    for r in range(R):
        w = run_fedavg(dict(C=1.0, E=1, B=0, lr=lr, rounds=1, seed=r), fed, w0=w, verbose=False)["w_final"]
        per_round.append(float((w - ref[r]).abs().max()))
    diffs["fedavg"] = per_round
    # negative controls: they must NOT match
    out = run_fedavg(dict(C=1.0, E=1, B=0, lr=lr, rounds=1, seed=0, weighting="uniform"), fed, w0=w0, verbose=False)
    diffs["uniform_weights"] = [float((out["w_final"] - ref[0]).abs().max())]
    out = run_fedavg(dict(C=1.0, E=2, B=0, lr=lr, rounds=1, seed=0), fed, w0=w0, verbose=False)
    diffs["E2"] = [float((out["w_final"] - central(w0, 2, lr)[1]).abs().max())]
    # E=2 deviation vs lr
    lrs = [0.003, 0.01, 0.03, 0.1, 0.3]
    dev_e2 = []
    for l in lrs:
        out = run_fedavg(dict(C=1.0, E=2, B=0, lr=l, rounds=1, seed=0), fed, w0=w0, verbose=False)
        dev_e2.append(float((out["w_final"] - central(w0, 2, l)[1]).norm()))
    slope = float(np.polyfit(np.log(lrs), np.log(dev_e2), 1)[0])
    # float32 version of the main check
    fed32 = Federation(split, device, torch.float32)
    w032 = init_weights(0, device, torch.float32)
    m32 = make_model(device, torch.float32); load_flat(m32, w032.clone())
    opt = torch.optim.SGD(m32.parameters(), lr=lr); opt.zero_grad()
    F.cross_entropy(m32(fed32.Xtr_all), fed32.ytr_all).backward(); opt.step()
    ref32 = torch.nn.utils.parameters_to_vector(m32.parameters()).detach()
    out32 = run_fedavg(dict(C=1.0, E=1, B=0, lr=lr, rounds=1, seed=0), fed32, w0=w032, verbose=False)
    d32 = float((out32["w_final"] - ref32).abs().max())
    step_size = float((ref[0] - w0).abs().max())
    ok = max(diffs["fedavg"]) < 1e-12 and diffs["uniform_weights"][0] > 1e-6 and diffs["E2"][0] > 1e-6 \
        and 1.8 < slope < 2.2 and d32 < 1e-5
    return report("gd_equiv", ok,
                  prediction="max|w_fedavg - w_gd| ~1e-15 for all 20 rounds (float64), ~1e-7 (float32); "
                             "uniform weights and E=2 give clearly larger differences; E=2 deviation ~ lr^2",
                  max_abs_diff_per_round=diffs["fedavg"], max_abs_diff_uniform_weights=diffs["uniform_weights"][0],
                  max_abs_diff_E2_vs_2GDsteps=diffs["E2"][0], float32_max_abs_diff=d32,
                  first_step_max_abs_change=step_size, e2_lrs=lrs, e2_deviation_l2=dev_e2, e2_loglog_slope=slope,
                  summary=f"max diff over 20 rounds {max(diffs['fedavg']):.2e} (float64), {d32:.2e} (float32); "
                          f"uniform-w {diffs['uniform_weights'][0]:.2e}; E=2 {diffs['E2'][0]:.2e}; "
                          f"E=2 deviation slope vs lr {slope:.2f}")


@test
def subset_gd(device):
    """FedAvg (E=1, full batch) with a random subset S of clients == one GD step on the union of S's data."""
    dt = torch.float64
    fed = Federation(split_cached(), device, dt)
    w0 = init_weights(1, device, dt)
    out = run_fedavg(dict(C=0.1, E=1, B=0, lr=0.2, rounds=1, seed=3), fed, w0=w0, verbose=False, trace_rounds=1)
    sel = [c["k"] for c in out["trace"][0]["clients"]]
    X = torch.cat([fed.Xtr[k] for k in sel]); y = torch.cat([fed.ytr[k] for k in sel])
    m = make_model(device, dt); load_flat(m, w0.clone())
    g = torch.autograd.grad(F.cross_entropy(m(X), y), list(m.parameters()))
    ref = w0 - 0.2 * torch.cat([x.reshape(-1) for x in g])
    d = float((out["w_final"] - ref).abs().max())
    return report("subset_gd", d < 1e-12, prediction="~1e-15", selected=sel, max_abs_diff=d,
                  summary=f"10 random clients, max diff {d:.2e}")


@test
def manual_grad(device):
    """Hand-written backprop == autograd on real client data (float64 and float32), several E, B."""
    split = split_cached()
    out = {}
    for dt in (torch.float64, torch.float32):
        fed = Federation(split[:5], device, dt)
        m = make_model(device, dt)
        w0 = init_weights(0, device, dt)
        worst = 0.0
        for k in range(5):
            for E, B in [(1, 0), (5, 32), (3, 7)]:
                a = local_update(m, w0, fed.Xtr[k], fed.ytr[k], E, B, 0.1, 11, impl="manual")[0]
                b = local_update(m, w0, fed.Xtr[k], fed.ytr[k], E, B, 0.1, 11, impl="autograd")[0]
                worst = max(worst, float((a - b).abs().max()))
        out[str(dt)] = worst
    ok = out["torch.float64"] < 1e-12 and out["torch.float32"] < 1e-4
    return report("manual_grad", ok, prediction="float64 ~1e-15, float32 ~1e-6", max_abs_diff=out,
                  summary=f"float64 {out['torch.float64']:.2e}, float32 {out['torch.float32']:.2e}")


@test
def invariants(device):
    """lr = 0 keeps the model fixed; identical client models aggregate to themselves; weights sum to 1;
    m = floor(C*K) with tolerance; client sampler is uniform without replacement."""
    fed = Federation(split_cached(), device)
    w0 = init_weights(0, device)
    out = run_fedavg(dict(C=0.1, E=5, B=32, lr=0.0, rounds=5, seed=0), fed, w0=w0, verbose=False)
    lr0 = float((out["w_final"] - w0).abs().max())
    accs = [r["val_acc"] for r in out["rows"]]
    same, a = aggregate([dict(k=k, w=w0.clone(), n=n) for k, n in [(3, 100), (1, 250), (7, 31)]])
    idem = float((same - w0).abs().max())
    # m(C) table
    Cs = [0.001, 0.01, 0.025, 0.04, 0.07, 0.1, 0.29, 0.57, 1.0]
    table = [dict(C=C, CK=repr(C * 100), naive_int=int(C * 100), naive_ceil=math.ceil(C * 100), mine=num_selected(C, 100))
             for C in Cs]
    # sampler: 2000 rounds of C=0.1 -> each client ~200 times
    rng = np.random.default_rng(sub_seed(0, 99))
    counts = np.zeros(100)
    dup_in_round = 0
    for _ in range(2000):
        s = rng.choice(100, size=10, replace=False)
        dup_in_round += len(s) != len(set(s))
        counts[s] += 1
    chi = stats.chisquare(counts)
    ok = lr0 == 0 and len(set(accs)) == 1 and idem < 1e-6 and abs(a.sum() - 1) < 1e-12 and chi.pvalue > 0.01 \
        and dup_in_round == 0 and num_selected(0.29, 100) == 29 and num_selected(0.001, 100) == 1
    return report("invariants", ok, lr0_max_change=lr0, lr0_val_accs=accs, identical_models_agg_diff=idem,
                  m_table=table, sampler_counts_min=counts.min(), sampler_counts_max=counts.max(),
                  sampler_expected=200, sampler_chi2_p=chi.pvalue, duplicates_within_round=dup_in_round,
                  prediction="lr=0: no change, constant metrics; identical models -> same model; "
                             "participation counts consistent with uniform (chi^2 p > 0.01)",
                  summary=f"lr=0 change {lr0}; idempotence {idem:.1e}; sampler chi2 p={chi.pvalue:.2f}; "
                          f"int(0.29*100)={int(0.29 * 100)} vs mine {num_selected(0.29, 100)}")


@test
def laplace(device):
    """The injected noise has Laplace(0,b) statistics; it is drawn once and is fixed for the whole run."""
    split = split_cached()
    res = []
    for b in [0.05, 0.3, 1.0]:
        noisy = perturb(split, b, seed=0)
        e = np.concatenate([(c["Xtr"] - c["Xtr_clean"]).ravel() for c in noisy]).astype(np.float64)
        sub = np.random.default_rng(0).choice(e, 200000, replace=False)
        ks_lap = stats.kstest(sub, "laplace", args=(0, b))
        ks_norm = stats.kstest(sub, "norm", args=(0, math.sqrt(2) * b))
        img = (noisy[0]["Xtr"] - noisy[0]["Xtr_clean"])
        corr = float(np.corrcoef(img[:, :, :-1].ravel(), img[:, :, 1:].ravel())[0, 1])
        e2 = (perturb(split[:2], b, seed=1)[0]["Xtr"] - split[0]["Xtr"]).ravel()
        cross_seed_corr = float(np.corrcoef(e2, (noisy[0]["Xtr"] - noisy[0]["Xtr_clean"]).ravel())[0, 1])
        again = perturb(split[:1], b, seed=0)[0]["Xtr"]
        tor = laplace_torch((200000,), b, torch.Generator().manual_seed(0), "cpu", torch.float64).numpy()
        res.append(dict(b=b, n=len(e), mean=float(e.mean()), std=float(e.std()), std_expected=math.sqrt(2) * b,
                        mean_abs=float(np.abs(e).mean()), mean_abs_expected=b,
                        excess_kurtosis=float(stats.kurtosis(e)), excess_kurtosis_expected=3.0,
                        ks_laplace_stat=ks_lap.statistic, ks_laplace_p=ks_lap.pvalue,
                        ks_normal_same_std_stat=ks_norm.statistic, ks_normal_p=ks_norm.pvalue,
                        neighbour_pixel_corr=corr, corr_with_other_seed=cross_seed_corr,
                        same_seed_identical=bool(np.array_equal(again, noisy[0]["Xtr"])),
                        torch_sampler_std=float(tor.std()), torch_sampler_mean_abs=float(np.abs(tor).mean())))
    # fixed across rounds: hash of a client's training tensor before and after 30 rounds of training
    noisy = perturb(split, 0.3, seed=0)
    fed = Federation(noisy, device)
    h0 = img_hash(fed.Xtr[5].cpu().numpy())
    run_fedavg(dict(C=0.1, E=2, B=32, lr=0.1, rounds=30, seed=0), fed, verbose=False)
    h1 = img_hash(fed.Xtr[5].cpu().numpy())
    ok = all(abs(r["std"] / r["std_expected"] - 1) < 0.01 and abs(r["mean_abs"] / b - 1) < 0.01 and r["ks_laplace_p"] > 0.001
             and r["ks_normal_p"] < 1e-6 and abs(r["neighbour_pixel_corr"]) < 0.01 and r["same_seed_identical"]
             for r, b in zip(res, [0.05, 0.3, 1.0])) and h0 == h1
    return report("laplace", ok, per_b=res, data_hash_round0=h0, data_hash_round30=h1,
                  prediction="std = sqrt(2) b, E|e| = b, excess kurtosis 3, KS accepts Laplace and rejects a "
                             "Gaussian of equal std, no pixel correlation; same data tensor before/after training",
                  summary="; ".join(f"b={r['b']}: std {r['std']:.4f} (exp {r['std_expected']:.4f}), kurt "
                                    f"{r['excess_kurtosis']:.2f}, KS-Lap p={r['ks_laplace_p']:.2f}, "
                                    f"KS-Normal p={r['ks_normal_p']:.1e}" for r in res))


@test
def clip_bias(device):
    """Clipping X' to [0,1]: background (X=1) mean -> 1 - b/2, ink (X=0) mean -> b/2 (closed form)."""
    split = split_cached()
    X = np.concatenate([c["Xtr"] for c in split[:20]])
    rows = []
    for b in [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]:
        Xn = X + laplace_noise(np.random.default_rng(0), b, X.shape)
        Xc = np.clip(Xn, 0, 1)
        bg, ink = X == 1.0, X == 0.0
        # closed forms for clip(x+e) with e ~ Lap(b): E = x + (b/2)(e^{-x/b} - e^{-(1-x)/b})
        f = lambda x: x + b / 2 * (np.exp(-x / b) - np.exp(-(1 - x) / b))
        contrast_clean = 1.0
        rows.append(dict(b=b, bg_mean_clipped=float(Xc[bg].mean()), bg_expected=float(f(1.0)),
                         ink_mean_clipped=float(Xc[ink].mean()), ink_expected=float(f(0.0)),
                         bg_mean_unclipped=float(Xn[bg].mean()), ink_mean_unclipped=float(Xn[ink].mean()),
                         contrast_clipped=float(Xc[bg].mean() - Xc[ink].mean()), contrast_clean=contrast_clean,
                         std_bg_clipped=float(Xc[bg].std()), std_bg_unclipped=float(Xn[bg].std()),
                         frac_pixels_clipped=float(((Xn < 0) | (Xn > 1)).mean())))
    ok = all(abs(r["bg_mean_clipped"] - r["bg_expected"]) < 2e-3 and abs(r["ink_mean_clipped"] - r["ink_expected"]) < 5e-3
             and abs(r["bg_mean_unclipped"] - 1) < 5e-3 for r in rows)
    return report("clip_bias", ok, rows=rows,
                  prediction="clipped background mean = 1 - b/2 (+ tiny term), ink = b/2; unclipped means unchanged",
                  summary="; ".join(f"b={r['b']}: bg {r['bg_mean_clipped']:.4f} (exp {r['bg_expected']:.4f}), "
                                    f"ink {r['ink_mean_clipped']:.4f} (exp {r['ink_expected']:.4f})" for r in rows))


@test
def b_zero(device):
    """b = 0 is bit-identical to the no-noise run; b = 1e-4 is almost the same."""
    from .train import build_split, DEFAULTS
    base = dict(DEFAULTS, C=0.1, E=5, B=32, lr=0.1, rounds=40, seed=0)
    outs = {}
    for b in [None, 0.0, 1e-4]:
        cfg = dict(base, b=0.0 if b is None else b)
        sp = build_split(cfg) if b is not None else split_cached()
        outs[str(b)] = run_fedavg(cfg, Federation(sp, device), verbose=False)
    d0 = float((outs["None"]["w_final"] - outs["0.0"]["w_final"]).abs().max())
    d1 = float((outs["None"]["w_final"] - outs["0.0001"]["w_final"]).abs().max())
    acc = {k: v["rows"][-1]["val_acc"] for k, v in outs.items()}
    ok = d0 == 0.0 and abs(acc["None"] - acc["0.0001"]) < 0.01
    return report("b_zero", ok, max_abs_diff_b0=d0, max_abs_diff_b1em4=d1, val_acc=acc,
                  prediction="b=0: identical weights (diff exactly 0); b=1e-4: val acc within 1 pp",
                  summary=f"b=0 diff {d0}; b=1e-4 diff {d1:.2e}; val acc {acc}")


@test
def order_sensitivity(device):
    """Why results are sorted by client id: float32 sums depend on order."""
    fed = Federation(split_cached(), device)
    from .fedavg import SequentialExecutor
    cfg = dict(C=0.1, E=5, B=32, lr=0.1, seed=0)
    w0 = init_weights(0, device)
    res = SequentialExecutor(fed, cfg)(w0, np.arange(0, 100, 10), 1)
    a, _ = aggregate(res, sort=True)
    b, _ = aggregate(list(reversed(res)), sort=False)
    c, _ = aggregate(list(reversed(res)), sort=True)
    d_rev, d_sorted = float((a - b).abs().max()), float((a - c).abs().max())
    return report("order_sensitivity", d_sorted == 0.0, diff_unsorted_reverse=d_rev, diff_sorted=d_sorted,
                  prediction="reverse order without sorting differs by ~1e-8 (float32 rounding); after sorting: 0",
                  summary=f"reverse order {d_rev:.2e}; sorted {d_sorted}")


@test
def ray_equiv(device):
    """Ray actors vs sequential, same seed, 15 rounds: identical weights every round; 4 actors alive."""
    from .ray_runner import RayExecutor
    split = split_cached()
    fed = Federation(split, device)
    cfg = dict(C=0.04, E=5, B=32, lr=0.1, rounds=15, seed=7)
    ex = RayExecutor(split, cfg, use_gpu=device.type == "cuda", m=4, count_actors=True)
    t = time.time(); r_ray = run_fedavg(cfg, fed, executor=ex, verbose=False); t_ray = time.time() - t
    t = time.time(); r_seq = run_fedavg(cfg, fed, verbose=False); t_seq = time.time() - t
    log = ex.log
    ex.close()
    d = float((r_ray["w_final"] - r_seq["w_final"]).abs().max())
    acc_d = max(abs(a["val_acc"] - b["val_acc"]) for a, b in zip(r_ray["rows"], r_seq["rows"]))
    alive_during = [l["alive_during"] for l in log]; alive_before = [l["alive_before"] for l in log]
    pids = [sorted(c["pid"] for c in l["clients"]) for l in log]
    distinct_pids_per_round = [len(set(p)) for p in pids]
    pid_reuse = len(set(sum(pids, []))) < sum(len(p) for p in pids)
    ok = d == 0.0 and acc_d == 0.0 and all(a == 4 for a in alive_during)
    return report("ray_equiv", ok, max_abs_weight_diff=d, max_val_acc_diff=acc_d, alive_before=alive_before,
                  alive_during=alive_during, distinct_pids_per_round=distinct_pids_per_round,
                  any_pid_reused_across_rounds=pid_reuse, seconds_ray=t_ray, seconds_seq=t_seq,
                  gpus=[[c["gpu"] for c in l["clients"]] for l in log[:2]],
                  prediction="weights bit-identical (diff 0); exactly 4 ClientActors alive during a round, "
                             "0 before the next round starts",
                  summary=f"weight diff {d}; alive during {set(alive_during)}, before {set(alive_before)}; "
                          f"Ray {t_ray:.0f}s vs seq {t_seq:.0f}s for 15 rounds")


@test
def overfit_one_client(device):
    """Capacity / optimiser check: one client alone, many local epochs -> train acc near 100%, val far lower."""
    split = split_cached()
    fed = Federation(split[:3], device)
    m = make_model(device)
    curves = {}
    for lr in (0.1, 1.0):
        for k in range(3):
            w = init_weights(0, device)
            curve = []
            for e in range(600):
                w, _, _ = local_update(m, w, fed.Xtr[k], fed.ytr[k], 1, 32, lr, sub_seed(0, e))
                if (e + 1) % 50 == 0:
                    curve.append(dict(epoch=e + 1, train=evaluate(m, w, fed.Xtr[k], fed.ytr[k])[1],
                                      train_loss=evaluate(m, w, fed.Xtr[k], fed.ytr[k])[0],
                                      val=evaluate(m, w, fed.Xva[k], fed.yva[k])[1]))
            curves[f"lr{lr}_client{k}"] = curve
    final = {k: v[-1]["train"] for k, v in curves.items()}
    ok = max(final.values()) > 0.99
    return report("overfit_one_client", ok, curves=curves, final_train=final, n_train=fed.n[:3].tolist(),
                  prediction="train acc -> ~1.0 (108k parameters vs ~265 images); own val much lower",
                  summary="final train acc " + ", ".join(f"{k}: {v:.3f}" for k, v in final.items()))


@test
def reid_attack(device):
    """Empirical privacy: an attacker who knows all clean training images gets X' of one of them and
    guesses which one by nearest neighbour in L1 (the Laplace maximum-likelihood rule).
    Success rate vs b, and vs the number k of independent noisy copies at b = 1 (fresh-noise-per-epoch case)."""
    clients, _ = load_raw()
    pool = torch.as_tensor(np.concatenate([X for X, _ in clients]).reshape(-1, 784), device=device)
    N = len(pool)
    rng = np.random.default_rng(0)
    q = rng.choice(N, 1000, replace=False)

    def success(b, k=1):
        Xq = pool[q].cpu().numpy()
        noisy = np.mean([Xq + laplace_noise(rng, b, Xq.shape) for _ in range(k)], 0) if b > 0 else Xq
        nq = torch.as_tensor(noisy, device=device)
        hits = 0
        for i in range(0, len(q), 100):
            dmat = torch.cdist(nq[i:i + 100], pool, p=1)
            hits += (dmat.argmin(1).cpu().numpy() == q[i:i + 100]).sum()
        return hits / len(q)

    bs = [0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    by_b = [dict(b=b, success=float(success(b)), eps_pixel=(1 / b if b else None), eps_image=(784 / b if b else None))
            for b in bs]
    ks = [1, 2, 5, 10, 25, 50]
    by_k = [dict(k=k, success=float(success(2.0, k))) for k in ks]
    ok = by_b[0]["success"] > 0.9 and by_b[-1]["success"] < by_b[1]["success"] and by_k[-1]["success"] > by_k[0]["success"]
    return report("reid_attack", ok, n_pool=N, n_queries=len(q), chance=1 / N, by_b=by_b, by_k_at_b2=by_k,
                  prediction="near 1 for small b (exact duplicates make b=0 slightly < 1); falls with b but stays far "
                             "above chance (1/N) even at b=1 because 784 pixels add up; averaging k fresh copies "
                             "shrinks the noise std by sqrt(k) and the attack gets better",
                  summary="; ".join(f"b={r['b']}: {r['success']:.3f}" for r in by_b) + " | b=2, k copies: " +
                          ", ".join(f"k={r['k']}: {r['success']:.3f}" for r in by_k))


@test
def ray_full_equiv(device):
    """Needs runs ray_C0.04_s0 and seq_C0.04_s0 (same host, same GPU model): final/best weights and every
    logged metric of the 1000-round Ray run equal those of the sequential run with the same seed."""
    import csv
    import os
    out = {}
    for which in ("final", "best"):
        a = os.path.join(ROOT, "checkpoints", "ray_C0.04_s0", f"{which}.pt")
        b = os.path.join(ROOT, "checkpoints", "seq_C0.04_s0", f"{which}.pt")
        if not (os.path.exists(a) and os.path.exists(b)):
            return report("ray_full_equiv", False, summary="missing checkpoints")
        out[f"{which}_max_abs_diff"] = float((torch.load(a) - torch.load(b)).abs().max())
    ra = list(csv.DictReader(open(f"{RESULTS}/runs/ray_C0.04_s0/metrics.csv")))
    rb = list(csv.DictReader(open(f"{RESULTS}/runs/seq_C0.04_s0/metrics.csv")))
    keys = ["train_loss", "train_acc", "val_loss", "val_acc", "clients"]
    mism = sum(any(x[k] != y[k] for k in keys) for x, y in zip(ra, rb))
    out.update(rounds_compared=len(ra), rows_with_any_difference=mism, same_length=len(ra) == len(rb),
               gpu_ray=json.load(open(f"{RESULTS}/runs/ray_C0.04_s0/config.json"))["gpu"],
               gpu_seq=json.load(open(f"{RESULTS}/runs/seq_C0.04_s0/config.json"))["gpu"])
    ok = out["final_max_abs_diff"] == 0 and mism == 0 and out["same_length"]
    return report("ray_full_equiv", ok, prediction="0 difference in weights and in every logged metric", **out,
                  summary=f"{len(ra)} logged rounds, {mism} rows differ, final weight diff {out['final_max_abs_diff']}")


@test
def dup_leak(device):
    """Needs runs ctl_nodedup_s0/1. Without dedup, val images whose exact copy sits in the same client's
    train split are predicted far more often correctly than other val images."""
    import os
    clients, _ = load_raw()
    split = split_clients(clients)
    hashes_tr = [{img_hash(x) for x in c["Xtr"]} for c in split]
    straddle = [np.array([img_hash(x) in hashes_tr[k] for x in c["Xva"]]) for k, c in enumerate(split)]
    fed = Federation(split, device)
    m = make_model(device)
    out = dict(n_straddling=int(sum(s.sum() for s in straddle)), n_val=int(sum(len(s) for s in straddle)),
               expected_straddling=81 * 2 * 0.8 * 0.2)
    for s in [0, 1]:
        p = os.path.join(ROOT, "checkpoints", f"ctl_nodedup_s{s}", "final.pt")
        if not os.path.exists(p):
            return report("dup_leak", False, summary="missing checkpoint " + p)
        w = torch.load(p, map_location=device)
        corr = np.concatenate([(predict(m, w, fed.Xva[k]) == fed.yva[k]).cpu().numpy() for k in range(fed.K)])
        st = np.concatenate(straddle)
        out[f"seed{s}"] = dict(acc_straddling=float(corr[st].mean()), acc_other=float(corr[~st].mean()),
                               acc_all=float(corr.mean()), inflation_pp=float(100 * (corr.mean() - corr[~st].mean())))
    ok = all(out[f"seed{s}"]["acc_straddling"] > out[f"seed{s}"]["acc_other"] for s in [0, 1])
    return report("dup_leak", ok, prediction="straddling val images ~100% correct vs ~75% for the rest; total "
                                             "val inflation small (~0.1 pp) because only ~26 of 6.3k images",
                  **out, summary=f"{out['n_straddling']} straddling val images; seed0 acc straddling "
                                 f"{out['seed0']['acc_straddling']:.3f} vs other {out['seed0']['acc_other']:.3f}")


DEFAULT_TESTS = ["gd_equiv", "subset_gd", "manual_grad", "invariants", "laplace", "clip_bias", "b_zero",
                 "order_sensitivity", "overfit_one_client", "reid_attack", "ray_equiv"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tests", nargs="*", default=DEFAULT_TESTS)
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    set_deterministic()
    device = get_device(a.allow_cpu)
    for t in a.tests:
        t0 = time.time()
        REGISTRY[t](device)
        print(f"    ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
