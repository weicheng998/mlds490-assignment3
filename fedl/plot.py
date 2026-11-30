"""All figures (results/figures/*.png) and every reported number (results/summary.json).

  python -m fedl.plot          (CPU only; reads results/ — run scripts/sync_down.sh first)
Missing groups are skipped with a warning, so it works on partial results.
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from viz import plt, BLUE, ORANGE, AQUA, YELLOW, GRAY, INK, INK2  # noqa: E402

from .common import RESULTS, save_json

RUNS = f"{RESULTS}/runs"
FIG = f"{RESULTS}/figures"
PURPLE, RED = "#7c4dbe", "#c8283c"
PALETTE = [BLUE, ORANGE, AQUA, YELLOW, PURPLE, RED, GRAY, INK]
S = {}


def warn(msg):
    print("[skip]", msg)


def rows(name):
    p = f"{RUNS}/{name}/metrics.csv"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rr = list(csv.DictReader(f))
    out = {}
    for k in rr[0]:
        if k == "clients":
            out[k] = [r[k] for r in rr]
            continue
        out[k] = np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rr])
    return out


def js(path):
    return json.load(open(path)) if os.path.exists(path) else None


def summ(name):
    return js(f"{RUNS}/{name}/summary.json")


def test(name):
    return js(f"{RUNS}/{name}/test.json")


def cfg(name):
    return js(f"{RUNS}/{name}/config.json")


def ms(v):
    v = [x for x in v if x is not None]
    return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v),
                values=[float(x) for x in v]) if v else None


def band(ax, x, ys, color, label, lw=1.6, alpha=0.18):
    ys = np.array(ys)
    m = ys.mean(0)
    ax.plot(x, m, color=color, lw=lw, label=label)
    if len(ys) > 1:
        ax.fill_between(x, ys.min(0), ys.max(0), color=color, alpha=alpha, lw=0)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)


def smooth(y, k=10):
    if k <= 1:
        return y
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.concatenate([np.full(k - 1, np.nan), c])


# ================================================================================================ lr
def fig_lr():
    names = sorted(glob.glob(f"{RUNS}/lr*_s*"))
    if not names:
        return warn("lr")
    lrs = sorted({cfg(os.path.basename(n))["lr"] for n in names})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    table = {}
    for i, lr in enumerate(lrs):
        rs = [rows(f"lr{lr}_s{s}") for s in (0, 1)]
        rs = [r for r in rs if r is not None]
        sm = [summ(f"lr{lr}_s{s}") for s in (0, 1)]
        sm = [x for x in sm if x]
        div = [x.get("diverged_round") for x in sm]
        n = min(len(r["round"]) for r in rs)
        band(ax[0], rs[0]["round"][:n], [r["val_acc"][:n] for r in rs], PALETTE[i % 8], f"lr={lr}")
        table[str(lr)] = dict(tail20_val=ms([x["tail20_val_acc"] if not x.get("diverged_round") else None for x in sm]),
                              tail20_train=ms([x["tail20_train_acc"] if not x.get("diverged_round") else None for x in sm]),
                              diverged=div)
    ax[0].set_xlabel("communication round"); ax[0].set_ylabel("aggregated val accuracy")
    ax[0].set_ylim(0, 0.9); ax[0].legend(fontsize=8, ncol=2); ax[0].set_title("C=0.1, E=5, B=32, 2 seeds (band = min-max)")
    ok = [lr for lr in lrs if table[str(lr)]["tail20_val"]]
    ax[1].errorbar(ok, [table[str(l)]["tail20_val"]["mean"] for l in ok], [table[str(l)]["tail20_val"]["std"] for l in ok],
                   marker="o", color=BLUE, label="val (last 20 rounds)", capsize=3)
    ax[1].errorbar(ok, [table[str(l)]["tail20_train"]["mean"] for l in ok], [table[str(l)]["tail20_train"]["std"] for l in ok],
                   marker="s", color=ORANGE, label="train (last 20 rounds)", capsize=3)
    ax[1].set_xscale("log"); ax[1].set_xlabel("learning rate"); ax[1].set_ylabel("accuracy after 1000 rounds")
    ax[1].legend(fontsize=8); ax[1].set_title("learning-rate sweep")
    save(fig, "p1_lr_sweep")
    S["lr_sweep"] = table


# ================================================================================================ main
def fig_main():
    seeds = [s for s in range(5) if rows(f"final_s{s}") is not None]
    if not seeds:
        return warn("final")
    rs = [rows(f"final_s{s}") for s in seeds]
    x = rs[0]["round"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    band(ax[0], x, [r["train_loss"] for r in rs], BLUE, "train (aggregated)")
    band(ax[0], x, [r["val_loss"] for r in rs], ORANGE, "validation (aggregated)")
    ax[0].set_ylabel("cross-entropy loss"); ax[0].set_ylim(0, 2.5)
    band(ax[1], x, [r["train_acc"] for r in rs], BLUE, "train (aggregated)")
    band(ax[1], x, [r["val_acc"] for r in rs], ORANGE, "validation (aggregated)")
    ax[1].set_ylabel("accuracy"); ax[1].set_ylim(0, 1)
    maj = js(f"{RESULTS}/baselines/majority.json")
    if maj:
        ax[1].axhline(maj["val_acc"], color=GRAY, ls=":", lw=1, label=f"majority class ({maj['val_acc']:.3f})")
    for a in ax:
        a.set_xlabel("communication round"); a.legend(fontsize=8)
    c = cfg("final_s0")
    fig.suptitle(f"FedAvg, global model, C={c['C']} (m={c['m']}), E={c['E']}, B={c['B']}, lr={c['lr']}; "
                 f"{len(seeds)} seeds (line = mean, band = min-max)", fontsize=10)
    save(fig, "p1_main_curves")
    te = [test(f"final_s{s}") for s in seeds]
    sm = [summ(f"final_s{s}") for s in seeds]
    S["final"] = dict(cfg=dict(C=c["C"], E=c["E"], B=c["B"], lr=c["lr"], rounds=c["rounds"], m=c["m"]),
                      seeds=seeds,
                      test_acc_best=ms([t["best"]["acc"] for t in te if t]),
                      test_acc_final=ms([t["final"]["acc"] for t in te if t]),
                      test_acc_best_no_overlap=ms([t["best"]["acc_no_overlap"] for t in te if t]),
                      test_acc_best_overlap=ms([t["best"]["acc_overlap"] for t in te if t]),
                      test_loss_best=ms([t["best"]["loss"] for t in te if t]),
                      best_val=ms([x["best_val_acc"] for x in sm]), best_round=ms([x["best_round"] for x in sm]),
                      final_val=ms([x["final"]["val_acc"] for x in sm]), final_train=ms([x["final"]["train_acc"] for x in sm]),
                      final_val_loss=ms([x["final"]["val_loss"] for x in sm]),
                      final_train_loss=ms([x["final"]["train_loss"] for x in sm]),
                      min_val_loss_round=ms([float(r["round"][np.nanargmin(r["val_loss"])]) for r in rs]),
                      seconds=ms([x["seconds"] for x in sm]))
    # per-class test accuracy (non-standard: which characters are hard)
    if te[0]:
        pc = np.nanmean([[np.nan if v is None else v for v in t["best"]["per_class"]] for t in te if t], 0)
        import string
        chars = list(string.digits + string.ascii_uppercase + string.ascii_lowercase)
        fig, ax = plt.subplots(figsize=(10, 2.8))
        cols = [BLUE] * 10 + [ORANGE] * 26 + [AQUA] * 26
        ax.bar(range(62), pc, color=cols)
        ax.set_xticks(range(62)); ax.set_xticklabels(chars, fontsize=7)
        ax.set_ylabel("test accuracy"); ax.set_title("Per-class test accuracy of the chosen model (mean of seeds)")
        save(fig, "p1_per_class")
        worst = np.argsort(pc)[:8]
        S["final"]["worst_classes"] = [dict(c=chars[i], acc=float(pc[i])) for i in worst]
        S["final"]["best_classes"] = [dict(c=chars[i], acc=float(pc[i])) for i in np.argsort(pc)[::-1][:5]]
        S["final"]["digit_acc"] = float(np.mean(pc[:10])); S["final"]["upper_acc"] = float(np.mean(pc[10:36]))
        S["final"]["lower_acc"] = float(np.mean(pc[36:]))


# ================================================================================================ grid
def fig_grid():
    Cs, Es = [0.02, 0.05, 0.1], [1, 5, 10, 20]
    have = [(C, E) for C in Cs for E in Es if summ(f"grid_C{C}_E{E}_s0")]
    if not have:
        return warn("grid")
    T = {}
    for C in Cs:
        for E in Es:
            sm = [summ(f"grid_C{C}_E{E}_s{s}") for s in range(3)]
            sm = [x for x in sm if x]
            if sm:
                rr = [rows(f"grid_C{C}_E{E}_s{s}") for s in range(3)]
                rr = [r for r in rr if r is not None]

                def reach(r, thr):
                    i = np.where(r["val_acc"] >= thr)[0]
                    return float(r["round"][i[0]]) if len(i) else None
                T[f"C={C},E={E}"] = dict(val_at_50=ms([float(r["val_acc"][50]) for r in rr]),
                                         val_at_100=ms([float(r["val_acc"][100]) for r in rr]),
                                         val_at_200=ms([float(r["val_acc"][200]) for r in rr]),
                                         rounds_to_075=ms([reach(r, 0.75) for r in rr]),
                                         rounds_to_080=ms([reach(r, 0.80) for r in rr]),
                                         val=ms([x["tail20_val_acc"] for x in sm]), train=ms([x["tail20_train_acc"] for x in sm]),
                                         best_val=ms([x["best_val_acc"] for x in sm]),
                                         gap=ms([x["tail20_train_acc"] - x["tail20_val_acc"] for x in sm]),
                                         seconds=ms([x["seconds"] for x in sm]))
    S["grid"] = T
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    for j, (key, title) in enumerate([("val", "validation accuracy"), ("train", "training accuracy"), ("gap", "train - val gap")]):
        M = np.full((len(Cs), len(Es)), np.nan)
        for a, C in enumerate(Cs):
            for b, E in enumerate(Es):
                if f"C={C},E={E}" in T:
                    M[a, b] = T[f"C={C},E={E}"][key]["mean"]
        im = ax[j].imshow(M, cmap="viridis", aspect="auto")
        for a in range(len(Cs)):
            for b in range(len(Es)):
                if not np.isnan(M[a, b]):
                    sd = T[f"C={Cs[a]},E={Es[b]}"][key]["std"]
                    ax[j].text(b, a, f"{M[a, b]:.3f}\n±{sd:.3f}", ha="center", va="center", fontsize=7,
                               color="white" if M[a, b] < np.nanmean(M) else "black")
        ax[j].set_xticks(range(len(Es))); ax[j].set_xticklabels(Es); ax[j].set_xlabel("local epochs E")
        ax[j].set_yticks(range(len(Cs))); ax[j].set_yticklabels([f"{C} (m={int(round(C * 100))})" for C in Cs])
        ax[j].set_ylabel("C"); ax[j].set_title(title + " (last 20 of 1000 rounds)", fontsize=9); ax[j].grid(False)
    save(fig, "p1_grid_heatmap")
    # curves: E at C=0.1 and C at E=5
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharey="row")
    for i, E in enumerate(Es):
        rs = [rows(f"grid_C0.1_E{E}_s{s}") for s in range(3)]
        rs = [r for r in rs if r is not None]
        if rs:
            band(ax[0, 0], rs[0]["round"], [r["val_acc"] for r in rs], PALETTE[i], f"E={E}")
            band(ax[1, 0], rs[0]["round"], [r["train_acc"] for r in rs], PALETTE[i], f"E={E}")
    for i, C in enumerate(Cs):
        rs = [rows(f"grid_C{C}_E5_s{s}") for s in range(3)]
        rs = [r for r in rs if r is not None]
        if rs:
            band(ax[0, 1], rs[0]["round"], [r["val_acc"] for r in rs], PALETTE[i], f"C={C}")
            band(ax[1, 1], rs[0]["round"], [r["train_acc"] for r in rs], PALETTE[i], f"C={C}")
    ax[0, 0].set_title("C = 0.1, different E"); ax[0, 1].set_title("E = 5, different C")
    for a in ax.ravel():
        a.legend(fontsize=8); a.set_ylim(0.3, 1.0)
    for a in ax[1]:
        a.set_xlabel("communication round")
    ax[0, 0].set_ylabel("aggregated val accuracy"); ax[1, 0].set_ylabel("aggregated train accuracy")
    save(fig, "p1_grid_curves")
    # round-to-round fluctuation vs m (prediction: more clients per round -> smoother)
    fl = {}
    for C in Cs:
        v = []
        for s in range(3):
            r = rows(f"grid_C{C}_E5_s{s}")
            if r is not None:
                y = r["val_acc"][-300:]
                v.append(float(np.std(np.diff(y))))
        if v:
            fl[str(C)] = ms(v)
    S["fluctuation_E5"] = fl


# ================================================================================================ baselines / partition
def fig_baselines():
    maj = js(f"{RESULTS}/baselines/majority.json")
    lo = [js(f"{RESULTS}/baselines/local_only_s{s}.json") for s in (0, 1)]
    lo = [x for x in lo if x]
    cen = [summ(f"central_s{s}") for s in range(3)]
    cen = [x for x in cen if x]
    cte = [test(f"central_s{s}") for s in range(3)]
    cte = [x for x in cte if x]
    B = {}
    if maj:
        B["majority"] = maj
    if lo:
        B["local_only"] = dict(own_val=ms([x["own_val_acc_at_best"] for x in lo]), best_epoch=[x["best_epoch"] for x in lo],
                               pooled_val=ms([x["pooled_val_acc_mean_at"]["acc"] for x in lo]))
    if cen:
        B["central"] = dict(best_val=ms([x["best_val_acc"] for x in cen]), tail_val=ms([x["tail20_val_acc"] for x in cen]),
                            best_epoch=ms([x["best_round"] for x in cen]),
                            test_best=ms([t["best"]["acc"] for t in cte]) if cte else None,
                            tail_train=ms([x["tail20_train_acc"] for x in cen]))
    S["baselines"] = B
    if not (maj and lo and cen and "final" in S):
        return warn("baselines figure (missing parts)")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    names = ["majority class", "local only\n(own val)", "local only\n(pooled val)", "FedAvg\n(chosen)", "centralized"]
    vals = [maj["val_acc"], B["local_only"]["own_val"]["mean"], B["local_only"]["pooled_val"]["mean"],
            S["final"]["best_val"]["mean"], B["central"]["best_val"]["mean"]]
    errs = [0, B["local_only"]["own_val"]["std"], B["local_only"]["pooled_val"]["std"], S["final"]["best_val"]["std"],
            B["central"]["best_val"]["std"]]
    ax[0].bar(names, vals, yerr=errs, color=[GRAY, YELLOW, YELLOW, BLUE, ORANGE], capsize=3)
    for i, v in enumerate(vals):
        ax[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    ax[0].set_ylabel("validation accuracy"); ax[0].set_ylim(0, 1); ax[0].set_title("lower and upper bounds")
    ax[0].tick_params(axis="x", labelsize=8)
    x = np.arange(1, len(lo[0]["own_val_curve"]) + 1)
    ax[1].plot(x, np.mean([l["own_val_curve"] for l in lo], 0), color=YELLOW, label="local only: own val")
    ax[1].plot(x, np.mean([l["train_curve"] for l in lo], 0), color=YELLOW, ls="--", label="local only: own train")
    r = rows("central_s0")
    if r is not None:
        ax[1].plot(r["round"], r["val_acc"], color=ORANGE, label="centralized: val")
        ax[1].plot(r["round"], r["train_acc"], color=ORANGE, ls="--", label="centralized: train")
    ax[1].set_xlabel("epochs over the (local / pooled) training data"); ax[1].set_ylabel("accuracy")
    ax[1].set_xlim(0, 150); ax[1].legend(fontsize=8); ax[1].set_title("baseline learning curves")
    save(fig, "p1_baselines")


def fig_partition():
    parts, Es = ["natural", "iid", "pathological"], [1, 5, 20]
    if not summ("part_iid_E1_s0"):
        return warn("partition")
    P = {}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for j, E in enumerate(Es):
        for i, p in enumerate(parts):
            rs = [rows(f"part_{p}_E{E}_s{s}") for s in (0, 1)]
            rs = [r for r in rs if r is not None]
            sm = [summ(f"part_{p}_E{E}_s{s}") for s in (0, 1)]
            sm = [x for x in sm if x]
            if rs:
                band(ax[j], rs[0]["round"], [r["val_acc"] for r in rs], [AQUA, BLUE, RED][i], p)
                P[f"{p},E={E}"] = dict(val=ms([x["tail20_val_acc"] for x in sm]), train=ms([x["tail20_train_acc"] for x in sm]),
                                       val_at_50=ms([float(r["val_acc"][50]) for r in rs]),
                                       val_at_200=ms([float(r["val_acc"][200]) for r in rs]))
        ax[j].set_title(f"E = {E}"); ax[j].set_xlabel("communication round"); ax[j].legend(fontsize=8)
    ax[0].set_ylabel("aggregated val accuracy"); ax[0].set_ylim(0, 1)
    fig.suptitle("Same pooled data, different client partitions (C=0.1, B=32): IID vs natural (per writer) vs "
                 "pathological (2 label shards per client)", fontsize=9)
    save(fig, "p1_partition")
    S["partition"] = P


def fig_controls():
    C = {}
    for nm in ["shuffle", "nodedup", "uniformw"]:
        sm = [summ(f"ctl_{nm}_s{s}") for s in (0, 1)]
        sm = [x for x in sm if x]
        te = [test(f"ctl_{nm}_s{s}") for s in (0, 1)]
        te = [x for x in te if x]
        if sm:
            C[nm] = dict(tail_val=ms([x["tail20_val_acc"] for x in sm]), tail_train=ms([x["tail20_train_acc"] for x in sm]),
                         best_val=ms([x["best_val_acc"] for x in sm]),
                         test_best=ms([t["best"]["acc"] for t in te]) if te else None)
    S["controls"] = C
    r = [rows(f"ctl_shuffle_s{s}") for s in (0, 1)]
    if r[0] is not None:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        band(ax, r[0]["round"], [x["train_acc"] for x in r if x is not None], ORANGE, "train (shuffled labels)")
        band(ax, r[0]["round"], [x["val_acc"] for x in r if x is not None], BLUE, "val (shuffled labels)")
        maj = js(f"{RESULTS}/baselines/majority.json")
        if maj:
            ax.axhline(maj["val_acc"], color=GRAY, ls=":", label="majority class")
        ax.axhline(1 / 62, color=GRAY, ls="--", lw=1, label="1/62")
        ax.set_xlabel("communication round"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
        ax.set_title("Label-shuffle control (chosen hyperparameters)", fontsize=10)
        save(fig, "val_shuffle_control")


# ================================================================================================ trace
def fig_trace():
    tr = js(f"{RUNS}/final_s0/trace.json")
    if not tr:
        return warn("trace")
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 10)
    ax0 = fig.add_subplot(gs[0, :5]); ax1 = fig.add_subplot(gs[0, 5:])
    for t in tr:
        r = t["round"]
        for c in t["clients"]:
            ax0.plot([r - 0.15, r + 0.15], [c["loss_before"], c["loss_local"]], color=GRAY, lw=0.8)
            ax0.scatter(r - 0.15, c["loss_before"], s=8, color=BLUE, zorder=3)
            ax0.scatter(r + 0.15, c["loss_local"], s=8, color=ORANGE, zorder=3)
            ax0.scatter(r + 0.3, c["loss_global_after"], s=8, color=AQUA, zorder=3)
    ax0.plot([t["round"] for t in tr], [t["train_loss_after"] for t in tr], color=INK, lw=1.5, label="global model, all train data")
    ax0.scatter([], [], color=BLUE, s=8, label="client's train loss under the global model (start of round)")
    ax0.scatter([], [], color=ORANGE, s=8, label="client's train loss after its local update")
    ax0.scatter([], [], color=AQUA, s=8, label="client's train loss under the new global model")
    ax0.set_xlabel("round"); ax0.set_ylabel("cross-entropy"); ax0.legend(fontsize=7); ax0.set_title("First 10 rounds: local vs global loss", fontsize=10)
    ax1.plot([t["round"] for t in tr], [np.mean(t["update_norms"]) for t in tr], color=BLUE, marker="o", label="mean ||w_k - w|| (clients)")
    ax1.plot([t["round"] for t in tr], [t["global_update_norm"] for t in tr], color=ORANGE, marker="s", label="||w_new - w|| (global)")
    off = [np.array(t["cos"])[~np.eye(len(t["cos"]), dtype=bool)].mean() for t in tr]
    ax1b = ax1.twinx(); ax1b.plot([t["round"] for t in tr], off, color=AQUA, marker="^", label="mean cosine between client updates")
    ax1b.set_ylim(0, 1); ax1b.set_ylabel("cosine", color=AQUA); ax1b.grid(False)
    ax1.set_xlabel("round"); ax1.set_ylabel("L2 norm"); ax1.legend(fontsize=7, loc="upper left"); ax1b.legend(fontsize=7, loc="upper right")
    ax1.set_title("Update sizes and agreement between clients", fontsize=10)
    for j, ri in enumerate([0, 1, 4, 9]):
        if ri >= len(tr):
            continue
        a = fig.add_subplot(gs[1, 2 * j + 1:2 * j + 3]) if j < 4 else None
        im = a.imshow(np.array(tr[ri]["cos"]), vmin=0, vmax=1, cmap="viridis")
        ks = [c["k"] for c in tr[ri]["clients"]]
        a.set_xticks(range(len(ks))); a.set_xticklabels(ks, fontsize=6, rotation=90)
        a.set_yticks(range(len(ks))); a.set_yticklabels(ks, fontsize=6); a.grid(False)
        a.set_title(f"round {tr[ri]['round']}: cos(Δw_i, Δw_j)", fontsize=8)
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046)
    save(fig, "p1_trace10")
    S["trace"] = dict(rounds=len(tr), weight_sums=[t["weight_sum"] for t in tr], agg_check=max(t["agg_check"] for t in tr),
                      val_acc_after=[t["val_acc_after"] for t in tr], train_loss_after=[t["train_loss_after"] for t in tr],
                      mean_cos=[float(x) for x in off],
                      local_lt_before=float(np.mean([c["loss_local"] < c["loss_before"] for t in tr for c in t["clients"]])),
                      global_after_gt_local=float(np.mean([c["loss_global_after"] > c["loss_local"] for t in tr for c in t["clients"]])),
                      first=tr[0], loss_decreased_rounds=int(sum(t["train_loss_after"] < t["train_loss_before"] for t in tr)))
    for p in ["iid", "pathological", "natural"]:
        t2 = js(f"{RUNS}/part_{p}_E5_s0/trace.json")
        if t2:
            S["trace"][f"mean_cos_{p}_E5"] = float(np.mean([np.array(t["cos"])[~np.eye(len(t["cos"]), dtype=bool)].mean() for t in t2]))


# ================================================================================================ ray
def fig_ray():
    r = rows("ray_C0.04_s0")
    if r is None:
        return warn("ray")
    tw = [rows(f"seq_C0.04_s{s}") for s in range(3)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(r["round"], r["train_loss"], color=BLUE, label="train (Ray)")
    ax[0].plot(r["round"], r["val_loss"], color=ORANGE, label="val (Ray)")
    ax[1].plot(r["round"], r["train_acc"], color=BLUE, label="train (Ray)")
    ax[1].plot(r["round"], r["val_acc"], color=ORANGE, label="val (Ray)")
    if tw[0] is not None:
        ax[1].plot(tw[0]["round"], tw[0]["val_acc"], color=INK, ls=(0, (2, 3)), lw=1, label="val, sequential, same seed")
        ax[0].plot(tw[0]["round"], tw[0]["val_loss"], color=INK, ls=(0, (2, 3)), lw=1, label="val, sequential, same seed")
    others = [t for t in tw[1:] if t is not None]
    if others:
        ax[1].fill_between(others[0]["round"], np.min([t["val_acc"] for t in others], 0), np.max([t["val_acc"] for t in others], 0),
                           color=GRAY, alpha=0.25, lw=0, label="val, sequential, seeds 1-2 (range)")
    ax[0].set_ylim(0, 2.5); ax[1].set_ylim(0, 1)
    for a in ax:
        a.set_xlabel("communication round"); a.legend(fontsize=7)
    ax[0].set_ylabel("cross-entropy"); ax[1].set_ylabel("accuracy")
    c = cfg("ray_C0.04_s0")
    fig.suptitle(f"Part 1.2: Ray actors, 4 clients per round, E={c['E']}, B={c['B']}, lr={c['lr']}", fontsize=10)
    save(fig, "p2_ray_curves")
    log = js(f"{RUNS}/ray_C0.04_s0/ray_log.json")
    sm, te = summ("ray_C0.04_s0"), test("ray_C0.04_s0")
    R = dict(best_val=sm["best_val_acc"], best_round=sm["best_round"], final_val=sm["final"]["val_acc"],
             final_train=sm["final"]["train_acc"], seconds=sm["seconds"], test_best=te["best"]["acc"] if te else None,
             test_final=te["final"]["acc"] if te else None)
    if tw[0] is not None:
        R["max_abs_val_acc_diff_vs_seq"] = float(np.nanmax(np.abs(r["val_acc"] - tw[0]["val_acc"])))
        R["max_abs_train_loss_diff_vs_seq"] = float(np.nanmax(np.abs(r["train_loss"] - tw[0]["train_loss"])))
        st = summ("seq_C0.04_s0")
        R["seq_seconds"] = st["seconds"]
        R["seq_test"] = ms([test(f"seq_C0.04_s{s}")["best"]["acc"] for s in range(3) if test(f"seq_C0.04_s{s}")])
        R["seq_best_val"] = ms([summ(f"seq_C0.04_s{s}")["best_val_acc"] for s in range(3) if summ(f"seq_C0.04_s{s}")])
    wd = js(f"{RESULTS}/validation/ray_full_equiv.json")
    if wd:
        R["final_weight_diff"] = wd
    if log:
        alive = [l["alive_during"] for l in log]; before = [l["alive_before"] for l in log]
        R["alive_during"] = sorted(set(alive)); R["alive_before"] = sorted(set(before))
        R["rounds_logged"] = len(log)
        dur = np.array([l["t_round1"] - l["t_round0"] for l in log])
        train = np.array([np.mean([c["t1"] - c["t0"] for c in l["clients"]]) for l in log])
        startup = np.array([np.mean([c["t0"] - l["t_round0"] for c in l["clients"]]) for l in log])
        R["round_seconds"] = ms(dur.tolist()); R["train_seconds"] = ms(train.tolist()); R["startup_seconds"] = ms(startup.tolist())
        overlap = []
        for l in log:
            s0 = max(c["t0"] for c in l["clients"]); e0 = min(c["t1"] for c in l["clients"])
            overlap.append(max(0, e0 - s0) / np.mean([c["t1"] - c["t0"] for c in l["clients"]]))
        R["train_overlap_frac"] = ms(overlap)
        R["distinct_pids"] = len({c["pid"] for l in log for c in l["clients"]})
        R["gpu_ids"] = sorted({g for l in log for c in l["clients"] for g in c["gpu"]})
        # Gantt chart of the first rounds (non-standard)
        fig, ax = plt.subplots(figsize=(10, 3.2))
        t0 = log[0]["t_round0"]
        nr = min(6, len(log))
        for i, l in enumerate(log[:nr]):
            for j, c in enumerate(sorted(l["clients"], key=lambda c: c["k"])):
                y = i * 5 + j
                ax.barh(y, c["t0"] - l["t_round0"], left=l["t_round0"] - t0, color=GRAY, height=0.8)
                ax.barh(y, c["t1"] - c["t0"], left=c["t0"] - t0, color=BLUE, height=0.8)
                ax.text(c["t1"] - t0 + 0.02, y, f"client {c['k']} (pid {c['pid']})", va="center", fontsize=6)
            ax.axvline(l["t_round1"] - t0, color=ORANGE, lw=1)
        ax.set_yticks([i * 5 + 1.5 for i in range(nr)]); ax.set_yticklabels([f"round {l['round']}" for l in log[:nr]])
        ax.invert_yaxis(); ax.set_xlabel("wall-clock seconds")
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        ax.legend(handles=[Patch(color=GRAY, label="actor start-up (process + CUDA + data)"),
                           Patch(color=BLUE, label="local training (E epochs)"),
                           Line2D([], [], color=ORANGE, label="round end (aggregation, actors killed)")],
                  fontsize=7, loc="lower left")
        ax.set_xlim(0, (log[nr - 1]["t_round1"] - t0) * 1.15)
        ax.set_title("Ray actor timeline: a fresh actor per selected client per round", fontsize=10)
        save(fig, "p2_ray_timeline")
    S["ray"] = R


# ================================================================================================ DP
B_LIST = [0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


def dp_table(prefix, bs, seeds=(0, 1, 2)):
    T = {}
    for b in bs:
        sm = [summ(f"{prefix}_b{b}_s{s}") for s in seeds]
        te = [test(f"{prefix}_b{b}_s{s}") for s in seeds]
        ok = [(x, t) for x, t in zip(sm, te) if x]
        if not ok:
            continue
        g = lambda f: ms([f(x, t) for x, t in ok])
        T[str(b)] = dict(
            lr=cfg(f"{prefix}_b{b}_s{seeds[0]}")["lr"] if cfg(f"{prefix}_b{b}_s{seeds[0]}") else None,
            final_train=g(lambda x, t: x["final"]["train_acc"]),
            final_train_clean=g(lambda x, t: x["final"].get("train_acc_clean", x["final"]["train_acc"])),
            final_val=g(lambda x, t: x["final"]["val_acc"]),
            final_val_clean=g(lambda x, t: x["final"].get("val_acc_clean", x["final"]["val_acc"])),
            tail_val=g(lambda x, t: x["tail20_val_acc"]),
            tail_val_clean=g(lambda x, t: x.get("tail20_val_acc_clean", x["tail20_val_acc"])),
            best_val=g(lambda x, t: x["best_val_acc"]),
            test_final=g(lambda x, t: t["final"]["acc"] if t else None),
            test_best=g(lambda x, t: t["best"]["acc"] if t else None),
            test_noisy_final=g(lambda x, t: t["final"].get("acc_noisy_test", t["final"]["acc"]) if t else None),
            diverged=[x.get("diverged_round") for x, _ in ok])
    return T


def fig_dp():
    T = dp_table("dp", B_LIST)
    if not T:
        return warn("dp")
    S["dp"] = T
    TO = dp_table("dporacle", B_LIST)
    S["dp_oracle"] = TO
    TB = {k: (TO[k] if k in TO else T[k]) for k in T}   # lr chosen on clean val (oracle) where it differed
    S["dp_best"] = TB
    bs = [float(b) for b in T]
    xs = [max(b, 0.003) for b in bs]   # b = 0 drawn at the left edge of the log axis
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    ax = axs[0]
    for TT, key, col, mk, ls, lab in [
            (T, "final_train", BLUE, "o", "-", "final training accuracy (perturbed train data)"),
            (T, "test_final", ORANGE, "s", "-", "test accuracy (clean held-out test set)"),
            (TB, "test_final", ORANGE, "s", "--", "test accuracy, lr picked on CLEAN val (oracle)")]:
        ks = [k for k in T if k in TT]
        ax.errorbar([max(float(k), 0.003) for k in ks], [TT[k][key]["mean"] for k in ks], [TT[k][key]["std"] for k in ks],
                    color=col, marker=mk, ls=ls, lw=2 if ls == "-" else 1.3, ms=5, capsize=3, label=lab, mfc="white" if ls == "--" else col)
    ax.set_title("Required plot: lr tuned per b on the perturbed val split (3 seeds, ±1 sd)", fontsize=9)
    ax2 = axs[1]
    for key, col, mk, lab in [("final_train_clean", BLUE, "^", "accuracy on the CLEAN train images"),
                              ("final_val", AQUA, "o", "aggregated val accuracy (perturbed val data)"),
                              ("final_val_clean", AQUA, "D", "val accuracy on the clean val images"),
                              ("test_noisy_final", RED, "v", "test accuracy on a perturbed test copy")]:
        ax2.errorbar(xs, [T[k][key]["mean"] for k in T], [T[k][key]["std"] for k in T], color=col, marker=mk, ls=":",
                     lw=1.3, ms=5, capsize=3, label=lab)
    ax2.set_title("Diagnostics of the same runs", fontsize=9)
    maj = js(f"{RESULTS}/baselines/majority.json")
    for a in axs:
        if maj:
            a.axhline(maj["val_acc"], color=GRAY, ls="--", lw=1, label="majority class")
        a.set_xscale("log"); a.set_xlabel("Laplace noise scale b  (b = 0 drawn at 0.003)")
        a.set_xticks(xs); a.set_xticklabels(["0"] + [f"{b:g}" for b in bs[1:]], fontsize=7); a.minorticks_off()
        sec = a.secondary_xaxis("top", functions=(lambda b: 1 / np.maximum(b, 1e-9), lambda e: 1 / np.maximum(e, 1e-9)))
        sec.set_xlabel("per-pixel ε = 1/b", fontsize=8)
        a.set_ylim(0, 1.02); a.legend(fontsize=7, loc="lower left")
    axs[0].set_ylabel("accuracy")
    save(fig, "p3_dp_acc_vs_b")
    # curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    show = [b for b in [0, 0.1, 0.3, 0.5, 1.0, 2.0] if str(b) in T]
    for i, b in enumerate(show):
        rs = [rows(f"dp_b{b}_s{s}") for s in range(3)]
        rs = [r for r in rs if r is not None]
        band(ax[0], rs[0]["round"], [r["train_acc"] for r in rs], PALETTE[i], f"b={b}")
        band(ax[1], rs[0]["round"], [r["val_acc"] for r in rs], PALETTE[i], f"b={b}")
    ax[0].set_title("aggregated training accuracy (perturbed train data)", fontsize=9)
    ax[1].set_title("aggregated validation accuracy (perturbed val data)", fontsize=9)
    for a in ax:
        a.set_xlabel("communication round"); a.set_ylim(0, 1.02)
    ax[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax[0].set_ylabel("accuracy")
    save(fig, "p3_dp_curves")
    # clean vs noisy val for the main b
    # clip and fresh ablations
    TC = dp_table("dpclip", [0.05, 0.1, 0.3, 0.5, 1.0, 2.0])
    TF = dp_table("dpfresh", [0.1, 0.3, 1.0], seeds=(0, 1))
    S["dp_clip"], S["dp_fresh"] = TC, TF
    if TC:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        for lab, TT, col in [("no clipping (main)", T, BLUE), ("clip X' to [0,1]", TC, ORANGE)]:
            ks = [k for k in TT if float(k) > 0 and k in TC]
            ax[0].errorbar([float(k) for k in ks], [TT[k]["test_final"]["mean"] for k in ks], [TT[k]["test_final"]["std"] for k in ks],
                           marker="o", color=col, label=lab, capsize=3)
        ax[0].set_xscale("log"); ax[0].set_xlabel("b"); ax[0].set_ylabel("clean test accuracy"); ax[0].legend(fontsize=8)
        ax[0].set_title("clipping ablation (3 seeds)", fontsize=10)
        if TF:
            ks = list(TF)
            ax[1].bar(np.arange(len(ks)) - 0.2, [T[k]["test_final"]["mean"] for k in ks], 0.4, color=BLUE,
                      yerr=[T[k]["test_final"]["std"] for k in ks], label="noise once (main)", capsize=3)
            ax[1].bar(np.arange(len(ks)) + 0.2, [TF[k]["test_final"]["mean"] for k in ks], 0.4, color=AQUA,
                      yerr=[TF[k]["test_final"]["std"] for k in ks], label="fresh noise every local epoch", capsize=3)
            ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels([f"b={k}" for k in ks])
            ax[1].set_ylabel("clean test accuracy"); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 1)
            ax[1].set_title("noise once vs fresh noise (2 seeds)", fontsize=10)
        save(fig, "p3_dp_ablations")
    # lr tuning table
    ch = js(f"{RESULTS}/choices.json")
    if ch and "dp_lr_scores" in ch:
        S["dp_lr_scores"] = ch["dp_lr_scores"]; S["dp_lr"] = ch["dp_lr"]
        lrs = sorted({float(k.split("lr=")[1]) for k in ch["dp_lr_scores"]})
        bb = sorted({float(k.split(",")[0][2:]) for k in ch["dp_lr_scores"]})
        M = np.full((len(bb), len(lrs)), np.nan)
        for k, v in ch["dp_lr_scores"].items():
            b, lr = float(k.split(",")[0][2:]), float(k.split("lr=")[1])
            M[bb.index(b), lrs.index(lr)] = v[0]
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.imshow(M, cmap="viridis", aspect="auto"); ax.grid(False)
        for i in range(len(bb)):
            for j in range(len(lrs)):
                if not np.isnan(M[i, j]):
                    best = np.nanargmax(M[i]) == j
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7,
                            color="red" if best else ("white" if M[i, j] < np.nanmean(M) else "black"),
                            fontweight="bold" if best else None)
        ax.set_xticks(range(len(lrs))); ax.set_xticklabels([f"{l:g}" for l in lrs]); ax.set_xlabel("learning rate")
        ax.set_yticks(range(len(bb))); ax.set_yticklabels([f"{b:g}" for b in bb]); ax.set_ylabel("b")
        ax.set_title("perturbed-val accuracy (last 20 rounds), seed 0; red = chosen", fontsize=9)
        save(fig, "p3_dp_lr_tuning")


def fig_images():
    from .data import get_split, laplace_noise
    split, _ = get_split()
    X = split[3]["Xtr"][:3]
    bs = [0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
    fig, ax = plt.subplots(6, len(bs), figsize=(1.35 * len(bs), 8.4))
    rng = np.random.default_rng(0)
    for j, b in enumerate(bs):
        for i in range(3):
            n = laplace_noise(rng, b, X[i].shape) if b else 0
            ax[2 * i, j].imshow(X[i] + n, cmap="gray", vmin=-1, vmax=2)
            ax[2 * i + 1, j].imshow(np.clip(X[i] + n, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax[0, j].set_title(f"b = {b}", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for i in range(3):
        ax[2 * i, 0].set_ylabel("X' (no clip)\nshown on [-1,2]", fontsize=7)
        ax[2 * i + 1, 0].set_ylabel("clip(X',0,1)", fontsize=7)
    save(fig, "p3_noisy_images")


def fig_privacy():
    att = js(f"{RESULTS}/validation/reid_attack.json")
    lap = js(f"{RESULTS}/validation/laplace.json")
    if lap:
        from scipy import stats
        fig, ax = plt.subplots(figsize=(5, 3.2))
        b = 0.3
        rng = np.random.default_rng(1)
        e = rng.laplace(0, b, 200000)
        xs = np.linspace(-3, 3, 400)
        ax.hist(e, bins=200, density=True, color=GRAY, alpha=0.6, label="Laplace(0,0.3) samples (same sampler)")
        ax.plot(xs, stats.laplace.pdf(xs, 0, b), color=BLUE, label="Laplace pdf")
        ax.plot(xs, stats.norm.pdf(xs, 0, math.sqrt(2) * b), color=ORANGE, ls="--", label="Gaussian, same std")
        ax.set_yscale("log"); ax.set_ylim(1e-5, 5); ax.set_xlabel("noise value"); ax.legend(fontsize=7)
        ax.set_title("Heavy tails of the injected noise", fontsize=10)
        save(fig, "val_laplace_hist")
    if not att or "dp" not in S:
        return warn("privacy frontier")
    T = S["dp"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ab = {r["b"]: r["success"] for r in att["by_b"]}
    pts = [(b, ab[b], T[str(b)]["test_final"]["mean"]) for b in ab if str(b) in T]
    ax[0].plot([p[1] for p in pts], [p[2] for p in pts], color=BLUE, marker="o")
    for b, x, y in pts:
        ax[0].annotate(f"b={b}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax[0].set_xlabel("re-identification attack success (1000 queries)"); ax[0].set_ylabel("clean test accuracy")
    ax[0].set_title("privacy-utility frontier (left = more private, top = more useful)", fontsize=9)
    ax[0].axvline(att["chance"], color=GRAY, ls=":", lw=1)
    ks = [r["k"] for r in att["by_k_at_b2"]]
    ax[1].plot(ks, [r["success"] for r in att["by_k_at_b2"]], color=RED, marker="o", label="average of k fresh copies, b = 2")
    ax[1].plot(ks, [np.interp(2 / math.sqrt(k), [r["b"] for r in att["by_b"]], [r["success"] for r in att["by_b"]]) for k in ks],
               color=GRAY, ls="--", label="prediction: single copy with b/sqrt(k)")
    ax[1].set_xscale("log"); ax[1].set_xlabel("number of noisy copies k seen by the attacker")
    ax[1].set_ylabel("attack success"); ax[1].legend(fontsize=7); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("why noise is drawn once", fontsize=10)
    save(fig, "p3_privacy")
    S["attack"] = att


def fig_validation():
    gd = js(f"{RESULTS}/validation/gd_equiv.json")
    if gd:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        r = np.arange(1, len(gd["max_abs_diff_per_round"]) + 1)
        ax[0].semilogy(r, gd["max_abs_diff_per_round"], color=BLUE, marker="o", label="FedAvg (n_k weights) vs GD, float64")
        ax[0].axhline(gd["max_abs_diff_uniform_weights"], color=ORANGE, ls="--", label="control: uniform weights (1 round)")
        ax[0].axhline(gd["max_abs_diff_E2_vs_2GDsteps"], color=RED, ls=":", label="control: E=2 vs 2 GD steps (1 round)")
        ax[0].axhline(gd["float32_max_abs_diff"], color=GRAY, ls="-.", label="FedAvg vs GD in float32 (1 round)")
        ax[0].axhline(np.finfo(np.float64).eps, color=INK2, lw=0.8, label="float64 machine epsilon")
        ax[0].set_xlabel("round"); ax[0].set_ylabel("max |w_FedAvg - w_GD|"); ax[0].legend(fontsize=6.5); ax[0].set_ylim(1e-17, 1e-2)
        ax[0].set_title("C=1, E=1, full batch == centralized GD", fontsize=10)
        ax[1].loglog(gd["e2_lrs"], gd["e2_deviation_l2"], color=BLUE, marker="o", label=f"measured, slope {gd['e2_loglog_slope']:.2f}")
        l = np.array(gd["e2_lrs"]); ax[1].loglog(l, gd["e2_deviation_l2"][0] * (l / l[0]) ** 2, color=GRAY, ls="--", label="slope 2 (theory)")
        ax[1].set_xlabel("learning rate"); ax[1].set_ylabel("||FedAvg(E=2) - 2 GD steps||"); ax[1].legend(fontsize=8)
        ax[1].set_title("client drift is second order in lr", fontsize=10)
        save(fig, "val_gd_equiv")
    V = {}
    for f in sorted(glob.glob(f"{RESULTS}/validation/*.json")):
        d = json.load(open(f))
        V[os.path.basename(f)[:-5]] = d
    if "gd_equiv" in V:
        V["gd_equiv"]["max_over_rounds"] = max(V["gd_equiv"]["max_abs_diff_per_round"])
    if "invariants" in V:
        V["invariants"]["m"] = {str(r["C"]): r for r in V["invariants"]["m_table"]}
    if "overfit_one_client" in V:
        c = V["overfit_one_client"]["curves"]
        V["overfit_one_client"]["epoch300_lr01"] = [v[5]["train"] for k, v in c.items() if k.startswith("lr0.1")]
        V["overfit_one_client"]["min_final"] = min(V["overfit_one_client"]["final_train"].values())
        V["overfit_one_client"]["val_final_mean"] = float(np.mean([v[-1]["val"] for v in c.values()]))
    if "reid_attack" in V:
        V["reid_attack"]["b"] = {str(r["b"]): r["success"] for r in V["reid_attack"]["by_b"]}
        V["reid_attack"]["k"] = {str(r["k"]): r["success"] for r in V["reid_attack"]["by_k_at_b2"]}
    if "clip_bias" in V:
        V["clip_bias"]["b"] = {str(r["b"]): r for r in V["clip_bias"]["rows"]}
    if "laplace" in V:
        V["laplace"]["b"] = {str(r["b"]): r for r in V["laplace"]["per_b"]}
    S["validation"] = V


def fig_perclient():
    pc = js(f"{RUNS}/final_s0/perclient.json")
    if not pc:
        return warn("perclient")
    from .data import get_split
    split, _ = get_split()
    ncls = [len(np.unique(c["ytr"])) for c in split]
    n = [len(c["ytr"]) for c in split]
    lo = js(f"{RESULTS}/baselines/local_only_s0.json")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    sc = ax[0].scatter(n, pc["best"], c=ncls, cmap="viridis", s=18)
    fig.colorbar(sc, ax=ax[0], label="classes in client's train split")
    ax[0].set_xlabel("client train size"); ax[0].set_ylabel("val accuracy of the global model on the client")
    ax[0].set_title("per-client accuracy of the FedAvg model", fontsize=10)
    if lo:
        ax[1].scatter(lo["own_val_acc_per_client_at_best"], pc["best"], color=BLUE, s=14)
        ax[1].plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
        ax[1].set_xlabel("local-only model (own data only)"); ax[1].set_ylabel("FedAvg global model")
        ax[1].set_title("each dot = one client's val split", fontsize=10)
        S["perclient"] = dict(frac_clients_fedavg_better=float(np.mean(np.array(pc["best"]) > np.array(lo["own_val_acc_per_client_at_best"]))),
                              min=float(np.min(pc["best"])), max=float(np.max(pc["best"])), median=float(np.median(pc["best"])),
                              corr_size=float(np.corrcoef(n, pc["best"])[0, 1]), corr_ncls=float(np.corrcoef(ncls, pc["best"])[0, 1]))
    save(fig, "p1_perclient")


def fig_late():
    """Late lr tuning (PLAN.md section 6): centralized, clipped DP with its own lr, tuned b = 0 reference."""
    ch = js(f"{RESULTS}/choices.json")
    if "central_lr" not in ch or not test("b0tuned_s0"):
        return warn("late tuning")
    L = {}
    lrs = [0.01, 0.03, 0.1, 0.3, 1.0]
    C = {}
    for lr in lrs:
        n = [f"ctune_lr{lr}_s{s}" for s in range(3)]
        C[str(lr)] = dict(best_val=ms([summ(x)["best_val_acc"] for x in n]), best_epoch=ms([summ(x)["best_round"] for x in n]),
                          test_best=ms([test(x)["best"]["acc"] for x in n]))
    L["central"], L["central_lr"] = C, ch["central_lr"]
    L["central_chosen"] = C[str(ch["central_lr"])]
    n = [f"b0tuned_s{s}" for s in range(3)]
    L["b0"] = dict(lr=ch["b0_lr"], test_final=ms([test(x)["final"]["acc"] for x in n]), test_best=ms([test(x)["best"]["acc"] for x in n]),
                   tail_val=ms([summ(x)["tail20_val_acc"] for x in n]), final_val=ms([summ(x)["final"]["val_acc"] for x in n]))
    bs = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
    L["clip"], L["clip_oracle"] = dp_table("cliptuned", bs), dp_table("cliporacle", bs)
    S["late"] = L
    T, TC, TB = S["dp"], S["dp_clip"], S["dp_best"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for a, key, title, sets in [
            (ax[0], "test_final", "CLEAN test, lr picked on perturbed val", [(T, BLUE, "-", "no clipping"), (L["clip"], ORANGE, "-", "clip, own lr"), (TC, ORANGE, ":", "clip, lr of the unclipped runs")]),
            (ax[1], "test_final", "CLEAN test, lr picked on clean val (oracle)", [(TB, BLUE, "-", "no clipping"), (L["clip_oracle"], ORANGE, "-", "clip")]),
            (ax[2], "test_noisy_final", "PERTURBED test, lr picked on perturbed val", [(T, BLUE, "-", "no clipping"), (L["clip"], ORANGE, "-", "clip, own lr"), (TC, ORANGE, ":", "clip, lr of the unclipped runs")])]:
        for TT, col, ls, lab in sets:
            a.errorbar(bs, [TT[str(b)][key]["mean"] for b in bs], [TT[str(b)][key]["std"] for b in bs], color=col, ls=ls, marker="o",
                       ms=4, capsize=3, label=lab)
        a.set_xscale("log"); a.set_xticks(bs); a.set_xticklabels([f"{b:g}" for b in bs], fontsize=8); a.minorticks_off()
        a.set_xlabel("b"); a.set_title(title, fontsize=9); a.legend(fontsize=7); a.set_ylim(0, 0.9)
    ax[0].set_ylabel("accuracy (3 seeds, ±1 sd)")
    save(fig, "p3_clip_tuned")


def extra_tables():
    def grp(names):
        sm = [summ(n) for n in names]
        sm = [x for x in sm if x]
        if not sm:
            return None
        return dict(tail_val=ms([x["tail20_val_acc"] for x in sm]), tail_train=ms([x["tail20_train_acc"] for x in sm]),
                    best_val=ms([x["best_val_acc"] for x in sm]), seconds=ms([x["seconds"] for x in sm]))
    S["batch"] = {str(B): grp([f"batch_B{B}_s{s}" for s in (0, 1)]) for B in [8, 16, 64, 0]}
    S["batch"]["32"] = grp([f"final_s{s}" for s in (0, 1)])
    S["lr_e1"] = {str(lr): grp([f"lre1_lr{lr}_s{s}" for s in (0, 1)]) for lr in [0.1, 1.0]}
    S["lr_e1"]["0.3"] = grp([f"final_s{s}" for s in (0, 1)])
    fx = {}
    for b in B_LIST[1:]:
        x = summ(f"dpfix_b{b}_s0")
        t = test(f"dpfix_b{b}_s0")
        if x:
            fx[str(b)] = dict(tail_val=x["tail20_val_acc"], tail_val_clean=x.get("tail20_val_acc_clean"),
                              test_final=t["final"]["acc"] if t else None, diverged=x.get("diverged_round"))
    S["dp_fixedlr"] = fx
    import torch
    d = []
    for sd in range(3):
        a, b = f"checkpoints/final_s{sd}/final.pt", f"checkpoints/dp_b0_s{sd}/final.pt"
        a, b = os.path.join(os.path.dirname(RESULTS), a), os.path.join(os.path.dirname(RESULTS), b)
        if os.path.exists(a) and os.path.exists(b):
            d.append(float((torch.load(a) - torch.load(b)).abs().max()))
    if d:
        S["b0_vs_final"] = dict(max_weight_diff=max(d), n_seeds=len(d))


def eps_table():
    S["eps"] = [dict(b=b, eps_pixel=1 / b, eps_image=784 / b) for b in B_LIST if b > 0]


def main():
    S["data"] = js(f"{RESULTS}/data/stats.json")
    S["choices"] = js(f"{RESULTS}/choices.json")
    for f in [fig_lr, fig_main, fig_grid, fig_baselines, fig_partition, fig_controls, fig_trace, fig_ray, fig_dp,
              fig_images, fig_privacy, fig_validation, fig_perclient, extra_tables, fig_late, eps_table]:
        try:
            f()
        except Exception as e:   # keep going on partial results, but say so loudly
            import traceback
            traceback.print_exc()
            print(f"[error] {f.__name__}: {e}")
    save_json(S, f"{RESULTS}/summary.json")
    print("wrote", f"{RESULTS}/summary.json", "and", len(glob.glob(f"{FIG}/*.png")), "figures")


if __name__ == "__main__":
    main()
