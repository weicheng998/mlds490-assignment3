"""Data inspection: class distributions (overall + 5 users), sizes, duplicates, split coverage.

  python -m fedl.datastats      -> results/data/stats.json, results/figures/data_*.png
(no GPU needed: it only reads the arrays)
"""
import os
import string
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import viz  # noqa: E402
from viz import plt, BLUE, ORANGE, AQUA, GRAY, INK2  # noqa: E402

from .common import RESULTS, save_json
from .data import dedup, duplicate_groups, img_hash, load_raw, split_clients

FIG = f"{RESULTS}/figures"
CHARS = list(string.digits + string.ascii_uppercase + string.ascii_lowercase)  # LEAF FEMNIST label order


def tv(p, q):
    return 0.5 * np.abs(p / p.sum() - q / q.sum()).sum()


def main():
    os.makedirs(FIG, exist_ok=True)
    clients, (Xt, yt) = load_raw()
    n = np.array([len(y) for _, y in clients])
    X = np.concatenate([X for X, _ in clients]); y = np.concatenate([y for _, y in clients])
    cnt = np.bincount(y, minlength=62); cnt_t = np.bincount(yt, minlength=62)
    ncls = np.array([len(np.unique(c[1])) for c in clients])
    groups = duplicate_groups(clients)
    cross = [g for g in groups if len({k for k, _ in g}) > 1]
    adjacent = [g for g in groups if len({k for k, _ in g}) == 1 and abs(g[0][1] - g[1][1]) == 1]
    th = {img_hash(x) for x in X}
    overlap = int(sum(img_hash(x) in th for x in Xt))
    dd, removed = dedup(clients)
    split = split_clients(dd)
    ytr = np.concatenate([c["ytr"] for c in split]); yva = np.concatenate([c["yva"] for c in split])
    val_cls = np.array([len(np.unique(c["yva"])) for c in split])
    tr_cls = np.array([len(np.unique(c["ytr"])) for c in split])
    val_not_in_train = np.array([len(set(c["yva"]) - set(c["ytr"])) for c in split])
    frac_val_unseen = sum(np.isin(c["yva"], c["ytr"], invert=True).sum() for c in split) / len(yva)
    maj = int(cnt.argmax())
    # 5 users: smallest, largest, fewest classes, most classes, median size
    picks = {"smallest": int(n.argmin()), "largest": int(n.argmax()), "fewest classes": int(ncls.argmin()),
             "most classes": int(ncls.argmax()), "median size": int(np.argsort(n)[len(n) // 2])}
    users = {}
    for why, k in picks.items():
        c = np.bincount(clients[k][1], minlength=62)
        users[str(k)] = dict(why=why, n=int(len(clients[k][1])), n_classes=int((c > 0).sum()),
                             frac_digits=float(c[:10].sum() / c.sum()), frac_upper=float(c[10:36].sum() / c.sum()),
                             frac_lower=float(c[36:].sum() / c.sum()), top_class=CHARS[int(c.argmax())],
                             top_frac=float(c.max() / c.sum()), tv_to_overall=float(tv(c, cnt)))
    tvs = [tv(np.bincount(c[1], minlength=62), cnt) for c in clients]
    S = dict(n_clients=len(clients), n_train=int(len(y)), n_test=int(len(yt)), per_client_min=int(n.min()),
             per_client_median=float(np.median(n)), per_client_max=int(n.max()),
             pixel_min=float(X.min()), pixel_max=float(X.max()), frac_pixels_eq_1=float((X == 1).mean()),
             frac_pixels_lt_half=float((X < 0.5).mean()), mean_pixel=float(X.mean()),
             n_classes_train=int((cnt > 0).sum()), n_classes_test=int((cnt_t > 0).sum()),
             classes_per_client_min=int(ncls.min()), classes_per_client_median=float(np.median(ncls)),
             classes_per_client_max=int(ncls.max()),
             frac_digits=float(cnt[:10].sum() / len(y)), frac_upper=float(cnt[10:36].sum() / len(y)),
             frac_lower=float(cnt[36:].sum() / len(y)),
             majority_class=CHARS[maj], majority_frac_train=float(cnt[maj] / len(y)),
             majority_frac_test=float(cnt_t[maj] / len(yt)), test_majority_frac=float(cnt_t.max() / len(yt)),
             rarest_class=CHARS[int(cnt.argmin())], rarest_count=int(cnt.min()),
             tv_train_test=float(tv(cnt, cnt_t)), tv_client_to_overall_median=float(np.median(tvs)),
             dup_groups=len(groups), dup_max_group=max(len(g) for g in groups), dup_cross_client=len(cross),
             dup_cross_client_clients=sorted({k for g in cross for k, _ in g}), dup_adjacent_same_client=len(adjacent),
             dup_label_consistent=int(sum(len({int(clients[k][1][i]) for k, i in g}) == 1 for g in groups)),
             test_in_train=overlap, removed_by_dedup=int(removed), n_after_dedup=int(sum(len(c[1]) for c in dd)),
             n_train_split=int(len(ytr)), n_val_split=int(len(yva)),
             val_classes_per_client_min=int(val_cls.min()), val_classes_per_client_median=float(np.median(val_cls)),
             val_classes_per_client_max=int(val_cls.max()),
             train_classes_per_client_min=int(tr_cls.min()),
             pooled_val_classes=int(len(np.unique(yva))), pooled_val_min_count=int(np.bincount(yva, minlength=62).min()),
             clients_with_val_class_missing_from_train=int((val_not_in_train > 0).sum()),
             frac_val_images_class_unseen_locally=float(frac_val_unseen),
             tv_pooled_train_val=float(tv(np.bincount(ytr, minlength=62), np.bincount(yva, minlength=62))),
             users=users)
    save_json(S, f"{RESULTS}/data/stats.json")

    # ---- figure: overall + 5 users
    fig, axes = plt.subplots(6, 1, figsize=(10, 10.5), sharex=True)
    cols = [BLUE] * 10 + [ORANGE] * 26 + [AQUA] * 26
    axes[0].bar(range(62), cnt / cnt.sum(), color=cols)
    axes[0].axhline(1 / 62, color=GRAY, lw=1, ls="--")
    axes[0].set_title(f"All 100 users ({len(y):,} images): digits blue, upper case orange, lower case green; "
                      f"dashed = uniform 1/62", fontsize=9)
    for ax, (k, u) in zip(axes[1:], users.items()):
        c = np.bincount(clients[int(k)][1], minlength=62)
        ax.bar(range(62), c / c.sum(), color=cols)
        ax.set_title(f"user {k} ({u['why']}): {u['n']} images, {u['n_classes']} classes, "
                     f"TV distance to overall = {u['tv_to_overall']:.2f}", fontsize=9)
    for ax in axes:
        ax.set_ylabel("fraction")
    axes[-1].set_xticks(range(62)); axes[-1].set_xticklabels(CHARS, fontsize=7)
    axes[-1].set_xlabel("class")
    fig.tight_layout(); fig.savefig(f"{FIG}/data_class_dist.png"); plt.close(fig)

    # ---- figure: sizes and classes per client + val coverage
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    ax[0].hist(n, bins=20, color=BLUE); ax[0].set_xlabel("images per user"); ax[0].set_ylabel("users")
    ax[1].hist(ncls, bins=range(35, 63), color=ORANGE); ax[1].set_xlabel("classes per user (of 62)")
    ax[2].hist(val_cls, bins=range(15, 63), color=AQUA, label="in 20% val split")
    ax[2].hist(tr_cls, bins=range(15, 63), color=GRAY, alpha=0.6, label="in 80% train split")
    ax[2].set_xlabel("classes per user after split"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/data_sizes.png"); plt.close(fig)

    # ---- figure: example images (first image of 8 classes from one user) + duplicates
    fig, ax = plt.subplots(2, 8, figsize=(9, 2.6))
    for j, g in enumerate(groups[:4] + cross[:2] + groups[4:6]):
        (k1, i1), (k2, i2) = g[0], g[1]
        ax[0, j].imshow(clients[k1][0][i1], cmap="gray", vmin=0, vmax=1)
        ax[1, j].imshow(clients[k2][0][i2], cmap="gray", vmin=0, vmax=1)
        ax[0, j].set_title(f"u{k1}#{i1}", fontsize=7); ax[1, j].set_title(f"u{k2}#{i2}", fontsize=7)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Exact duplicate pairs (top = kept, bottom = removed). Columns 5-6: shared by users 82 and 83",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/data_duplicates.png"); plt.close(fig)
    for k, v in S.items():
        if k != "users":
            print(f"{k}: {v}")
    print(users)


if __name__ == "__main__":
    main()
