---
title: "MLDS 490 Assignment 3"
subtitle: "Federated Learning and Differential Privacy"
author: "Weicheng · GitHub: weicheng998"
date: "December 2026"
geometry: margin=0.9in
fontsize: 11pt
mainfont: Charter
numbersections: true
colorlinks: true
linkcolor: "blue!50!black"
urlcolor: "blue!50!black"
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{caption}
  - \captionsetup{font=small,labelfont=bf}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \fancyhead[L]{\small MLDS 490 · Assignment 3}
  - \fancyhead[R]{\small weicheng998}
  - \setlength{\parskip}{4pt}
---

# Submission information {-}

| | |
|---|---|
| GitHub username | `weicheng998` |
| Repository | `mlds490-assignment3` — <https://github.com/weicheng998/mlds490-assignment3> |
| Code | everything is in `fedl/` · launch scripts: `scripts/` · logs, figures, `summary.json`: `results/` |
| Compute | deepdish1/2 (GTX 1080) and deepdish3 (RTX 2080 Ti), one GPU per process (`CUDA_VISIBLE_DEVICES`), conda env `myenv`, PyTorch 2.14.1+cu126, Ray 2.40.0. The Ray run and its sequential twin both ran on deepdish3 |

**How to run** (every command, what each test checks and its expected result are in `README.md`):

```bash
pip install -r requirements.txt            # data files go into data/
export CUDA_VISIBLE_DEVICES=0              # one card for the single-process commands
python -m fedl.datastats
bash scripts/run_group.sh 0,1,2,3 2 lr             # learning-rate sweep
python -m fedl.choose                              # -> lr
bash scripts/run_group.sh 0,1,2,3 2 grid central   # C x E grid, centralized
python -m fedl.baselines && python -m fedl.choose  # local-only; -> C, E
bash scripts/run_group.sh 0,1,2,3 2 final partition controls batch \
     lr_e1 dp_lr dp_fixedlr
bash scripts/run_group.sh 0 1 ray_twin             # same host as Ray run
bash scripts/run_group.sh 0 1 ray                  # Part 1.2 (Ray actors)
python -m fedl.choose                              # -> lr for every b
bash scripts/run_group.sh 0,1,2,3 2 dp dp_clip dp_fresh dp_oracle
bash scripts/final_checks.sh 0             # test accuracy + validation suite
PY=python bash scripts/ray_checks.sh 0     # Ray validation tests
python -m fedl.plot && bash report/build.sh
```

Training, evaluation and validation **require CUDA** and stop with an error if no GPU (or more than one GPU) is
visible; `--allow-cpu` exists only for local smoke tests. Single run:
`python -m fedl.train --name x --C 0.1 --E 1 --B 32 --lr 0.3 --rounds 1000 --seed 0 [--b 0.3 --executor ray]`.

**Where the numbers come from.** The plotting script saves all results in `results/summary.json`, and the build script copies them into this text. A few small numbers (like class percentages and timings) I typed by hand and then checked. I picked lr, $C$ and $E$ using validation accuracy only; $B=32$ and 1000 rounds were fixed from the start.

**One mistake I should mention.** While checking everything at the end, I noticed my data loader had been reading `test_data.npy` during training too. It never used it for anything, but the handout is strict about this, so I fixed it. Now only `evaluate.py` and `datastats.py` (which describes the data) open that file. The train/val split is byte-identical before and after the fix.

**How I tested things.** For most tests I wrote down what I expected (in `PLAN.md` or in the test code) before running them. I didn't do this every time, and the table below shows where I didn't. When I could, I compared against something that doesn't share code with my FedAvg, like a PyTorch optimizer, a formula, a statistical test, or the same run done a different way. Quite a few of my guesses were wrong. I left them in, because I learned the most from them. I'm new to both topics, so please trust my measurements more than my explanations.

**How I read the handout** (where I wasn't sure):

* "2-layer fully connected network with 128 hidden units" = 784 $\rightarrow$ 128 $\rightarrow$ 62 with ReLU (two weight layers, one hidden layer). 108,478 parameters.
* "Test data should not be used in any part of the training": I also don't use it to pick a model.
* "Create instances only for the selected clients within each round": I make a new actor for each selected client every round and kill it afterwards.
* "Aggregated" training/validation loss and accuracy = the **global** model evaluated on the union of all 100 clients' train (or val) splits. This is the same as every client reporting its loss sum and number correct, and the server adding them up.

# The short version {-}

**Results.**

| | result |
|---|---|
| Part 1.1, FedAvg ($C=0.1$, $E=1$, $B=32$, lr 0.3, 1000 rounds) | test accuracy **{{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}}** (5 seeds) |
| Part 1.2, Ray actors, 4 clients per round | test accuracy **{{ray|test_best:.4f}}**; bit-identical to the sequential run with the same seed |
| Part 2, Laplace noise $b=0.1$ (my choice) | test accuracy **{{dp|0.1|test_final|mean:.4f}} ± {{dp|0.1|test_final|std:.4f}}** (3 seeds) |
| bounds | majority class {{baselines|majority|val_acc:.3f}} · local-only {{baselines|local_only|own_val|mean:.3f}} · centralized, tuned lr {{late|central_chosen|best_val|mean:.3f}} (val) |

**Tests.** "Prediction" is what I wrote down before the run. A † means I only had it in my head, so it counts for less. The section numbers say where the details are.

| test (section) | prediction | measured | verdict |
|---|---|---|---|
| FedAvg (C=1, E=1, full batch) = centralized GD (3.5) | ~1e-15, 20 rounds | {{validation|gd_equiv|max_over_rounds:.1e}} | as predicted |
| negative controls: uniform weights / E=2 (3.5) | much larger than 1e-16 | {{validation|gd_equiv|max_abs_diff_uniform_weights:.1e}} / {{validation|gd_equiv|max_abs_diff_E2_vs_2GDsteps:.1e}} | as predicted |
| E=2 deviation from GD vs lr (3.5) | slope 2 (log-log) | {{validation|gd_equiv|e2_loglog_slope:.2f}} | roughly; below 2 at small lr (not explained) |
| subset of clients = GD on their union (3.5) | ~1e-15 | {{validation|subset_gd|max_abs_diff:.1e}} | as predicted |
| hand-written backprop = autograd (2.1) | ~1e-15 | {{validation|manual_grad|max_abs_diff|torch.float64:.1e}} | as predicted |
| lr = 0 leaves the model unchanged (3.5) | exactly 0 | {{validation|invariants|lr0_max_change}} | **failed first** (4.5e-8, float32 aggregation); fixed |
| m = floor(C·K), uniform sampler (3.5) | m(0.29) = 29; χ² p > 0.01 | {{validation|invariants|m|0.29|mine}}; p = {{validation|invariants|sampler_chi2_p:.2f}} | as predicted |
| shuffled labels (3.5) | ≈ majority class | val {{controls|shuffle|tail_val|mean:.3f}} | as predicted |
| one client can be memorised (3.5) | ~100% after 300 epochs | {{validation|overfit_one_client|epoch300_lr01|0:.3f}} at 300, ≥ {{validation|overfit_one_client|min_final:.3f}} at 600 | slower than predicted |
| duplicate leakage (3.5) | ~100% on leaked val images | {{validation|dup_leak|seed0|acc_straddling:.3f}} vs {{validation|dup_leak|seed0|acc_other:.3f}} | **wrong**: no leak seen, but only 25 images |
| fluctuation vs clients per round (3.1) | shrinks with $m$; $1/\sqrt m$ (ratio 2.2)† | ratio {{fluctuation_E5|0.02|mean:.4f}}/{{fluctuation_E5|0.1|mean:.4f}} | roughly, a bit larger |
| IID ≥ natural $\gg$ pathological (3.6) | yes | {{partition|iid,E=1|val|mean:.3f}} / {{partition|natural,E=1|val|mean:.3f}} / {{partition|pathological,E=1|val|mean:.3f}} | as predicted |
| non-IID cost grows with E (3.6) | yes | only early in training | **partly wrong** |
| bounds: majority < local < FedAvg ≤ centralized (3.4) | yes | val: yes; test: FedAvg {{final|test_acc_best|mean:.4f}} vs tuned centralized {{late|central_chosen|test_best|mean:.4f}} | val: as predicted; test: a tie |
| first-10-rounds trace (3.3) | weights sum to 1, loss falls every round, local loss < global | sums 1, {{trace|loss_decreased_rounds}}/10 rounds, {{trace|local_lt_before:.0%}} of clients | mostly; a few local overshoots |
| Ray = sequential, same seed, 1000 rounds (4.3) | bit-identical | weight diff {{validation|ray_full_equiv|final_max_abs_diff}}, {{validation|ray_full_equiv|rows_with_any_difference}} differing rows | as predicted |
| actors only for selected clients (4.3) | 4 alive during, 0 between rounds | {{ray|alive_during|0}} / {{ray|alive_before|0}} | as predicted |
| sorting by client id matters (4.3) | ~1e-8 unsorted, 0 sorted | {{validation|order_sensitivity|diff_unsorted_reverse:.1e}} / {{validation|order_sensitivity|diff_sorted}} | as predicted |
| Laplace statistics (5.5) | std √2·b, kurtosis 3, KS ok, Gaussian rejected | e.g. b=0.3: {{validation|laplace|b|0.3|std:.4f}} vs {{validation|laplace|b|0.3|std_expected:.4f}}, kurtosis {{validation|laplace|b|0.3|excess_kurtosis:.2f}} | as predicted |
| b = 0 reproduces no-noise run (5.5) | bit-identical | {{validation|b_zero|max_abs_diff_b0}} (40 rounds), {{b0_vs_final|max_weight_diff}} (1000 rounds) | as predicted |
| clipping bias (5.5) | about 1 − b/2 and b/2 (exact closed form in 5.5) | b=0.3: {{validation|clip_bias|b|0.3|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|ink_mean_clipped:.4f}} | as predicted |
| clipping helps at large b (5.5) | yes† | see the next rows | mixed |
| clipping with its own lr, $b\geq0.3$ (5.5) | loses on clean test with a smaller gap; wins on perturbed test | clean: wins at 0.3, loses at 0.5 and 1, unclear at 2; perturbed: wins everywhere | **partly wrong** |
| tuned centralized ends above FedAvg on test (3.4) | slightly above | {{late|central_chosen|test_best|mean:.4f}} vs {{final|test_acc_best|mean:.4f}} | **wrong**: a tie |
| tuned $b=0$ (5.3) | picks lr 1.0; val gain < 1 point, no test gain | lr {{late|b0|lr}}; val {{late|b0|tail_val|mean:.3f}}; test {{late|b0|test_final|mean:.3f}} | as predicted |
| training acc rises with b (noise memorised) (5.3) | yes† | 1.000 for b in 0.1–0.2 | yes, but lr also differs |
| fresh noise more accurate but less private (5.5) | yes† / yes | {{dp_fresh|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_final|mean:.3f}}; attack improves with k | as predicted, but slower than b/√k |
| perturbed-val lr choice is good for clean accuracy (5.4) | assumed† | not for b ≥ 0.3 | **wrong**: an important limitation |

# Looking at the data (Part 1.1, question 1)

## What is in the files, and the class distribution

The training file has 100 dictionaries, one per user (client). The images come as a Python *list* of 28×28 arrays and so do the labels, so I turn both into arrays first. The test file is one pooled set. Here is what I counted with `python -m fedl.datastats`.

| | |
|---|---|
| train images | {{data|n_train:,}} over {{data|n_clients}} users: {{data|per_client_min}} to {{data|per_client_max}} per user (median {{data|per_client_median:.0f}}) |
| test images | {{data|n_test:,}}, all {{data|n_classes_test}} classes present |
| pixels | in [{{data|pixel_min:.0f}}, {{data|pixel_max:.0f}}]; {{data|frac_pixels_eq_1:.1%}} of all pixels are exactly 1.0 (white background), ink is near 0 |
| classes | 62 (labels 0–9 digits, 10–35 upper case, 36–61 lower case, the LEAF order): {{data|frac_digits:.1%}} digits, {{data|frac_upper:.1%}} upper case, {{data|frac_lower:.1%}} lower case |
| most frequent class | "{{data|majority_class}}" with {{data|majority_frac_train:.2%}} of train and {{data|majority_frac_test:.2%}} of test, so always guessing it gives about 6% |
| rarest class | "{{data|rarest_class}}" with {{data|rarest_count}} train images |
| classes per user | {{data|classes_per_client_min}} to {{data|classes_per_client_max}} (median {{data|classes_per_client_median:.0f}}) |
| label shift between users | median total-variation distance between a user's label distribution and the overall one: {{data|tv_client_to_overall_median:.2f}} (train vs test overall: {{data|tv_train_test:.3f}}) |

![**Class distribution** of the whole training set (top) and of 5 users I picked on purpose: the smallest user, the largest, the one with the fewest classes, the one with the most classes, and a median-size user. Colours: digits, upper case, lower case. Dashed line: uniform 1/62.](../results/figures/data_class_dist.png){width=95%}

The classes are far from balanced. Digits are about 30% of the data even though they are only 10 of the 62 classes, so each digit gets about 3%, while the average letter gets about 1.3%. A few letters beat every digit: "O" (5.8%), "e" (5.3%), "S" (5.1%), "l" (5.0%) and "t" (4.2%). I don't know why; maybe it comes from the forms people filled in. The rarest class is "{{data|rarest_class}}".

The five users show that the data is **not IID**, but mostly in a mild way. The smallest user (25) has only {{data|users|25|n}} images; {{data|users|25|frac_digits:.0%}} of them are digits and it has {{data|users|25|n_classes}} classes. User 36 writes almost no lower-case letters ({{data|users|36|frac_lower:.0%}}) and has only {{data|users|36|n_classes}} classes. The big users (67, 63) look close to the overall picture (TV distance {{data|users|67|tv_to_overall:.2f}} and {{data|users|63|tv_to_overall:.2f}}). People also have different handwriting, which a histogram can't show. I suspect that matters more here, but I didn't run an experiment that separates the two (Section 3.6 changes both at once).

![Left: images per user. Middle: classes per user. Right: classes per user in the 80% train and 20% val split.](../results/figures/data_sizes.png){width=92%}

## Duplicate images (edge case)

I hashed every image and found **{{data|dup_groups}} pairs of exact duplicates** in the training data. Both copies always have the same label:

* **{{data|dup_adjacent_same_client}} pairs are two consecutive images of the same user** (index *i* and *i*+1), one
  pair in each of {{data|dup_adjacent_same_client}} users. That is too regular for someone writing the same character twice,
  so my guess is that it comes from how the subset was made.
* **{{data|dup_cross_client}} pairs are shared between users 82 and 83.**
* **{{data|test_in_train}} test images are exact copies of a training image** (same label), spread over {{data|test_in_train}} different users.

![Some duplicate pairs. Top row: the copy I keep. Bottom row: the copy I remove. Columns 5–6 are the pairs shared by users 82 and 83.](../results/figures/data_duplicates.png){width=85%}

What I did about it:

1. *I removed the second copy of every pair before the 80/20 split* ({{data|removed_by_dedup}} images removed, {{data|n_after_dedup:,}} left). Otherwise one copy could end up in a user's training data and the other in their validation data. I expected about 81·2·0.8·0.2 ≈ 26 of those, and for them the validation score would just measure memory. Section 3.5 tests whether this matters. It also takes care of the 2 pairs shared by two users.
2. *I left the test set alone.* Changing it would mean using the test data to make a decision. The overlap is only {{data|test_in_train}}/{{data|n_test:,}} = 0.5% of it, so it can move the test accuracy by at most 0.5 points. I also report the accuracy on the 3,603 test images that don't appear in training.

## The 80/20 split (edge cases)

I split each user's data at random, 80% train and 20% validation (`n_val = round(0.2·n_k)`), with the same seed for every run. That
gives {{data|n_train_split:,}} train and {{data|n_val_split:,}} validation images.

* **Some classes are missing from a user's validation split.** A user's val split has only {{data|val_classes_per_client_min}}–{{data|val_classes_per_client_max}} classes (median {{data|val_classes_per_client_median:.0f}}). For {{data|clients_with_val_class_missing_from_train}} of 100 users there is a val image whose class isn't in their own training data ({{data|frac_val_images_class_unseen_locally:.1%}} of all val images). I can't stratify, because users often wrote a class only once. I think it's fine for FedAvg, since all val splits **together** contain all {{data|pooled_val_classes}} classes (at least {{data|pooled_val_min_count}} images each) and their label mix is close to the training one (TV distance {{data|tv_pooled_train_val:.3f}}). It does hurt the *local-only* baseline (Section 3.4), because nobody can predict a class they never saw. For per-class accuracy, a class with no examples counts as "undefined", not as 0.
* **Small users.** The smallest user has {{data|per_client_min}} images (117 after removing its duplicate), so 94 for training and 23 for validation. Its own val accuracy is very noisy, so I only make decisions with the numbers over all users.

# How I built it

## FedAvg

The server keeps the weights $w$ of the 784 $\rightarrow$ 128 $\rightarrow$ 62 network (ReLU). In every round $t$ it does this (`fedl/fedavg.py`):

1. **Pick clients.** It draws $m=\max(1,\lfloor C\cdot K+10^{-9}\rfloor)$ of the $K=100$ clients at random, without repeats.
2. **Train locally.** Each picked client starts from $w$ and runs $E$ epochs of plain mini-batch SGD (batch $B$, learning rate $\eta$, no momentum, no weight decay) on its own training data. The order is reshuffled every epoch and the last batch may be smaller. The client's random seed comes from (run seed, round, client id), so it doesn't matter which process runs it.
3. **Average.** The results are **sorted by client id** and averaged with weights $a_k=n_k/\sum_{j\in S_t}n_j$, where $n_k$ is the number of training images of client $k$ (the server knows it). Every round the code checks that the weights sum to 1 ($|\sum_k a_k-1|<10^{-12}$). The sum is done in float64.
4. **Measure.** The *global* model is tested on all 100 clients' training data and on all their validation data. I keep the model with the best val accuracy as `best.pt` and the last one as `final.pt`.

**Same seed, same result? Only on the same GPU model.** I found this out late. The same centralized run (lr 0.3, same seeds) on a GTX 1080 and on an RTX 2080 Ti is identical after one epoch and then slowly drifts apart through rounding. The best val accuracy of a seed differed by up to 0.3 points. My runs used both GPU models, so please don't read much into differences that small. The exact comparisons in this report (Ray, $b=0$) each used one GPU model.

I used plain SGD on purpose. It's what McMahan et al. (2017) use, and it makes the exact test in Section 3.5 possible.

**One speed trick.** This network is so small that the CPU on deepdish is the slow part, not the GPU. One autograd step took 1.4 ms, and writing the backpropagation by hand brought it down to 0.5 ms. So I train with the hand-written version. To be safe, the `manual_grad` test compares it with autograd, and they agree to {{validation|manual_grad|max_abs_diff|torch.float64:.1e}} in float64. The test in Section 3.5 also compares against a PyTorch optimizer that shares no code with mine.

\newpage

## Choices I made

| Decision | Why |
|---|---|
| Network input $1-X$ (ink = 1, background = 0), done inside the model | For an MLP this is only an affine change of the first layer, so the set of functions is the same. With a zero background most inputs are 0, which in my understanding makes SGD better behaved. In Part 2 the noise is added to the handout's $X$ *before* this inversion, so $X'=X+\varepsilon$ is exactly the handout's mechanism |
| Remove exact duplicates before the split; keep the test set unchanged | Section 1.2 |
| Fixed per-client 80/20 split (same for every run) | The split belongs to the problem; comparisons between runs use the same data |
| $m=\lfloor C\cdot K\rfloor$ with a small tolerance, at least 1 | "C no more than 10%" means at most $C\cdot K$ clients. Without the tolerance, `int(0.29*100)` = 28 because 0.29·100 = 28.999999999999996 in floating point (`invariants` test) |
| Sample-size weights $n_k$ | FedAvg's weighting; it makes one round equal to a GD step on the union of the selected clients' data (Section 3.5) |
| Sort results by client id | Float32 addition is not associative; the order in which Ray returns results must not change the model (Section 4) |
| 1000 communication rounds for every main run | All configurations get the same communication budget, so "accuracy after $T$ rounds" is a fair comparison |
| Hyperparameters chosen by the mean aggregated **validation** accuracy over the last 20 rounds, averaged over seeds | Less noisy than the single best round; never uses test data (`fedl/choose.py`) |
| Report both `best.pt` (round with best val accuracy) and `final.pt` | `best.pt` is early stopping on validation data; `final.pt` shows what training ends with |

## Edge cases

| Edge case | How it is handled | How I checked it |
|---|---|---|
| $C\cdot K$ not a whole number (e.g. $C=0.025$, $0.29$, $0.001$) | floor with $10^{-9}$ tolerance, at least 1 client | table in `invariants`: $m(0.29)=29$, $m(0.025)=2$, $m(0.001)=1$ |
| Same client twice in a round | sampling without replacement | `invariants`: 0 duplicates in 2,000 rounds; participation counts pass a $\chi^2$ test |
| Aggregation weights not summing to 1 | normalised over the *selected* clients, asserted every round | logged per round; the first-10-rounds trace shows sums of 1 up to $10^{-16}$ |
| Clients of very different size (118 vs 393 images) | weights $n_k$ | negative control with uniform weights (Section 3.5) |
| Client order / parallel completion order | sort by client id | `order_sensitivity`, `ray_equiv` |
| Last mini-batch smaller than $B$; $B\geq n_k$ | partial batch kept; $B\geq n_k$ (or $B=0$) = full batch in natural order | GD-equivalence test uses $B=0$ |
| Val split missing classes; classes seen only in val | metrics on the pooled val set (all 62 classes); per-class accuracy undefined (not 0) for absent classes | Section 1.3 |
| Duplicates inside a user / across users / in test | removed before the split; test kept, accuracy also reported without the overlap | `dup_leak` (Section 3.5) |
| Divergence (lr too large, large noise) | non-finite weights $\rightarrow$ run stops, keeps the last finite model, and is marked "diverged" | it happened in the DP lr sweep for lr = 2 at $b=1$ and lr ≥ 1 at $b\geq1.5$ (Section 5.4) |
| Test data leaking into choices | selection script reads only val metrics; training now uses `load_train`, which does not open the test file | I logged the files opened while building the training data (this is how I found the loader issue, see page 2) |
| More than one GPU visible / no GPU | hard error at start-up | `fedl/common.py:get_device` |

# Part 1.1: FedAvg

## Trying different learning rates, C and E (questions 3 and 4)

I tuned in two steps. Each time I looked at the validation accuracy, averaged over the last 20 of 1000 rounds:

1. **Learning rate** at $C=0.1$, $E=5$, $B=32$, 2 seeds, lr from 0.01 to 3.
2. **$C\times E$ grid** with that lr: $C\in\{0.02,0.05,0.1\}$ (2, 5, 10 clients per round; the handout allows at most 10%) and $E\in\{1,5,10,20\}$, 3 seeds each, 36 runs.

![**Learning-rate sweep.** Left: val accuracy vs round (band = min–max over 2 seeds). Right: train and val accuracy at the end (mean of the last 20 rounds) vs lr.](../results/figures/p1_lr_sweep.png){width=95%}

This is the shape I was hoping for. A small lr is slow (0.01: {{lr_sweep|0.01|tail20_val|mean:.3f}}), then there's a wide top (0.1: {{lr_sweep|0.1|tail20_val|mean:.3f}}, **0.3: {{lr_sweep|0.3|tail20_val|mean:.3f}}**, 1.0: {{lr_sweep|1.0|tail20_val|mean:.3f}}). At 2.0 it gets shaky ({{lr_sweep|2.0|tail20_val|mean:.3f}}), and at 3.0 it falls apart ({{lr_sweep|3.0|tail20_val|mean:.3f}}, about chance). The best value is in the middle of what I tried, so I went with 0.3.

![**C × E grid**, mean ± sd over 3 seeds of the last 20 rounds. Left: validation accuracy. Middle: training accuracy. Right: the gap between them.](../results/figures/p1_grid_heatmap.png){width=100%}

![**Learning curves of the grid.** Left: $C=0.1$ and different $E$. Right: $E=5$ and different $C$. Top: validation, bottom: training accuracy (band = min–max over 3 seeds).](../results/figures/p1_grid_curves.png){width=92%}

What I see here:

* **More clients per round helps**, for every $E$. At $E=1$ the val accuracy goes {{grid|C=0.02,E=1|val|mean:.3f}} $\rightarrow$ {{grid|C=0.05,E=1|val|mean:.3f}} $\rightarrow$ {{grid|C=0.1,E=1|val|mean:.3f}} for $C$ = 0.02 $\rightarrow$ 0.05 $\rightarrow$ 0.1. The $C=0.02$ curves are also more jumpy. To put a number on it, I took the standard deviation of the change in val accuracy from one round to the next (last 300 rounds, $E=5$): {{fluctuation_E5|0.02|mean:.4f}}, {{fluctuation_E5|0.05|mean:.4f}} and {{fluctuation_E5|0.1|mean:.4f}} for $m$ = 2, 5, 10. I expected it to shrink with $m$. If it went like $1/\sqrt{m}$, the ratio between $m=2$ and $m=10$ would be $\sqrt{5}=2.2$; I got {{fluctuation_E5|0.02|mean:.4f}}/{{fluctuation_E5|0.1|mean:.4f}}, which is a bit more. I'm not sure why. Maybe with 2 clients one unusual writer can pull the model a lot.
* **More local epochs start faster but end lower.** With $C=0.1$, it takes {{grid|C=0.1,E=5|rounds_to_075|mean:.0f}} rounds to reach 75% val accuracy with $E=5$ and {{grid|C=0.1,E=20|rounds_to_075|mean:.0f}} with $E=20$, but {{grid|C=0.1,E=1|rounds_to_075|mean:.0f}} with $E=1$. After 1000 rounds it's the other way around: {{grid|C=0.1,E=1|val|mean:.3f}} ($E=1$), {{grid|C=0.1,E=5|val|mean:.3f}}, {{grid|C=0.1,E=10|val|mean:.3f}}, {{grid|C=0.1,E=20|val|mean:.3f}} ($E=20$). The *training* accuracy is higher for large $E$ ({{grid|C=0.1,E=20|train|mean:.3f}} vs {{grid|C=0.1,E=1|train|mean:.3f}}), so the gap grows from {{grid|C=0.1,E=1|gap|mean:.3f}} to {{grid|C=0.1,E=20|gap|mean:.3f}}. To me this looks like overfitting: a client goes over its ~250 images 20 times per round. Client drift could also play a part, and I can't tell the two apart with these runs. The centralized model overfits in a similar way (Section 3.4): its val accuracy peaks around epoch {{baselines|central|best_epoch|mean:.0f}} and then drops.
* Different seeds give similar results (most standard deviations are 0.001–0.004). So I believe differences of about 0.01, but 0.002–0.003 could just be noise with 3 seeds.

**I picked $C=0.1$, $E=1$, $B=32$, lr = 0.3.** It had the best score by the rule I set before (and also the best single round: {{grid|C=0.1,E=1|best_val|mean:.3f}}). This depends on having 1000 rounds. With only ~200 rounds, $E=5$ would win ({{grid|C=0.1,E=5|val_at_200|mean:.3f}} vs {{grid|C=0.1,E=1|val_at_200|mean:.3f}} at round 200). If communication were expensive, I'd probably pick $E=5$.

After picking, I checked two more things (2 seeds each):

* *Was lr = 0.3 (tuned at E = 5) right for E = 1?* lr 0.1: {{lr_e1|0.1|tail_val|mean:.3f}}; **0.3: {{lr_e1|0.3|tail_val|mean:.3f}}**; 1.0: {{lr_e1|1.0|tail_val|mean:.3f}}. So lr = 1.0 would have been about half a point better on validation. I kept 0.3 because I had fixed the rule before and the difference is small. It would have been better to tune lr and $E$ together.
* *Batch size* (lr fixed at 0.3): B = 8: {{batch|8|tail_val|mean:.3f}}, 16: {{batch|16|tail_val|mean:.3f}}, **32: {{batch|32|tail_val|mean:.3f}}**, 64: {{batch|64|tail_val|mean:.3f}}, full batch: {{batch|0|tail_val|mean:.3f}}. Full batch is much worse, because then each client takes only one step per round. B = 16 is about 0.4 points better on val than 32, but took {{batch|16|seconds|mean:.0f}} s instead of {{batch|32|seconds|mean:.0f}} s.

## Results with the settings I picked (questions 2, 3 and 5)

Five seeds (0–4) of $C=0.1$ ($m=10$ clients per round), $E=1$, $B=32$, lr = 0.3, 1000 rounds.

![**Aggregated training and validation loss (left) and accuracy (right) of the global model vs communication round**, 5 seeds (line = mean, band = min–max). Dotted: always predicting the majority class.](../results/figures/p1_main_curves.png){width=98%}

| | mean ± sd over 5 seeds |
|---|---|
| final aggregated train accuracy / loss | {{final|final_train|mean:.4f}} ± {{final|final_train|std:.4f}} / {{final|final_train_loss|mean:.3f}} |
| final aggregated val accuracy / loss | {{final|final_val|mean:.4f}} ± {{final|final_val|std:.4f}} / {{final|final_val_loss|mean:.3f}} |
| best aggregated val accuracy (round) | {{final|best_val|mean:.4f}} ± {{final|best_val|std:.4f}} (round {{final|best_round|mean:.0f}} on average) |
| **test accuracy, `best.pt`** (3,621 images) | **{{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}}** |
| test accuracy, `final.pt` | {{final|test_acc_final|mean:.4f}} ± {{final|test_acc_final|std:.4f}} |
| test accuracy on the 3,603 test images not in train (`best.pt`) | {{final|test_acc_best_no_overlap|mean:.4f}} ± {{final|test_acc_best_no_overlap|std:.4f}} |
| test loss (`best.pt`) | {{final|test_loss_best|mean:.3f}} |

**The test accuracy is {{final|test_acc_best|mean:.1%}} ± {{final|test_acc_best|std:.1%}}** (the five seeds: {{final|test_acc_best|values|0:.4f}}, {{final|test_acc_best|values|1:.4f}}, {{final|test_acc_best|values|2:.4f}}, {{final|test_acc_best|values|3:.4f}}, {{final|test_acc_best|values|4:.4f}}). It's very close to the validation accuracy, so I don't think my tuning overfit the validation set much. Leaving out the 18 test images that also appear in training changes it by less than 0.001.

About the curves: the loss drops fast in the first ~100 rounds and slowly after that. Train and val stay together until about round 100. Then the train loss keeps going down to {{final|final_train_loss|mean:.2f}}, while the val loss levels off at {{final|final_val_loss|mean:.2f}}. The val loss was still going down a little near the end (lowest at round {{final|min_val_loss_round|mean:.0f}} on average), so it hadn't started to rise, but most of the later progress is only on the training data. The five seeds are so close that the bands are hard to see.

![**Per-class test accuracy** of the chosen model (mean of 5 seeds). Blue: digits, orange: upper case, green: lower case.](../results/figures/p1_per_class.png){width=95%}

Where does it go wrong? Digits get {{final|digit_acc:.2f}}, upper case {{final|upper_acc:.2f}}, and lower case only {{final|lower_acc:.2f}} (mean per-class accuracy). The worst ones are all lower case ("{{final|worst_classes|0|c}}" {{final|worst_classes|0|acc:.2f}}, "{{final|worst_classes|1|c}}" {{final|worst_classes|1|acc:.2f}}, "{{final|worst_classes|2|c}}" {{final|worst_classes|2|acc:.2f}}, "{{final|worst_classes|3|c}}" {{final|worst_classes|3|acc:.2f}}, "{{final|worst_classes|4|c}}" {{final|worst_classes|4|acc:.2f}}). Some look just like their upper-case version ("o" 0.15 vs "O" 0.92, "z" 0.24 vs "Z" 0.53, "v" 0.17 vs "V" 0.51), so my guess is that the model goes for the more common one. I doubt any model could get all of these right. Each lower-case class has only a few dozen test images, so these numbers are noisy.

## Watching the first 10 rounds

To see what really happens inside, I saved everything about the first 10 rounds of seed 0: which clients were picked, their weights, their loss before and after training, and how big and how similar their updates were.

![**First 10 rounds (seed 0).** Top left: for every selected client, its training loss under the global model at the start of the round (blue), after its own local epoch (orange) and under the new global model (green); black = global loss on all train data. Top right: size of the client updates and of the global update, and mean cosine between client updates. Bottom: cosine similarity matrices between the 10 client updates in rounds 1, 2, 5, 10.](../results/figures/p1_trace10.png){width=100%}

What I saw:

* **The weights sum to 1** every round (off by at most $10^{-16}$), and the new global model matches the weighted average of the clients to {{trace|agg_check:.1e}}, which is float32 rounding.
* **The global loss goes down every round**, in {{trace|loss_decreased_rounds}} of 10 rounds (4.14 $\rightarrow$ {{trace|train_loss_after|9:.2f}}).
* **A client's own loss usually goes down when it trains**, but only for {{trace|local_lt_before:.0%}} of the 100 client updates. The others are the orange points *above* the blue ones (e.g. round 3). I didn't expect that. I think with lr = 0.3 and an untrained model, 8 steps can overshoot. It seems harmless, because each client is averaged with nine others and the global loss still goes down.
* **Averaging takes back part of the progress.** For {{trace|global_after_gt_local:.0%}} of the updates, the client's loss is higher under the new global model than under its own local model (green above orange). I think this is the price of averaging different writers, and maybe why a large $E$ helps less later.
* **Clients agree less over time.** The average cosine between two client updates is {{trace|mean_cos|0:.2f}} in round 1 and {{trace|mean_cos|9:.2f}} in round 10. At first I think everyone learns the same thing (which classes are common), and later it gets more personal. Over the first 10 rounds at $E=5$ the cosine is {{trace|mean_cos_iid_E5:.2f}} for IID data, {{trace|mean_cos_natural_E5:.2f}} for the real users and {{trace|mean_cos_pathological_E5:.3f}} for the extreme split. That order makes sense to me, though I hadn't written it down before.
* One surprise: the val accuracy after round 2 ({{trace|val_acc_after|1:.3f}}) is *lower* than after round 1 ({{trace|val_acc_after|0:.3f}}), and it equals the majority-class rate, even though the loss went down. Maybe the model was mostly guessing "O" for a moment. By round 10 it's at {{trace|val_acc_after|9:.3f}}.

## Comparing with simple baselines

* **Majority class** (always "O"): {{baselines|majority|val_acc:.3f}} val accuracy. A client predicting its own most frequent class: {{baselines|majority|local_majority_val_acc:.3f}}.
* **Local only**: every client trains its own model on its own train split (same network, lr, $B$), no communication; the number of epochs ({{baselines|local_only|best_epoch|0}} for seed 0) is chosen on the clients' own val splits. Accuracy on their own val splits: **{{baselines|local_only|own_val|mean:.3f}}**; on everybody's val data (so, reading other people's writing): only {{baselines|local_only|pooled_val|mean:.3f}}.
* **Centralized**: one model trained with the same SGD on the pooled train data (3 seeds). Best val accuracy {{baselines|central|best_val|mean:.3f}} at epoch {{baselines|central|best_epoch|mean:.0f}} on average, then it overfits (train accuracy {{baselines|central|tail_train|mean:.3f}}, val {{baselines|central|tail_val|mean:.3f}} after 200 epochs). Test accuracy of `best.pt`: {{baselines|central|test_best|mean:.4f}} ± {{baselines|central|test_best|std:.4f}}. These runs (and the figure) use the FedAvg lr of 0.3. Later I tuned the centralized lr as well (0.01, 0.03, 0.1, 0.3, 1.0; 3 seeds; I wrote down the rule first): best val accuracy {{late|central|0.01|best_val|mean:.3f}}, {{late|central|0.03|best_val|mean:.3f}}, {{late|central|0.1|best_val|mean:.3f}}, {{late|central|0.3|best_val|mean:.3f}}, {{late|central|1.0|best_val|mean:.3f}}. **lr {{late|central_lr}} is best: val {{late|central_chosen|best_val|mean:.4f}} ± {{late|central_chosen|best_val|std:.4f}}, test {{late|central_chosen|test_best|mean:.4f}} ± {{late|central_chosen|test_best|std:.4f}}.**

![Left: validation accuracy of the bounds and of FedAvg (best round; error bars = sd over seeds). Right: learning curves of the local-only (mean over clients) and centralized baselines.](../results/figures/p1_baselines.png){width=95%}

On validation I got the order I expected: majority $\ll$ local only < FedAvg ≤ centralized (FedAvg {{final|best_val|mean:.4f}}, tuned centralized {{late|central_chosen|best_val|mean:.4f}}). On the *test* set, the tuned centralized model ({{late|central_chosen|test_best|mean:.4f}} ± {{late|central_chosen|test_best|std:.4f}}) and FedAvg ({{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}}) are the same. I had predicted centralized would be slightly better, so I was wrong there. I was surprised the gap is so small. Maybe the users are not that different from each other (Section 3.6), and the small network is what holds it back. Working together pays off for most users, though: {{perclient|frac_clients_fedavg_better:.0%}} of them get a better accuracy from the global model than from their own.

![Left: val accuracy of the global FedAvg model on each client's val split vs the client's size (colour = number of classes). Right: the same against the local-only model of that client; dots above the diagonal are clients that gain from federation.](../results/figures/p1_perclient.png){width=92%}

The global model's accuracy on single clients goes from {{perclient|min:.2f}} to {{perclient|max:.2f}} (median {{perclient|median:.2f}}). Bigger clients tend to do better (r = {{perclient|corr_size:.2f}}). Part of that is probably noise, since the smallest client has only 23 val images.

## How I checked FedAvg (validation tests)

### Does FedAvg turn into plain gradient descent when it should?

If every client takes part ($C=1$) and takes one full-batch step ($E=1$), FedAvg should be the same as normal gradient descent on all the data, because
$w-\eta\sum_k\frac{n_k}{n}\nabla L_k(w)=w-\eta\nabla L(w)$ when $L=\sum_k\frac{n_k}{n}L_k$. So the two should match up to rounding in every round. I like this test because it checks the client training, the weights and the averaging all at once. I expected a difference of about $10^{-15}$ in float64.

I ran 20 rounds in float64 with lr 0.1 (`gd_equiv`) and compared with `torch.optim.SGD` on the pooled data. The biggest difference over all rounds and all 108,478 parameters is **{{validation|gd_equiv|max_over_rounds:.1e}}** (for scale, one step changes a weight by up to {{validation|gd_equiv|first_step_max_abs_change:.1e}}). In float32 it's {{validation|gd_equiv|float32_max_abs_diff:.1e}} after one round. A test that can't fail isn't worth much, so I also tried two things that *should* break it:

* uniform weights $1/K$ instead of $n_k/n$: difference {{validation|gd_equiv|max_abs_diff_uniform_weights:.1e}} after one round (more than 11 orders of magnitude larger);
* $E=2$ compared with two GD steps: {{validation|gd_equiv|max_abs_diff_E2_vs_2GDsteps:.1e}}.

![Left: FedAvg vs GD per round (float64) and the two controls. Right: deviation of FedAvg with E = 2 from two GD steps vs the learning rate.](../results/figures/val_gd_equiv.png){width=92%}

I also used this to check something else. With $E=2$, each client takes its second step from its *own* point, so the difference from two normal GD steps is $\eta^2\sum_k\frac{n_k}{n}H_k\nabla L_k - \eta^2 H\nabla L$, which grows with the square of the lr. So I expected a slope of 2 on a log-log plot, and I got
**{{validation|gd_equiv|e2_loglog_slope:.2f}}** over lr from 0.003 to 0.3. The slope between neighbouring points is 1.72, 1.73,
1.99 and 2.02 (from small to large lr). It is close to 2, but too low at the *small*
learning rates, where I thought the theory should fit best. I don't know why. The differences there
(L2 norm about $10^{-6}$ at lr 0.003) are far too big to be rounding. Maybe it's the kinks in the ReLU, but I haven't tested that. As I understand it, this difference is "client drift" in its simplest form.

I did the same with a random 10% of the clients (`subset_gd`, lr 0.2). FedAvg matches one GD step on those 10 clients' data to {{validation|subset_gd|max_abs_diff:.1e}}, so the weights are normalised over the *selected* clients, as they should be.

### Some smaller checks

* **lr = 0 should do nothing.** After 5 rounds the weights change by exactly {{validation|invariants|lr0_max_change}} and the val accuracy stays the same. *This failed the first time!* The weights moved by $4.5\times10^{-8}$, because averaging ten identical float32 vectors isn't exact. It was harmless, but I switched the averaging to float64 and now it's exactly 0.
* **Averaging identical models** gives the same model back: difference {{validation|invariants|identical_models_agg_diff}}.
* **Number of clients per round:** `int(C*K)` gives {{validation|invariants|m|0.29|naive_int}} for C = 0.29 and {{validation|invariants|m|0.57|naive_int}} for C = 0.57; mine gives {{validation|invariants|m|0.29|mine}} and {{validation|invariants|m|0.57|mine}}. C = 0.001 gives 1 client, not 0.
* **Every client gets picked equally often.** Over 2,000 fake rounds with C = 0.1, each client was picked {{validation|invariants|sampler_counts_min:.0f}}–{{validation|invariants|sampler_counts_max:.0f}} times (200 expected), $\chi^2$ p = {{validation|invariants|sampler_chi2_p:.2f}}, and nobody was picked twice in the same round.

### Checks with real training runs

* **Shuffled labels.** If I shuffle the labels within each client, there is nothing to learn. Val accuracy ends at {{controls|shuffle|tail_val|mean:.3f}} (best {{controls|shuffle|best_val|mean:.3f}}), about the majority-class level ({{baselines|majority|val_acc:.3f}}), while training accuracy creeps up to {{controls|shuffle|tail_train|mean:.3f}} from memorising. That's what I expected, so it seems the pipeline doesn't give the labels away. It says nothing about the duplicates, since they're removed in these runs.
* **Equal weights instead of $n_k$** (2 seeds): {{controls|uniformw|tail_val|mean:.4f}} vs {{batch|32|tail_val|mean:.4f}} with $n_k$ (same two seeds, last 20 rounds). Almost no difference, which makes sense because the clients have similar sizes (118–393). The weights only show up in the exact test above.
* **Can it memorise one client?** (`overfit_one_client`) I expected ~100% training accuracy after 300 epochs on one client's data. *That was wrong*: with lr 0.1 I got {{validation|overfit_one_client|epoch300_lr01|0:.3f}}, {{validation|overfit_one_client|epoch300_lr01|1:.3f}}, {{validation|overfit_one_client|epoch300_lr01|2:.3f}} for three clients. After 600 epochs every run is at ≥ {{validation|overfit_one_client|min_final:.3f}} (1.000 with lr 1.0), and the client's own val accuracy stays around {{validation|overfit_one_client|val_final_mean:.2f}}. So it can memorise, it's just slower than I thought.

### Do the duplicates matter?

To see if removing duplicates was worth it, I trained two runs *without* removing them (`dup_leak`). Then {{validation|dup_leak|n_straddling}} val images have an exact copy in the same client's training data (I expected about 26). The accuracy on those is **{{validation|dup_leak|seed0|acc_straddling:.3f}}** vs {{validation|dup_leak|seed0|acc_other:.3f}} on the other val images (seed 0; seed 1: {{validation|dup_leak|seed1|acc_straddling:.3f}} vs {{validation|dup_leak|seed1|acc_other:.3f}}). I had predicted about 100%, so **I was wrong**. But the test is weak: with 25 images, one image is worth 4 points and the standard error is about 8 points. I can't tell 0.80 from the 0.89 the model gets on its training images. With $E=1$ the model doesn't really memorise its training data, which is probably why my guess was too high. The effect on the total val accuracy is below 0.01 points. I still remove them, because a val image shouldn't also be a training image.

## What if the data were split between clients differently?

How much does it cost that the data is spread over different writers? To find out, I kept all train and val images **exactly the same** and only changed who holds which one: *natural* (each writer's own data), *IID* (shuffled and dealt back out), and *pathological* (sorted by label so that each client gets 2 chunks, about 2 classes, like in McMahan et al.). I tried $E\in\{1,5,20\}$ with 2 seeds.

![Validation accuracy for the three partitions (band = min–max over 2 seeds).](../results/figures/p1_partition.png){width=100%}

| partition | E = 1 | E = 5 | E = 20 | val at round 50, E = 1 / 5 / 20 |
|---|---|---|---|---|
| IID | {{partition|iid,E=1|val|mean:.3f}} | {{partition|iid,E=5|val|mean:.3f}} | {{partition|iid,E=20|val|mean:.3f}} | {{partition|iid,E=1|val_at_50|mean:.3f}} / {{partition|iid,E=5|val_at_50|mean:.3f}} / {{partition|iid,E=20|val_at_50|mean:.3f}} |
| natural | {{partition|natural,E=1|val|mean:.3f}} | {{partition|natural,E=5|val|mean:.3f}} | {{partition|natural,E=20|val|mean:.3f}} | {{partition|natural,E=1|val_at_50|mean:.3f}} / {{partition|natural,E=5|val_at_50|mean:.3f}} / {{partition|natural,E=20|val_at_50|mean:.3f}} |
| pathological | {{partition|pathological,E=1|val|mean:.3f}} | {{partition|pathological,E=5|val|mean:.3f}} | {{partition|pathological,E=20|val|mean:.3f}} | {{partition|pathological,E=1|val_at_50|mean:.3f}} / {{partition|pathological,E=5|val_at_50|mean:.3f}} / {{partition|pathological,E=20|val_at_50|mean:.3f}} |

Compared with what I predicted:

1. *IID ≥ natural $\gg$ pathological.* Yes. The real users cost only about one point compared with IID. The extreme split costs about 8 points and is slower and more jumpy. So I think the real users aren't that different from each other.
2. *A larger E makes non-IID data worse.* **Only partly.** Early on (round 50) the gap does grow with $E$. After 1000 rounds it's {{partition|iid,E=1|val|mean:.3f}} − {{partition|natural,E=1|val|mean:.3f}} at $E=1$, smaller at $E=5$ and largest at $E=20$, so there's no steady trend. For the extreme split, a larger $E$ didn't hurt at all, which surprised me. Maybe with lr 0.3 and ~127 images per chunk, a client already knows its few classes after one epoch. I only have 2 seeds and the final differences are about one point, so I wouldn't conclude much from this.

# Part 1.2: Running clients in parallel with Ray

## How it works

* **One actor per picked client.** At the start of a round the server makes a `ClientActor` for each of the 4 clients, calls `train.remote(...)` on all 4, waits with `ray.get`, and kills them with `ray.kill`. So there are never more than 4, as the handout asks.
* **Resources.** Each actor gets `num_cpus=1, num_gpus=0.25`. Ray starts with 1 GPU and 4 CPUs, so the 4 actors share one card at the same time. That's within the limit of 1 CPU and 1 GPU per client.
* **No data sharing.** Every client's training data goes into Ray's object store once. An actor only gets the references to *its own* client's images and labels. The global weights go in once per round.
* **The actor does the training**, with the same `local_update` function as the sequential version and a seed from (run seed, round, client id). It sends back the new weights, $n_k$ and some timings.
* **The server averages**, after sorting by client id, so it doesn't matter who finishes first.
* **Settings:** 4 clients per round ($C=0.04$), everything else as in Part 1.1 ($E=1$, $B=32$, lr 0.3), 1000 rounds, seed 0.

## Results

![**Part 1.2: aggregated training and validation loss (left) and accuracy (right) of the global model with Ray**, seed 0. Black dotted: the sequential run with the same seed (it lies exactly on the orange line). Grey band: two more sequential seeds of the same configuration.](../results/figures/p2_ray_curves.png){width=98%}

| | Ray run (seed 0) |
|---|---|
| final train / val accuracy | {{ray|final_train:.4f}} / {{ray|final_val:.4f}} |
| best val accuracy (round) | {{ray|best_val:.4f}} (round {{ray|best_round}}) |
| **test accuracy (`best.pt`)** | **{{ray|test_best:.4f}}** (`final.pt`: {{ray|test_final:.4f}}) |
| same configuration, sequential, seeds 0–2: test accuracy (`best.pt`) | {{ray|seq_test|mean:.4f}} ± {{ray|seq_test|std:.4f}} |
| wall-clock time, 1000 rounds | Ray {{ray|seconds:.0f}} s · sequential {{ray|seq_seconds:.0f}} s |

**The test accuracy with Ray is {{ray|test_best:.1%}}.** That's about the same as in Part 1.1 ({{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}} over 5 seeds), even with 4 clients per round instead of 10. Three sequential seeds of this setup give {{ray|seq_test|mean:.4f}} ± {{ray|seq_test|std:.4f}}. The best val accuracy is a bit lower ({{ray|best_val:.4f}} vs {{final|best_val|mean:.4f}}), which fits with what I saw in the grid: more clients help, but only a little.

## How I checked the Ray version (validation tests)

**Is it the same as without Ray?** The random seeds depend only on (seed, round, client id) and the results are sorted, so Ray should give *exactly* the same model as the sequential code. I predicted a difference of exactly 0.

* `ray_equiv` (15 rounds, seed 7): largest weight difference **{{validation|ray_equiv|max_abs_weight_diff}}**, largest val-accuracy difference {{validation|ray_equiv|max_val_acc_diff}}.
* `ray_full_equiv` (the 1000-round run above vs the sequential twin, same machine and GPU model): final-weight difference **{{validation|ray_full_equiv|final_max_abs_diff}}**; of the {{validation|ray_full_equiv|rounds_compared}} logged rounds, {{validation|ray_full_equiv|rows_with_any_difference}} differ in any logged value (losses, accuracies, chosen clients). In the figure, the sequential line lies exactly on the Ray line.
* `order_sensitivity` shows why the sort is needed: aggregating the same 10 client results in reverse order *without* sorting changes the weights by {{validation|order_sensitivity|diff_unsorted_reverse:.1e}} (float32 addition depends on the order). Over 1000 rounds that could grow into different curves. With sorting the difference is {{validation|order_sensitivity|diff_sorted}}.

For me, "exactly 0" says more than "the curves look close". It means each actor really trained on the right data with the right seed and weights.

**Are there really only 4 actors?** I counted the `ClientActor`s that Ray lists as ALIVE. It was always {{ray|alive_during|0}} during a round and {{ray|alive_before|0}} at the start of the next one (all {{ray|rounds_logged}} rounds). In total {{ray|distinct_pids}} different processes were used, so each of the 4 × {{ray|rounds_logged}} actors got a new one and none were reused.

![**Ray actor timeline** of the first rounds (non-standard plot). Each bar is one actor: grey = start-up (new process, CUDA, receiving the client data), blue = local training, orange line = end of the round.](../results/figures/p2_ray_timeline.png){width=98%}

**Is it faster? Not at all, and I didn't expect it to be this bad.** A Ray round took {{ray|round_seconds|mean:.1f}} ± {{ray|round_seconds|std:.1f}} s, but each actor only trained for {{ray|train_seconds|mean:.2f}} s. The other {{ray|startup_seconds|mean:.1f}} s is start-up: a new Python process that imports PyTorch, starts CUDA and gets the data. The 4 actors start together, but finish starting at slightly different times, so only {{ray|train_overlap_frac|mean:.0%}} of the training time is shared by all four (see the timeline). In total Ray took {{ray|seconds:.0f}} s and the sequential run {{ray|seq_seconds:.0f}} s. For such a small model, making new actors every round costs far more than it saves. It would only pay off if training took much longer than ~10 s, or if actors could stay alive between rounds, which the handout doesn't allow. I also had to copy my conda environment to a local disk, because importing PyTorch from the shared home directory took ~13 s per actor.

## Edge cases with Ray

| Edge case | Handling |
|---|---|
| Results come back in a different order each round | sorted by client id before averaging (bit-identical to sequential) |
| GPU memory / sharing | fractional GPU 0.25 per actor; the model is 0.4 MB, so 4 copies fit easily |
| Actor process sees no GPU although one was requested | the actor raises an error (CUDA enforcement also inside actors) |
| Non-determinism of GPU kernels in different processes | `torch.use_deterministic_algorithms(True)` and a fixed cuBLAS workspace in every actor (passed by `runtime_env`) |
| Read-only numpy arrays from the object store | copied before turning into tensors (PyTorch warned about non-writable arrays) |
| Actors outliving the round | killed explicitly; the ALIVE count before each round is 0 |
| Fewer GPUs/CPUs than actors | Ray queues an actor until resources are free; correctness does not change, only time |

# Part 2: Differential privacy

## What I did, and three choices I had to make

Every client adds noise to its own images before training: $X'=X+\varepsilon$, where each of the 784 entries of $\varepsilon$ comes from Laplace(0, $b$). $X$ is the image as given (background 1.0). The network flips it to $1-X'$ afterwards, so the noise is exactly the handout's. Everything else is as in Part 1.1 ($C=0.1$, $E=1$, $B=32$, 1000 rounds).

**Choice 1: add the noise once, not every epoch.** Each client draws its noise one time, for its train and val data, and from then on it only has $X'$. As I understand it, the privacy promise is about *one* release of $X'$, and anything computed from $X'$ later is free. With new noise every epoch, each epoch would be another look at the same image, and the privacy cost adds up. A client trains about 100 epochs here ($C=0.1$, 1000 rounds), so ε would be about 100 times larger. Section 5.5 tries this with an attack.

**Choice 2: don't clip $X'$ to [0, 1].** The background is exactly 1.0, so clipping throws away all the positive noise there. A background pixel becomes $\min(1+\varepsilon,1)$, which is $1-b/2$ on average, and an ink pixel at 0 becomes $+b/2$ (for small $b$; the exact formula is in Section 5.5). So clipping takes away about $b$ of the contrast, while without it $\mathbb{E}[X']=X$. Clipping doesn't change the privacy, since it happens after the noise. Flipping the image first doesn't help either, the same thing just happens at 0. In my experiments clipping sometimes helps and sometimes hurts (Section 5.5), so I mostly kept "no clipping" because the handout says $X'=X+\varepsilon$.

**Choice 3: tune the learning rate for every $b$, on the noisy validation data.** Noisy inputs are much larger (std $\sqrt2\,b$ per pixel), so I expected the best lr to change with $b$. A private client only has noisy val data, so I picked the lr by the *noisy* val accuracy (seed 0, lr from 0.003 to 2, 77 runs) and then ran 3 seeds. Just to understand what's going on, I also logged the accuracy on the clean images, which a real client wouldn't share. This turned out to be the most interesting part (Section 5.4).

**What I call what.** Training and validation accuracy are measured on the *noisy* train and val data. Test accuracy is on the clean test set. I also report it on a noisy copy of the test set.

## How private is this on paper? (edge case)

The Laplace mechanism is $\varepsilon_{\text{DP}}$-DP with $\varepsilon_{\text{DP}}=\Delta/b$, where $\Delta$ is how much the data can change (the L1 sensitivity). So it all depends on what I want to protect:

| unit of privacy | sensitivity $\Delta$ | $\varepsilon_{\text{DP}}$ | $b=0.1$ | $b=1$ |
|---|---|---|---|---|
| one pixel value (changes by at most 1) | 1 | $1/b$ | {{eps|3|eps_pixel:.0f}} | {{eps|8|eps_pixel:.0f}} |
| one whole image (all 784 pixels may change) | 784 | $784/b$ | {{eps|3|eps_image:,.0f}} | {{eps|8|eps_image:,.0f}} |
| one user (~318 images) | ~318 · 784 | ~250,000/$b$ | ~2.5 million | ~250,000 |

For a single pixel, $b$ around 1 is a reasonable promise. But I'd want to protect a whole image, and there ε is 784 even at $b=1$ and in the thousands at $b=0.1$. As far as I understand, an ε that large says almost nothing. Also, only the images get noise; the labels aren't protected at all. That's why I also tried an attack.

## Results (questions 1, 2, 3)

![**Noisy images.** Three training images of one user at increasing $b$. Rows 1, 3, 5: $X'$ without clipping (shown on [−1, 2]); rows 2, 4, 6: the same $X'$ clipped to [0, 1].](../results/figures/p3_noisy_images.png){width=72%}

![**Aggregated training (left) and validation (right) accuracy vs communication round** for several noise scales, both on the perturbed data the clients hold. 3 seeds (band = min–max). The lr is the one chosen for each $b$.](../results/figures/p3_dp_curves.png){width=100%}

![**Question 2: final training accuracy and test accuracy vs noise scale $b$** (left, solid lines; mean ± sd over 3 seeds). The dashed line uses the learning rate that the *clean* val split would have chosen (an oracle that a private client does not have). Right: diagnostics of the same runs. Top axis: per-pixel ε = 1/b.](../results/figures/p3_dp_acc_vs_b.png){width=100%}

| $b$ | lr | final train acc (perturbed) | train acc on clean images | val acc (perturbed) | **test acc (clean)** | test acc, oracle lr | test acc on perturbed test |
|---|---|---|---|---|---|---|---|
| 0 | {{dp|0|lr}} | {{dp|0|final_train|mean:.3f}} | {{dp|0|final_train_clean|mean:.3f}} | {{dp|0|final_val|mean:.3f}} | **{{dp|0|test_final|mean:.3f}}** ± {{dp|0|test_final|std:.3f}} | same | {{dp|0|test_noisy_final|mean:.3f}} |
| 0.01 | {{dp|0.01|lr}} | {{dp|0.01|final_train|mean:.3f}} | {{dp|0.01|final_train_clean|mean:.3f}} | {{dp|0.01|final_val|mean:.3f}} | **{{dp|0.01|test_final|mean:.3f}}** ± {{dp|0.01|test_final|std:.3f}} | same | {{dp|0.01|test_noisy_final|mean:.3f}} |
| 0.03 | {{dp|0.03|lr}} | {{dp|0.03|final_train|mean:.3f}} | {{dp|0.03|final_train_clean|mean:.3f}} | {{dp|0.03|final_val|mean:.3f}} | **{{dp|0.03|test_final|mean:.3f}}** ± {{dp|0.03|test_final|std:.3f}} | same | {{dp|0.03|test_noisy_final|mean:.3f}} |
| 0.05 | {{dp|0.05|lr}} | {{dp|0.05|final_train|mean:.3f}} | {{dp|0.05|final_train_clean|mean:.3f}} | {{dp|0.05|final_val|mean:.3f}} | **{{dp|0.05|test_final|mean:.3f}}** ± {{dp|0.05|test_final|std:.3f}} | same | {{dp|0.05|test_noisy_final|mean:.3f}} |
| **0.1** | {{dp|0.1|lr}} | {{dp|0.1|final_train|mean:.3f}} | {{dp|0.1|final_train_clean|mean:.3f}} | {{dp|0.1|final_val|mean:.3f}} | **{{dp|0.1|test_final|mean:.3f}}** ± {{dp|0.1|test_final|std:.3f}} | same | {{dp|0.1|test_noisy_final|mean:.3f}} |
| 0.2 | {{dp|0.2|lr}} | {{dp|0.2|final_train|mean:.3f}} | {{dp|0.2|final_train_clean|mean:.3f}} | {{dp|0.2|final_val|mean:.3f}} | **{{dp|0.2|test_final|mean:.3f}}** ± {{dp|0.2|test_final|std:.3f}} | {{dp_best|0.2|test_final|mean:.3f}} | {{dp|0.2|test_noisy_final|mean:.3f}} |
| 0.3 | {{dp|0.3|lr}} | {{dp|0.3|final_train|mean:.3f}} | {{dp|0.3|final_train_clean|mean:.3f}} | {{dp|0.3|final_val|mean:.3f}} | **{{dp|0.3|test_final|mean:.3f}}** ± {{dp|0.3|test_final|std:.3f}} | {{dp_best|0.3|test_final|mean:.3f}} | {{dp|0.3|test_noisy_final|mean:.3f}} |
| 0.5 | {{dp|0.5|lr}} | {{dp|0.5|final_train|mean:.3f}} | {{dp|0.5|final_train_clean|mean:.3f}} | {{dp|0.5|final_val|mean:.3f}} | **{{dp|0.5|test_final|mean:.3f}}** ± {{dp|0.5|test_final|std:.3f}} | {{dp_best|0.5|test_final|mean:.3f}} | {{dp|0.5|test_noisy_final|mean:.3f}} |
| 0.75 | {{dp|0.75|lr}} | {{dp|0.75|final_train|mean:.3f}} | {{dp|0.75|final_train_clean|mean:.3f}} | {{dp|0.75|final_val|mean:.3f}} | **{{dp|0.75|test_final|mean:.3f}}** ± {{dp|0.75|test_final|std:.3f}} | same | {{dp|0.75|test_noisy_final|mean:.3f}} |
| 1.0 | {{dp|1.0|lr}} | {{dp|1.0|final_train|mean:.3f}} | {{dp|1.0|final_train_clean|mean:.3f}} | {{dp|1.0|final_val|mean:.3f}} | **{{dp|1.0|test_final|mean:.3f}}** ± {{dp|1.0|test_final|std:.3f}} | same | {{dp|1.0|test_noisy_final|mean:.3f}} |
| 1.5 | {{dp|1.5|lr}} | {{dp|1.5|final_train|mean:.3f}} | {{dp|1.5|final_train_clean|mean:.3f}} | {{dp|1.5|final_val|mean:.3f}} | **{{dp|1.5|test_final|mean:.3f}}** ± {{dp|1.5|test_final|std:.3f}} | {{dp_best|1.5|test_final|mean:.3f}} | {{dp|1.5|test_noisy_final|mean:.3f}} |
| 2.0 | {{dp|2.0|lr}} | {{dp|2.0|final_train|mean:.3f}} | {{dp|2.0|final_train_clean|mean:.3f}} | {{dp|2.0|final_val|mean:.3f}} | **{{dp|2.0|test_final|mean:.3f}}** ± {{dp|2.0|test_final|std:.3f}} | same | {{dp|2.0|test_noisy_final|mean:.3f}} |

All numbers are of `final.pt` after 1000 rounds, mean over 3 seeds. "same" = the oracle would choose the same lr.

**Question 1.** With the noise scale I picked, **$b=0.1$** (I explain why below), the training accuracy on the noisy data reaches {{dp|0.1|final_train|mean:.3f}} and the validation accuracy on the noisy data {{dp|0.1|final_val|mean:.3f}} (curves above). **The test accuracy is {{dp|0.1|test_final|mean:.3f}} ± {{dp|0.1|test_final|std:.3f}}** (3 seeds), compared with {{dp|0|test_final|mean:.3f}} without noise.

**Question 3: what does the noise do?** I see three ranges.

1. **$b\leq0.05$: hardly any cost.** Test accuracy stays at {{dp|0.05|test_final|mean:.3f}}–{{dp|0.01|test_final|mean:.3f}} (no noise: {{dp|0|test_final|mean:.3f}}). The noise is small (std {{validation|laplace|b|0.05|std:.3f}} at $b=0.05$) compared with the difference of 1 between ink and background. One thing to watch: the table uses lr 0.3 for $b=0$ but lr 1.0 for these $b$. So I later tuned $b=0$ the same way. It also picks lr {{late|b0|lr}}, with test accuracy {{late|b0|test_final|mean:.3f}} ± {{late|b0|test_final|std:.3f}} (3 seeds), so I can't measure any cost here. With lr fixed at 0.3 (seed 0 only) there is a small loss: {{dp_fixedlr|0.01|test_final:.3f}}, {{dp_fixedlr|0.03|test_final:.3f}}, {{dp_fixedlr|0.05|test_final:.3f}} and {{dp_fixedlr|0.1|test_final:.3f}} for $b$ = 0.01, 0.03, 0.05, 0.1. The higher lr also explains part of the higher training accuracy.
2. **$0.1\leq b\leq0.2$: test accuracy drops, but training accuracy goes *up* to 1.000.** That confused me at first. I think the model memorises the noise: with noise on 784 pixels every image is unique and easy to tell apart. On the *clean* versions of the same training images the accuracy drops ({{dp|0.1|final_train_clean|mean:.3f}} at $b=0.1$, {{dp|0.2|final_train_clean|mean:.3f}} at $b=0.2$). So here the training accuracy mostly shows how well the noise is memorised, and the big gap to the test accuracy looks like overfitting and not like a bug.
3. **$b\geq0.3$: it falls apart.** Test accuracy goes down to {{dp|1.0|test_final|mean:.3f}} at $b=1$ and {{dp|2.0|test_final|mean:.3f}} at $b=2$. That's still well above always guessing the majority class (0.056), so there is some signal left even in very noisy images. The sudden drop of the *training* curve between $b=0.2$ and $0.3$ ({{dp|0.2|final_train|mean:.3f}} $\rightarrow$ {{dp|0.3|final_train|mean:.3f}}) comes mostly from the lr changing from {{dp|0.2|lr}} to {{dp|0.3|lr}} (next section), not just from the noise. You can't see that in the plot.

Two more things I noticed. First, the model does better on clean test images than on noisy ones (at $b=0.1$: {{dp|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_noisy_final|mean:.3f}}). I think that makes sense, because a clean image is the average of the noisy ones it trained on. Second, the noisy validation accuracy is almost the same as the noisy test accuracy, so it's a good guide for *noisy* data but not for clean data.

**Which $b$ would I use? $b=0.1$.** My rule was to take the largest $b$ that stays within about 3 points of the no-noise model on clean *validation* images. At $b=0.1$ the clean val accuracy is {{dp|0.1|final_val_clean|mean:.3f}} vs {{dp|0|final_val_clean|mean:.3f}}; at $b=0.2$ I'd lose about 9 points. (Compared with the tuned $b=0$ model, val accuracy {{late|b0|final_val|mean:.3f}}, the rule picks the same $b$.) The noise is visible (std 0.14 per pixel) and the per-pixel ε is 10. I have to admit two things. I made the rule after seeing the whole table, including the test column, so it's not a blind choice. And a private client wouldn't share clean val data.

**But I don't think $b=0.1$ protects the images much.** The ε for a whole image is 7,840, and in the attack below, {{validation|reid_attack|b|0.1:.1%}} of the noisy images are identified. Real protection starts around $b\approx1$ ({{validation|reid_attack|b|1.0:.1%}} identified), but there the model only gets {{dp|1.0|test_final|mean:.3f}}. So I couldn't find a $b$ that is both private and useful. I think that's because the noise needed to hide 784 pixels also destroys the picture. As far as I know, people usually add noise to the *model updates* instead (DP-SGD, Section 6).

## A surprise when tuning the learning rate

On the noisy val data, the best lr is {{choices|dp_lr|0.1}} for $b\leq0.1$, but it drops to {{choices|dp_lr|0.3}} for $b=0.3$ to $1$ and 0.003 above. On the *clean* val data it would have been {{choices|dp_lr_cleanval_oracle|0.3}} at $b=0.3$ and {{choices|dp_lr_cleanval_oracle|0.5}} at $b=0.5$. This makes a big difference: at $b=0.3$ the test accuracy would be {{dp_best|0.3|test_final|mean:.3f}} instead of {{dp|0.3|test_final|mean:.3f}} (dashed line in the figure).

![**lr tuning for every $b$** (seed 0, accuracy on the perturbed val split, mean of the last 20 rounds). Red = chosen. Zeros at large lr and large $b$ are runs that diverged (non-finite weights) and were stopped.](../results/figures/p3_dp_lr_tuning.png){width=62%}

My guess (I haven't tested it) is this. A large lr lets the model memorise the noise (training accuracy 1.000). That hurts on *new noisy* images, which is what the noisy val data measures, but much less on clean images. A small lr learns less, and that looks better on noisy data. So a private client is pushed in the wrong direction if the goal is clean accuracy. The runs with lr 0.3 for every $b$ point the same way: at $b=0.3$ they get {{dp_fixedlr|0.3|test_final:.3f}}. To avoid this, one would need some clean public data for tuning.

For $b\geq1.5$ the chosen lr is the smallest one I tried. I didn't go lower, because every lr there gives 3–7% on noisy val, close to chance. Five runs blew up (lr = 2 at $b=1$, and lr = 1 and 2 at $b=1.5$ and $b=2$). The code notices this and stops.

## How I checked Part 2 (validation tests)

**Is the noise really Laplace?** (`laplace`; moments from all {{validation|laplace|b|0.3|n:,}} noise values of the training data at each $b$; KS tests: a random 200,000 of them):

| $b$ | mean | std (expected $\sqrt2 b$) | mean $\lvert\varepsilon\rvert$ (expected $b$) | excess kurtosis (expected 3) | KS vs Laplace: p | KS vs Gaussian of same std: p |
|---|---|---|---|---|---|---|
| 0.05 | {{validation|laplace|b|0.05|mean:.1e}} | {{validation|laplace|b|0.05|std:.4f}} ({{validation|laplace|b|0.05|std_expected:.4f}}) | {{validation|laplace|b|0.05|mean_abs:.4f}} | {{validation|laplace|b|0.05|excess_kurtosis:.3f}} | {{validation|laplace|b|0.05|ks_laplace_p:.2f}} | {{validation|laplace|b|0.05|ks_normal_p:.0e}} |
| 0.3 | {{validation|laplace|b|0.3|mean:.1e}} | {{validation|laplace|b|0.3|std:.4f}} ({{validation|laplace|b|0.3|std_expected:.4f}}) | {{validation|laplace|b|0.3|mean_abs:.4f}} | {{validation|laplace|b|0.3|excess_kurtosis:.3f}} | {{validation|laplace|b|0.3|ks_laplace_p:.2f}} | {{validation|laplace|b|0.3|ks_normal_p:.0e}} |
| 1.0 | {{validation|laplace|b|1.0|mean:.1e}} | {{validation|laplace|b|1.0|std:.4f}} ({{validation|laplace|b|1.0|std_expected:.4f}}) | {{validation|laplace|b|1.0|mean_abs:.4f}} | {{validation|laplace|b|1.0|excess_kurtosis:.3f}} | {{validation|laplace|b|1.0|ks_laplace_p:.2f}} | {{validation|laplace|b|1.0|ks_normal_p:.0e}} |

It looks like it. The KS p-value is the same in every row because I used the same seed, so the samples are the same numbers times $b$. That means it is really one test, not three. A Gaussian with the same variance is
rejected, so the test can tell them apart. Neighbouring pixels are uncorrelated
({{validation|laplace|b|0.3|neighbour_pixel_corr:.4f}}), different seeds give independent noise, the same seed gives identical noise, and the
per-epoch sampler used in the "fresh noise" ablation has std {{validation|laplace|b|0.3|torch_sampler_std:.4f}} at $b=0.3$.
**It is drawn only once:** the hash of a client's training tensor is identical before and after 30 rounds of training
(`{{validation|laplace|data_hash_round0}}`).

![Histogram of the injected noise (log scale) with the Laplace density and a Gaussian of equal variance: the Laplace tails are much heavier.](../results/figures/val_laplace_hist.png){width=52%}

**Is $b=0$ the same as no noise?** Yes (`b_zero`, 40 rounds). The weight difference is **{{validation|b_zero|max_abs_diff_b0}}**,
because the noise has its own random stream and $b=0$ skips it. With $b=10^{-4}$ the weights differ
(by {{validation|b_zero|max_abs_diff_b1em4:.1e}}), but the val accuracy is the same, as predicted. In the full 1000-round runs, the $b=0$ runs
(`dp_b0_s*`) and the Part 1.1 runs (`final_s*`) with the same seeds have identical final weights:
largest difference {{b0_vs_final|max_weight_diff}} over seeds 0–2.

**Does clipping shift the pixels as I calculated?** Yes (`clip_bias`). For $X\in\{0,1\}$ the mean of $\mathrm{clip}(X+\varepsilon,0,1)$ is
$X+\frac b2(e^{-X/b}-e^{-(1-X)/b})$:

| $b$ | background (X = 1): measured / expected | ink (X = 0): measured / expected | unclipped background mean |
|---|---|---|---|
| 0.1 | {{validation|clip_bias|b|0.1|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.1|bg_expected:.4f}} | {{validation|clip_bias|b|0.1|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|0.1|ink_expected:.4f}} | {{validation|clip_bias|b|0.1|bg_mean_unclipped:.4f}} |
| 0.3 | {{validation|clip_bias|b|0.3|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|bg_expected:.4f}} | {{validation|clip_bias|b|0.3|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|ink_expected:.4f}} | {{validation|clip_bias|b|0.3|bg_mean_unclipped:.4f}} |
| 1.0 | {{validation|clip_bias|b|1.0|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|1.0|bg_expected:.4f}} | {{validation|clip_bias|b|1.0|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|1.0|ink_expected:.4f}} | {{validation|clip_bias|b|1.0|bg_mean_unclipped:.4f}} |

**What do clipping and fresh noise change?** (this figure: same lr per $b$ as the main runs; clipping 3 seeds, fresh noise 2 seeds).

![Left: clean test accuracy with and without clipping. Right: noise drawn once (main) vs fresh noise every local epoch.](../results/figures/p3_dp_ablations.png){width=92%}

* **Clipping: it depends.** My first comparison (figure above, left) gave the clipped runs the lr that was tuned for *unclipped* data. There clipping was lower on clean test images at every $b$ (for example {{dp_clip|0.3|test_final|mean:.3f}} vs {{dp|0.3|test_final|mean:.3f}} at $b=0.3$). That wasn't fair, so I tuned the lr for the clipped data too (same 7 values, seed 0, perturbed val; then 3 seeds). I wrote the rule and a prediction into `PLAN.md` first. Each cell is "no clipping / clipping":

| $b$ | clean test, lr from perturbed val | clean test, lr from clean val (oracle) | perturbed test, lr from perturbed val | lr used (perturbed val) |
|---|---|---|---|---|
| 0.05 | {{dp|0.05|test_final|mean:.3f}} / {{late|clip|0.05|test_final|mean:.3f}} | {{dp_best|0.05|test_final|mean:.3f}} / {{late|clip_oracle|0.05|test_final|mean:.3f}} | {{dp|0.05|test_noisy_final|mean:.3f}} / {{late|clip|0.05|test_noisy_final|mean:.3f}} | {{dp|0.05|lr}} / {{late|clip|0.05|lr}} |
| 0.1 | {{dp|0.1|test_final|mean:.3f}} / {{late|clip|0.1|test_final|mean:.3f}} | {{dp_best|0.1|test_final|mean:.3f}} / {{late|clip_oracle|0.1|test_final|mean:.3f}} | {{dp|0.1|test_noisy_final|mean:.3f}} / {{late|clip|0.1|test_noisy_final|mean:.3f}} | {{dp|0.1|lr}} / {{late|clip|0.1|lr}} |
| 0.3 | {{dp|0.3|test_final|mean:.3f}} / {{late|clip|0.3|test_final|mean:.3f}} | {{dp_best|0.3|test_final|mean:.3f}} / {{late|clip_oracle|0.3|test_final|mean:.3f}} | {{dp|0.3|test_noisy_final|mean:.3f}} / {{late|clip|0.3|test_noisy_final|mean:.3f}} | {{dp|0.3|lr}} / {{late|clip|0.3|lr}} |
| 0.5 | {{dp|0.5|test_final|mean:.3f}} / {{late|clip|0.5|test_final|mean:.3f}} | {{dp_best|0.5|test_final|mean:.3f}} / {{late|clip_oracle|0.5|test_final|mean:.3f}} | {{dp|0.5|test_noisy_final|mean:.3f}} / {{late|clip|0.5|test_noisy_final|mean:.3f}} | {{dp|0.5|lr}} / {{late|clip|0.5|lr}} |
| 1.0 | {{dp|1.0|test_final|mean:.3f}} / {{late|clip|1.0|test_final|mean:.3f}} | {{dp_best|1.0|test_final|mean:.3f}} / {{late|clip_oracle|1.0|test_final|mean:.3f}} | {{dp|1.0|test_noisy_final|mean:.3f}} / {{late|clip|1.0|test_noisy_final|mean:.3f}} | {{dp|1.0|lr}} / {{late|clip|1.0|lr}} |
| 2.0 | {{dp|2.0|test_final|mean:.3f}} / {{late|clip|2.0|test_final|mean:.3f}} | {{dp_best|2.0|test_final|mean:.3f}} / {{late|clip_oracle|2.0|test_final|mean:.3f}} | {{dp|2.0|test_noisy_final|mean:.3f}} / {{late|clip|2.0|test_noisy_final|mean:.3f}} | {{dp|2.0|lr}} / {{late|clip|2.0|lr}} |

![**Clipping with its own learning rate** (3 seeds, ±1 sd). Left: clean test accuracy, lr chosen on the perturbed val split; dotted = my first, unfair comparison. Middle: lr chosen on the clean val split. Right: accuracy on a perturbed test copy (clipped as well for the clipped runs).](../results/figures/p3_clip_tuned.png){width=100%}

On *noisy* test images clipping is better at every $b$. On *clean* test images it's worse at $b\leq0.1$, better at $b=0.3$, worse at $b=0.5$ and $1$, and at $b=2$ too close to call. With the lr from clean val it's worse up to $b=0.5$, equal at $b=1$ and better at $b=2$ (but there the unclipped lr is at the edge of my grid, so I don't trust that point much). I had predicted that clipping loses on clean test for $b\geq0.3$ by a smaller amount, and wins on noisy test. The second part was right, the first only partly. Some of the jumping at $b=0.3$ and $0.5$ comes from which lr the noisy val data picks (Section 5.4), not from clipping itself. At my $b=0.1$ clipping is about 2 points worse on clean test and about 4 points better on noisy test. So I wouldn't call it good or bad in general.

* **New noise every epoch helps at small $b$** ({{dp_fresh|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_final|mean:.3f}} at $b=0.1$; 2 seeds), as I expected. It works like data augmentation, so the model can't memorise one noise pattern. At $b=0.3$ and $1$ (small lr) there's no difference. But it costs privacy, as the next test shows.

**Can someone guess whose image it is?** (`reid_attack`, non-standard plot). Imagine an attacker who knows all {{validation|reid_attack|n_pool:,}} clean training
images and sees one noisy image $X'$. The attacker picks the closest clean image in L1 distance (the best guess for
Laplace noise). Chance is 1/{{validation|reid_attack|n_pool:,}}. Success rate over 1,000 queries:
{{validation|reid_attack|b|0:.3f}} at $b=0$ (not 1.000, I think because of the exact duplicates), {{validation|reid_attack|b|0.1:.3f}} at $b=0.1$, {{validation|reid_attack|b|0.3:.3f}} at $b=0.3$,
{{validation|reid_attack|b|0.5:.3f}} at $b=0.5$, {{validation|reid_attack|b|1.0:.3f}} at $b=1$, {{validation|reid_attack|b|2.0:.3f}} at $b=2$.

![Left: privacy–utility frontier — attack success vs clean test accuracy for every $b$ (main runs). Right: attack success when the attacker can average $k$ independent noisy copies of the same image ($b=2$), and the prediction "one copy with noise $b/\sqrt{k}$".](../results/figures/p3_privacy.png){width=95%}

The right panel is why I add noise only once. If a client released a new noisy copy every epoch, an attacker could average $k$ of them. If only the noise std mattered, that would be like one copy with noise $b/\sqrt k$. At $b=2$, one copy is identified {{validation|reid_attack|k|1:.1%}} of the time, 10 copies {{validation|reid_attack|k|10:.1%}}, and 50 copies {{validation|reid_attack|k|50:.1%}}. So averaging helps the attacker a lot. **My prediction was off, though:** it's slower than $b/\sqrt k$ (grey line). At $k=10$ I'd expect about 0.45 and got {{validation|reid_attack|k|10:.3f}}. Maybe the average of $k$ Laplace values is closer to a Gaussian, and then L2 would be the better distance, so a smarter attacker could do better. I haven't tested that.

## Edge cases in Part 2

| Edge case | Handling |
|---|---|
| $b=0$ | no noise drawn at all; bit-identical to the no-noise run |
| Noise drawn again by mistake (each epoch / round / evaluation) | drawn once in `perturb()` before training; data hash unchanged after training |
| Noise RNG interfering with training randomness | separate stream per (seed, tag, client), so batch order and client sampling do not change with $b$ |
| Pixels outside [0, 1] after noise | kept (unbiased); clipping measured as an ablation |
| Huge input scale at large $b$ (std 2.8 at $b=2$) $\rightarrow$ divergence | lr tuned per $b$; divergence detected and recorded |
| Val split of a private client | perturbed with the same mechanism (it is the client's data too); clean versions only for diagnostics |
| Test images | clean, as in the handout; a perturbed copy is reported separately |
| What "privacy" ε means | per pixel vs per image vs per user table above |

# What I would do with three more months

Roughly in the order of what I'd learn most from:

1. **Tune everything together, with more seeds.** I tuned lr first (at $E=5$) and then $C$ and $E$, and later lr = 1.0 looked slightly better at $E=1$ on validation (not on test). The clipping experiment also showed me how much an untuned lr can change a conclusion. I'd search lr, $E$, $B$ and the number of rounds together, with at least 5 seeds and a paired statistical test, to see which of my 0.3–0.5-point differences are real. For large $b$ I'd also train longer, since those runs use a tiny lr and probably weren't finished after 1000 rounds.
2. **Find out why a large $E$ ends lower.** Is it overfitting or client drift? I'd try weight decay or dropout for the first, and FedProx for the second. I'd also mix the IID and extreme splits step by step and see how the drift grows.
3. **Attack the model in more realistic ways.** My attacker already knows all the clean images. I'd try membership inference on the trained model, and a network trained on public EMNIST that tries to remove the noise. I'd also compare with DP-SGD, which adds noise to the updates. I suspect it gives better accuracy for the same ε, but I haven't measured it.
4. **Help the model live with the noise.** It memorises the noise at moderate $b$ (training accuracy 1.0). Smoothing the noisy images first wouldn't cost any privacy, and a smaller network or extra simulated noise might help too. I'd also look for a better way to pick the lr without clean data, since mine picked badly for $b\geq0.3$.
5. **Give Ray something harder to do.** With a bigger model I could measure when running in parallel starts to pay off. I'd also test what happens when an actor crashes or is slow, use more than one GPU, and see what keeping actors alive would save.
6. **Look at the data more.** I only looked for exact copies, so I'd look for near-copies and wrong labels too (the classes with 4–15% accuracy are the first place to check). And I'd hold out some *users* completely, to see how well the model reads handwriting from people it has never seen. I think that's the more realistic question.
