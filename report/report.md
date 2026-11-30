---
title: "MLDS 490 — Assignment 3"
subtitle: "Federated Learning (FedAvg, Ray) and Differential Privacy (Laplace mechanism) on Federated EMNIST"
author: "Weicheng · GitHub: weicheng998"
date: "December 2026"
geometry: margin=0.9in
fontsize: 11pt
mainfont: Charter
numbersections: true
colorlinks: true
linkcolor: "blue!50!black"
urlcolor: "blue!50!black"
toc: true
toc-depth: 2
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

**Where the numbers come from.** `fedl/plot.py` makes the figures and collects the numbers into `results/summary.json`; `report/build.py` fills them into this text and refuses to build if one is missing. Nearly all result numbers come this way. A few descriptive ones (for example class percentages in Section 1.1, step timings, rounded differences) are typed by hand, and I checked them against the results. Test accuracy is computed by `fedl/evaluate.py`. The learning rates, $C$ and $E$ were chosen by `fedl/choose.py` from validation accuracy only ($B=32$ and 1000 rounds were fixed beforehand). In the final check I noticed that, when the experiments ran, the data loader also read `test_data.npy` and threw it away without using it. I fixed this: now only `evaluate.py` and `datastats.py` (which describes the data) open the file, and the train/val split is byte-identical before and after the fix.

**How I approached validation.** Most of the grade is about showing the algorithm is correct and tuned, so for most tests I wrote an expected outcome in `PLAN.md` or in the test code before running it. Not all of them: some expectations were only in my head, and some were put into words after I saw the result. The table on the next page marks this. Where I
could, I compared against something that does not share code with my FedAvg: an autograd + `torch.optim.SGD`
reference, a closed form, a statistical test, or a re-run of the same seed through a different execution path.
Several of my predictions were wrong or only partly right (they are marked in the table on the next page), and I
kept all of them in the report, because I learned the most from them. I am new to
federated learning and differential privacy, so I am confident about the measurements, but less about some of
my explanations; I try to say which is which.

**Interpretations of the handout** (where I was not sure what was meant):

* "2-layer fully connected network with 128 hidden units" = 784 $\rightarrow$ 128 $\rightarrow$ 62 with ReLU (two weight layers, one hidden layer). 108,478 parameters.
* "Test data should not be used in any part of the training" — I also do not use it for model selection.
* "Create instances only for the selected clients within each round" — a new actor per selected client every round, killed after the round.
* "Aggregated" training/validation loss and accuracy = the **global** model evaluated on the union of all 100 clients' train (or val) splits. This equals each client reporting (sum of losses, #correct, n) and the server adding them up.

# Overview of results and validation tests {-}

**Main results.**

| | result |
|---|---|
| Part 1.1, FedAvg ($C=0.1$, $E=1$, $B=32$, lr 0.3, 1000 rounds) | test accuracy **0.8183 ± 0.0054** (5 seeds) |
| Part 1.2, Ray actors, 4 clients per round | test accuracy **0.8183**; bit-identical to the sequential run with the same seed |
| Part 2, Laplace noise $b=0.1$ (my choice) | test accuracy **0.7975 ± 0.0034** (3 seeds) |
| bounds | majority class 0.056 · local-only 0.662 · centralized, tuned lr 0.827 (val) |

**Validation tests.** "Prediction" is what I wrote in `PLAN.md` or the test code before the run. A dagger (†) marks expectations that I did not write down beforehand, so they are weaker evidence. Details and discussion are in the sections given.

| test (section) | prediction | measured | verdict |
|---|---|---|---|
| FedAvg (C=1, E=1, full batch) = centralized GD (3.5) | ~1e-15, 20 rounds | 3.9e-16 | as predicted |
| negative controls: uniform weights / E=2 (3.5) | much larger than 1e-16 | 1.5e-04 / 4.2e-05 | as predicted |
| E=2 deviation from GD vs lr (3.5) | slope 2 (log-log) | 1.86 | roughly; below 2 at small lr (not explained) |
| subset of clients = GD on their union (3.5) | ~1e-15 | 2.8e-17 | as predicted |
| hand-written backprop = autograd (2.1) | ~1e-15 | 2.2e-16 | as predicted |
| lr = 0 leaves the model unchanged (3.5) | exactly 0 | 0.0 | **failed first** (4.5e-8, float32 aggregation); fixed |
| m = floor(C·K), uniform sampler (3.5) | m(0.29) = 29; χ² p > 0.01 | 29; p = 0.37 | as predicted |
| shuffled labels (3.5) | ≈ majority class | val 0.042 | as predicted |
| one client can be memorised (3.5) | ~100% after 300 epochs | 0.985 at 300, ≥ 0.996 at 600 | slower than predicted |
| duplicate leakage (3.5) | ~100% on leaked val images | 0.800 vs 0.804 | **wrong**: no leak seen, but only 25 images |
| fluctuation vs clients per round (3.1) | shrinks with $m$; $1/\sqrt m$ (ratio 2.2)† | ratio 0.0078/0.0027 | roughly, a bit larger |
| IID ≥ natural $\gg$ pathological (3.6) | yes | 0.822 / 0.814 / 0.733 | as predicted |
| non-IID cost grows with E (3.6) | yes | only early in training | **partly wrong** |
| bounds: majority < local < FedAvg ≤ centralized (3.4) | yes | val: yes; test: FedAvg 0.8183 vs tuned centralized 0.8182 | val: as predicted; test: a tie |
| first-10-rounds trace (3.3) | weights sum to 1, loss falls every round, local loss < global | sums 1, 10/10 rounds, 95% of clients | mostly; a few local overshoots |
| Ray = sequential, same seed, 1000 rounds (4.3) | bit-identical | weight diff 0.0, 0 differing rows | as predicted |
| actors only for selected clients (4.3) | 4 alive during, 0 between rounds | 4 / 0 | as predicted |
| sorting by client id matters (4.3) | ~1e-8 unsorted, 0 sorted | 1.9e-09 / 0.0 | as predicted |
| Laplace statistics (5.5) | std √2·b, kurtosis 3, KS ok, Gaussian rejected | e.g. b=0.3: 0.4244 vs 0.4243, kurtosis 3.00 | as predicted |
| b = 0 reproduces no-noise run (5.5) | bit-identical | 0.0 (40 rounds), 0.0 (1000 rounds) | as predicted |
| clipping bias (5.5) | about 1 − b/2 and b/2 (exact closed form in 5.5) | b=0.3: 0.8554 / 0.1450 | as predicted |
| clipping helps at large b (5.5) | yes† | see the next rows | mixed |
| clipping with its own lr, $b\geq0.3$ (5.5) | loses on clean test with a smaller gap; wins on perturbed test | clean: wins at 0.3, loses at 0.5 and 1, unclear at 2; perturbed: wins everywhere | **partly wrong** |
| tuned centralized ends above FedAvg on test (3.4) | slightly above | 0.8182 vs 0.8183 | **wrong**: a tie |
| tuned $b=0$ (5.3) | picks lr 1.0; val gain < 1 point, no test gain | lr 1.0; val 0.820; test 0.812 | as predicted |
| training acc rises with b (noise memorised) (5.3) | yes† | 1.000 for b in 0.1–0.2 | yes, but lr also differs |
| fresh noise more accurate but less private (5.5) | yes† / yes | 0.823 vs 0.797; attack improves with k | as predicted, but slower than b/√k |
| perturbed-val lr choice is good for clean accuracy (5.4) | assumed† | not for b ≥ 0.3 | **wrong**: an important limitation |

# Data (Part 1.1, question 1)

## What is in the files

`train_data.npy` is an object array of 100 dictionaries, one per user (client). `images` is a Python *list* of
28×28 float32 arrays and `labels` a list of int32, so I convert both to arrays when loading. `test_data.npy[0]`
holds the pooled held-out test set. I checked the numbers below myself with `python -m fedl.datastats`.

| | |
|---|---|
| train images | 31,825 over 100 users: 118 to 393 per user (median 331) |
| test images | 3,621, all 62 classes present |
| pixels | in [0, 1]; 88.7% of all pixels are exactly 1.0 (white background), ink is near 0 |
| classes | 62 (labels 0–9 digits, 10–35 upper case, 36–61 lower case, the LEAF order): 29.9% digits, 39.2% upper case, 30.9% lower case |
| most frequent class | "O" with 5.77% of train and 6.10% of test, so always guessing it gives about 6% |
| rarest class | "j" with 56 train images |
| classes per user | 37 to 61 (median 56) |
| label shift between users | median total-variation distance between a user's label distribution and the overall one: 0.17 (train vs test overall: 0.053) |

![**Class distribution** of the whole training set (top) and of 5 users I picked on purpose: the smallest user, the largest, the one with the fewest classes, the one with the most classes, and a median-size user. Colours: digits, upper case, lower case. Dashed line: uniform 1/62.](../results/figures/data_class_dist.png){width=95%}

**Description.** Overall, the classes are far from uniform. Digits are about 30% of the data although they are
only 10 of the 62 classes, so each digit is about 3% of the data, while the average letter is about 1.3%.
A few letters are much more frequent than any digit: "O" (5.8%), "e" (5.3%), "S" (5.1%), "l" (5.0%) and "t" (4.2%).
I do not know why; my guess is that it comes from the forms the writers filled in. The rarest class is "j".
The five users show that the federated split is **not IID**, but mostly in a mild way. The
smallest user (25) has only 118 images; 47% of them are digits and it has
41 classes. User 36 writes almost no lower-case letters (9%) and has only
37 classes. The large users (67, 63) are close to the overall distribution (TV distance
0.13 and 0.13). Besides label skew, each user has their
own handwriting style (feature skew), which the histograms cannot show. I think this is the more important kind
of non-IID-ness for this data set, but I did not run an experiment that separates the two (Section 3.6 changes both at once).

![Left: images per user. Middle: classes per user. Right: classes per user in the 80% train and 20% val split.](../results/figures/data_sizes.png){width=92%}

## Duplicates and train/test overlap (edge case)

I hashed every image. There are **83 pairs of exact duplicates** in the training data (no larger
groups), and all pairs have the same label in both copies:

* **81 pairs are two consecutive images of the same user** (index *i* and *i*+1), one
  pair in each of 81 users. This regular pattern makes me think it is an artefact of how the
  subset was cut, not a person writing the same character twice — but this is only a guess.
* **2 pairs are shared between users 82 and 83.**
* **18 test images are exact copies of a training image** (same label), spread over 18 different users.

![Some duplicate pairs. Top row: the copy I keep. Bottom row: the copy I remove. Columns 5–6 are the pairs shared by users 82 and 83.](../results/figures/data_duplicates.png){width=85%}

**What I did and why.**

1. *Remove the second copy of every duplicate before the 80/20 split* (keep the first occurrence in user order;
   83 images removed, 31,742 left). If I kept them, a pair could land on both
   sides of a user's split: with 81 within-user pairs and an 80/20 split I expected about
   81·2·0.8·0.2 ≈ 26 such pairs, and then the validation set would partly measure memorisation. The `dup_leak`
   test in Section 3.5 measures this effect directly. Removing duplicates globally also covers the 2 cross-user
   pairs (otherwise one copy could be in user 82's training data and the other in user 83's validation data).
2. *Keep the test set as given.* Changing the test set would mean using the test data to make a data decision,
   and the 18 overlaps are only 18/3,621 = 0.5% of it, so they can change the test
   accuracy by at most 0.5 points. Instead I report the test accuracy also on the
   3,603 test images that do not appear in the training data.

## The 80/20 split (edge cases)

Each user's de-duplicated data is split at random into 80% train and 20% validation, `n_val = round(0.2·n_k)`,
with a fixed seed that is the same for every run (the split is part of the problem, not of the experiment). This
gives 25,394 train and 6,348 validation images.

* **Validation splits miss classes.** A user's val split has only 17–37
  classes (median 30), and 97 of 100 users have a
  val image whose class does not occur in their own train split
  (7.0% of all val images). Stratifying is impossible for the many classes that a user
  wrote only once. I think this is fine for FedAvg because the **aggregated** validation set (the union of all
  val splits) contains all 62 classes (at least 7 images each) and its label
  distribution is close to the training one (TV distance 0.038). It does matter for the
  *local-only* baseline (Section 3.4): a user can never predict a class it has not seen. When I compute per-class
  accuracy, classes with no examples give "undefined" (None), not 0.
* **Small users.** The smallest user has 118 images (117 after removing its duplicate), so 94 train and 23 val. Its val accuracy is very noisy, which is another reason I only use aggregated (sample-weighted) metrics for decisions.

# The algorithm and the design decisions

## FedAvg as implemented (`fedl/fedavg.py`)

The server keeps one flat weight vector $w$ for the network 784 $\rightarrow$ 128 $\rightarrow$ 62 (ReLU). In every communication round $t$:

1. **Sampling.** The server draws $m=\max(1,\lfloor C\cdot K+10^{-9}\rfloor)$ of the $K=100$ clients uniformly *without replacement* (numpy `Generator.choice`, seeded with the run seed).
2. **Local update.** Each selected client $k$ starts from $w$ and runs $E$ epochs of plain mini-batch SGD (batch $B$, learning rate $\eta$, no momentum, no weight decay) on its own 80% train split: a new random order every epoch, the last batch may be smaller, mean cross-entropy loss. The client's random numbers come from a seed made from (run seed, round, client id), so they do not depend on which process runs the client.
3. **Aggregation.** The results are **sorted by client id** and averaged with weights $a_k=n_k/\sum_{j\in S_t}n_j$, where $n_k$ is the size of client $k$'s train split (the server knows it). The code asserts $|\sum_k a_k-1|<10^{-12}$ every round; the sum is accumulated in float64 and cast back to float32.
4. **Metrics.** The *global* model is evaluated on the union of all 100 clients' train splits and on the union of their val splits (loss and accuracy). The checkpoint with the best aggregated val accuracy is kept as `best.pt`, the last one as `final.pt`.

**Reproducibility has a limit that I measured.** Runs with the same seed are bit-identical on the same GPU model, but not across GPU models. The same centralized run (lr 0.3, same seeds) on a GTX 1080 and on an RTX 2080 Ti is identical after one epoch and then drifts apart through rounding; the best val accuracy of a seed differed by up to 0.3 points. My runs used both GPU models, so differences of this size between two configurations should not be trusted. The bit-for-bit comparisons in this report (Ray, $b=0$) were made on one GPU model.

Plain SGD (no momentum, no server learning rate) was chosen on purpose: it is the algorithm in McMahan et al. (2017), and it makes the exact equivalence test in Section 3.5 possible.

**A speed detail that needed its own test.** On deepdish the CPU, not the GPU, limits this tiny model: one autograd step took 1.4 ms, and 0.5 ms with hand-written backpropagation for this two-layer network. I use the hand-written version for training and keep the autograd version as a reference. The `manual_grad` test shows that they agree to 2.2e-16 in float64. The GD-equivalence test in Section 3.5 also compares against an autograd + `torch.optim.SGD` reference that shares no code with my client update.

## Design decisions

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

## Edge cases I considered (all parts)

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
| Test data leaking into choices | selection script reads only val metrics; training now uses `load_train`, which does not open the test file | I logged the files opened while building the training data (this is how I found the loader issue, see first pages) |
| More than one GPU visible / no GPU | hard error at start-up | `fedl/common.py:get_device` |

# Part 1.1 — FedAvg

## Tuning: learning rate, then C and E (questions 3 and 4)

I tuned in two steps, always by aggregated validation accuracy (mean of the last 20 of 1000 rounds):

1. **Learning rate** at $C=0.1$, $E=5$, $B=32$, 2 seeds, lr from 0.01 to 3.
2. **$C\times E$ grid** with that lr: $C\in\{0.02,0.05,0.1\}$ (2, 5, 10 clients per round; the handout allows at most 10%) and $E\in\{1,5,10,20\}$, 3 seeds each, 36 runs.

![**Learning-rate sweep.** Left: val accuracy vs round (band = min–max over 2 seeds). Right: train and val accuracy at the end (mean of the last 20 rounds) vs lr.](../results/figures/p1_lr_sweep.png){width=95%}

The lr curve has the shape I hoped for: too small is slow (lr 0.01: 0.718), there is a
broad top (0.1: 0.802, **0.3: 0.809**, 1.0: 0.806),
then it becomes unstable (2.0: 0.712 with large swings) and breaks down at 3.0
(0.082, about chance). Since the best value is inside the range I tried, I think lr = 0.3 is a fair
choice and not an artefact of the grid edge.

![**C × E grid**, mean ± sd over 3 seeds of the last 20 rounds. Left: validation accuracy. Middle: training accuracy. Right: the gap between them.](../results/figures/p1_grid_heatmap.png){width=100%}

![**Learning curves of the grid.** Left: $C=0.1$ and different $E$. Right: $E=5$ and different $C$. Top: validation, bottom: training accuracy (band = min–max over 3 seeds).](../results/figures/p1_grid_curves.png){width=92%}

**What I see in the grid.**

* **More clients per round is better**, for every $E$: at $E=1$ the val accuracy goes 0.800 $\rightarrow$ 0.810 $\rightarrow$ 0.815 for $C$ = 0.02 $\rightarrow$ 0.05 $\rightarrow$ 0.1. The curves with $C=0.02$ are also visibly noisier. I measured this: the standard deviation of the round-to-round change of the val accuracy (last 300 rounds, $E=5$) is 0.0078, 0.0042 and 0.0027 for $m$ = 2, 5, 10. I had predicted that it shrinks; the simplest model is that it goes like $1/\sqrt{m}$ (the aggregate is an average of $m$ client updates), which would give a ratio of $\sqrt{5}=2.2$ between $m=2$ and $m=10$; I measured 0.0078/0.0027, i.e. a bit more than predicted. I am not sure where the extra comes from; my guess is that with only 2 clients one unusual writer can move the model a lot.
* **More local epochs make training faster at first but end lower.** $E\geq5$ reaches 75% val accuracy in 87 rounds ($E=5$) and 74 rounds ($E=20$), against 226 for $E=1$ (all $C=0.1$). After 1000 rounds the order is reversed: 0.815 ($E=1$), 0.809, 0.803, 0.798 ($E=20$). At the same time the *training* accuracy is higher for large $E$ (0.929 vs 0.893), so the gap grows from 0.078 to 0.131. I think this is mostly overfitting: each round, a client with ~250 images does 20 epochs over them, so the models get very good at the training writers. Client drift (each client moving towards its own optimum) may add to it, and I cannot separate the two with these runs. The centralized model shows the same overfitting (Section 3.4): its val accuracy peaks around epoch 29 and then falls.
* The seed-to-seed spread is small (most standard deviations are 0.001–0.004), so differences of about 0.01 between cells are, I believe, real, but differences of 0.002–0.003 may be noise with 3 seeds.

**Choice: $C=0.1$, $E=1$, $B=32$, lr = 0.3.** This is the best cell by the pre-set criterion (also by best-round val accuracy: 0.819). The choice depends on the budget of 1000 rounds. With only ~200 rounds, $E=5$ would have been better (0.777 vs 0.738 at round 200), and $E=1$ means more communication for the same accuracy early on. In a real system where communication is expensive I would probably choose $E=5$.

**Two checks of the tuning that I did after the choice** (2 seeds each, chosen config otherwise):

* *Was lr = 0.3 (tuned at E = 5) right for E = 1?* lr 0.1: 0.778; **0.3: 0.814**; 1.0: 0.818. So lr = 1.0 would have been about half a point better on validation. I kept 0.3 because I had fixed the selection protocol beforehand and the difference is small. This is a limitation of tuning in two steps instead of jointly.
* *Batch size* (lr fixed at 0.3): B = 8: 0.814, 16: 0.818, **32: 0.814**, 64: 0.800, full batch: 0.706. Full batch is much worse because each client then does only one gradient step per round. B = 16 is about 0.4 points better on val than 32, but took 128 s instead of 86 s.

## Results with the chosen hyperparameters (questions 2, 3 and 5)

Five seeds (0–4) of $C=0.1$ ($m=10$ clients per round), $E=1$, $B=32$, lr = 0.3, 1000 rounds.

![**Aggregated training and validation loss (left) and accuracy (right) of the global model vs communication round**, 5 seeds (line = mean, band = min–max). Dotted: always predicting the majority class.](../results/figures/p1_main_curves.png){width=98%}

| | mean ± sd over 5 seeds |
|---|---|
| final aggregated train accuracy / loss | 0.8940 ± 0.0034 / 0.357 |
| final aggregated val accuracy / loss | 0.8154 ± 0.0034 / 0.693 |
| best aggregated val accuracy (round) | 0.8192 ± 0.0025 (round 963 on average) |
| **test accuracy, `best.pt`** (3,621 images) | **0.8183 ± 0.0054** |
| test accuracy, `final.pt` | 0.8160 ± 0.0057 |
| test accuracy on the 3,603 test images not in train (`best.pt`) | 0.8184 ± 0.0053 |
| test loss (`best.pt`) | 0.725 |

**The test accuracy is 81.8% ± 0.5%** (individual seeds: 0.8175, 0.8208, 0.8117, 0.8260, 0.8158).
It is very close to the validation accuracy, which I take as a sign that the validation-based choices did not
overfit the validation set much. Removing the 18 test images that also appear in training changes the number by
less than 0.001, so the overlap does not matter here.

**Discussion of the curves.** The loss drops fast in the first ~100 rounds, then slowly. The train and val curves
are together until about round 100 and then separate: the train loss keeps falling to 0.36 while the val
loss flattens at 0.69. The val loss was still (slowly) decreasing at the end
(lowest at round 962 on average), so with $E=1$ the model had not started to overfit in the sense of a
rising val loss, but most of the later gain is on the training data. The run-to-run spread is small; the bands
are hard to see.

![**Per-class test accuracy** of the chosen model (mean of 5 seeds). Blue: digits, orange: upper case, green: lower case.](../results/figures/p1_per_class.png){width=95%}

Where the errors are: digits 0.91, upper case 0.69, lower case 0.51 (mean per-class
accuracy). The worst classes are all lower-case letters ("p" 0.04,
"f" 0.10, "q" 0.10, "y" 0.12, "o" 0.15).
Several of them look the same as their upper-case version once the image is centred and scaled ("o" 0.15 vs "O"
0.92, "z" 0.24 vs "Z" 0.53, "v" 0.17 vs "V" 0.51). My guess is that the model then predicts the more frequent of the two,
and that some of the remaining ~18% error cannot be removed by any model on these images. Each lower-case class
has only a few dozen test images, so these per-class numbers are noisy.

## The first 10 rounds, step by step

To see how the pieces interact, `train.py` stores everything about the first 10 rounds of seed 0: which clients
were chosen, their weights, each client's loss before and after its local update, the loss of the new global
model on the same client, the size of every update and the cosine similarity between the updates.

![**First 10 rounds (seed 0).** Top left: for every selected client, its training loss under the global model at the start of the round (blue), after its own local epoch (orange) and under the new global model (green); black = global loss on all train data. Top right: size of the client updates and of the global update, and mean cosine between client updates. Bottom: cosine similarity matrices between the 10 client updates in rounds 1, 2, 5, 10.](../results/figures/p1_trace10.png){width=100%}

What I expected and what I measured:

* **Weights sum to 1** every round (largest deviation $10^{-16}$), and the aggregated update equals the weighted mean of the client updates to 1.9e-08 (float32 rounding).
* **The global loss decreases every round**: it did in 10 of 10 rounds (4.14 $\rightarrow$ 2.89).
* **A client's own loss falls during its local update** — true for 95% of the 100 client updates, not 100%. The exceptions are visible as orange points *above* blue ones (e.g. round 3). With lr = 0.3 and a fresh, untrained model, one epoch of 8 steps can overshoot for some clients. I did not predict this, but I think it is harmless: the loss of the averaged model still falls, and these clients are averaged with nine others.
* **Averaging undoes part of each client's progress**: for 93% of client updates, the client's loss under the new global model is higher than under its own local model (green above orange). This is the cost of averaging over different writers, and it is what makes larger $E$ less useful later.
* **Client updates agree less as training goes on.** The mean pairwise cosine is 0.47 in round 1 and 0.24 in round 10. At the start, every client mostly learns the same thing ("which classes are frequent"); later the updates become more specific to each writer. Over the first 10 rounds at $E=5$, the mean cosine is 0.29 for the IID partition, 0.19 for the natural one and 0.026 for the pathological one. This is the order I would expect from how different the clients' data are (I had not written it down before).
* One surprise: the val accuracy after round 2 (0.056) is *lower* than after round 1 (0.090) and equal to the majority-class rate, while the loss still decreased. I think the model went through a phase of predicting mostly the frequent class "O"; by round 10 it is at 0.317.

## Upper and lower bounds

* **Majority class** (always "O"): 0.056 val accuracy. A client predicting its own most frequent class: 0.066.
* **Local only**: every client trains its own model on its own train split (same network, lr, $B$), no communication; the number of epochs (128 for seed 0) is chosen on the clients' own val splits. Accuracy on their own val splits: **0.662**; on the pooled val set of all users (i.e. how well one user's model reads other people's writing): only 0.290.
* **Centralized**: one model trained with the same SGD on the pooled train data (3 seeds). Best val accuracy 0.824 at epoch 29 on average, then it overfits (train accuracy 0.990, val 0.806 after 200 epochs). Test accuracy of `best.pt`: 0.8143 ± 0.0035. These runs (and the figure) use the FedAvg lr of 0.3. Later I tuned the centralized lr as well (0.01, 0.03, 0.1, 0.3, 1.0; 3 seeds; rule committed before running): best val accuracy 0.811, 0.824, 0.827, 0.824, 0.798. **lr 0.1 is best: val 0.8265 ± 0.0028, test 0.8182 ± 0.0017.**

![Left: validation accuracy of the bounds and of FedAvg (best round; error bars = sd over seeds). Right: learning curves of the local-only (mean over clients) and centralized baselines.](../results/figures/p1_baselines.png){width=95%}

On validation the order is what I predicted: majority $\ll$ local only < FedAvg ≤ centralized (FedAvg 0.8192, tuned centralized 0.8265). On the *test* set the tuned centralized model (0.8182 ± 0.0017) and FedAvg (0.8183 ± 0.0054) are the same. Before the tuning I had written that centralized would end slightly above FedAvg on test; that was wrong. I was surprised that the gap is so small. My reading is that the non-IID-ness between writers is mild here (Section 3.6), and that the small model is the limit, not the federated training. Collaboration helps a lot:
95% of the clients get a better accuracy on their own val split from the global model than from their own local model.

![Left: val accuracy of the global FedAvg model on each client's val split vs the client's size (colour = number of classes). Right: the same against the local-only model of that client; dots above the diagonal are clients that gain from federation.](../results/figures/p1_perclient.png){width=92%}

The per-client accuracy of the global model ranges from 0.43 to 0.97 (median 0.82). It is
correlated with the client's size (r = 0.53). I think part of this is only noise: small clients have small val splits
(the smallest has 23 images), so their accuracy varies more.

## Validation tests for FedAvg

### FedAvg with C = 1, E = 1, full batch is exactly centralized gradient descent

**Reasoning.** With all clients, one local step of full-batch GD from $w$ and weights $n_k/n$,
$w-\eta\sum_k\frac{n_k}{n}\nabla L_k(w)=w-\eta\nabla L(w)$, because the pooled mean loss is
$L=\sum_k\frac{n_k}{n}L_k$. So the two must agree up to rounding in every round. This tests the sampling (all
clients), the client update, the weights and the aggregation together. **Prediction:** about $10^{-15}$ in float64.

**Measured** (`gd_equiv`, float64, lr 0.1, 20 rounds, reference = `torch.optim.SGD` + autograd on the pooled
data): the largest difference over all 20 rounds and all 108,478 parameters is
**3.9e-16** (a single step changes the weights by up to 4.2e-03).
In float32 the difference after one round is 7.5e-09. A test that always passes proves nothing,
so I also ran two **negative controls** that must fail:

* uniform weights $1/K$ instead of $n_k/n$: difference 1.5e-04 after one round (more than 11 orders of magnitude larger);
* $E=2$ compared with two GD steps: 4.2e-05.

![Left: FedAvg vs GD per round (float64) and the two controls. Right: deviation of FedAvg with E = 2 from two GD steps vs the learning rate.](../results/figures/val_gd_equiv.png){width=92%}

**A second prediction from the same reasoning.** With $E=2$ each client takes its second step from its *own*
intermediate point, so the difference from 2 global GD steps is $\eta^2\sum_k\frac{n_k}{n}H_k\nabla L_k - \eta^2 H\nabla L$, i.e.
second order in the learning rate. I predicted a slope of 2 on a log-log plot; I measured
**1.86** over lr from 0.003 to 0.3. The slope between neighbouring points is 1.72, 1.73,
1.99 and 2.02 (from small to large lr). So the second-order behaviour is clear, but the slope is below 2 at the *small*
learning rates, where I expected the theory to fit best. I do not know why; I checked that the differences there
(L2 norm about $10^{-6}$ at lr 0.003) are still far above float64 rounding. One possible reason is the ReLU: the Hessian is not smooth,
so the Taylor argument may not hold exactly, but I have not tested this. This deviation is, as I understand it, the
"client drift" of FedAvg in its simplest form.

`subset_gd` repeats the exact check with a random 10% of the clients (lr 0.2): FedAvg equals one GD step on the
union of those 10 clients' data to 2.8e-17. So the weights are normalised over the *selected* clients, as they should be.

### Invariants and the sampler

* **lr = 0** for 5 rounds: the weights change by exactly 0.0, and the val accuracy is the same number in every round. *This test failed in my first version*: the change was $4.5\times10^{-8}$, because averaging ten identical float32 vectors with weights that sum to 1 in float64 is not exact in float32. After accumulating the average in float64 the change is exactly 0. The old error was harmless, but it would have made "lr = 0 does nothing" untrue, and it is the reason the aggregation is done in float64.
* **Averaging identical client models** returns the same model: difference 0.0.
* **Number of clients per round:** `int(C*K)` gives 28 for C = 0.29 and 56 for C = 0.57; mine gives 29 and 57. C = 0.001 gives 1 client, not 0.
* **The sampler is uniform**: over 2,000 simulated rounds with C = 0.1, each client was chosen 159–237 times (expected 200), $\chi^2$ p = 0.37, and no client appeared twice in a round.

### Negative and positive controls on real training

* **Shuffled labels** (labels permuted within each client, so images carry no information about labels): val accuracy 0.042 at the end, best 0.059, which is at the majority-class level (0.056), while the training accuracy creeps up to 0.135 by memorising. This is what I predicted. It suggests the pipeline does not give labels away. It cannot say anything about duplicates, because the labels are shuffled and the duplicates are removed in these runs.
* **Uniform weights** in real training (2 seeds): 0.8131 vs 0.8154 with $n_k$ weights. I would expect only a small effect, because the client sizes are similar (118–393). The exact GD test above is where the weighting matters.
* **Can the optimiser fit?** (`overfit_one_client`) One client alone, its own data only. *My first prediction was wrong*: I expected ~100% training accuracy after 300 epochs, and lr 0.1 gave 0.985, 0.990, 1.000 for three clients. After 600 epochs every run is at ≥ 0.996 (lr 1.0 reaches 1.000), while the own-val accuracy stays around 0.72. So the model and optimiser can memorise; it is only slower than I thought.

### Duplicate leakage (why I de-duplicated)

`dup_leak` uses the two runs trained *without* de-duplication (`ctl_nodedup`). In that split, 25 val images have an exact copy in the same client's train split (I expected about 26). Accuracy on those images: **0.800** vs 0.804 on the other val images (seed 0; seed 1: 0.800 vs 0.809). **My prediction (about 100%) was wrong:** I see no sign of a leak. But the test is weak. With 25 images, one image is 4 points and the standard error is about 8 points, so I cannot tell 0.80 from the 0.89 that the model reaches on its training images. With $E=1$ the model does not memorise its training data, which I think is why 100% was too high. The effect on the total val accuracy is below 0.01 points. I still remove the duplicates, because a val image that is also a training image is wrong in principle and the effect could be larger for a model that overfits more.

## IID vs natural vs pathological partitions (changing the problem structure)

To see how much the federated structure itself costs, I kept the pooled train and val data **exactly the same**
and only changed who holds which image: *natural* (each writer's own data), *IID* (shuffled and dealt back with
the same client sizes), and *pathological* (sorted by label, cut into 200 shards, 2 shards per client, so ~2
classes per client, as in McMahan et al.). Same hyperparameters, $E\in\{1,5,20\}$, 2 seeds.

![Validation accuracy for the three partitions (band = min–max over 2 seeds).](../results/figures/p1_partition.png){width=100%}

| partition | E = 1 | E = 5 | E = 20 | val at round 50, E = 1 / 5 / 20 |
|---|---|---|---|---|
| IID | 0.822 | 0.815 | 0.814 | 0.618 / 0.751 / 0.770 |
| natural | 0.814 | 0.809 | 0.799 | 0.608 / 0.709 / 0.728 |
| pathological | 0.733 | 0.735 | 0.734 | 0.414 / 0.472 / 0.506 |

**Predictions and outcome.**

1. *IID ≥ natural $\gg$ pathological.* Confirmed. The natural split costs only about one point against IID, but the pathological split costs about 8 points and learns much more slowly and noisily. This supports my reading that the natural non-IID-ness of this data is mild.
2. *The cost of non-IID data grows with E* (more local steps = more drift). **Only partly right.** Early in training (round 50) the IID − natural gap does grow with $E$. After 1000 rounds it is 0.822 − 0.814 at $E=1$, smaller at $E=5$ and largest at $E=20$, so it is not monotone. And for the pathological split, larger $E$ did *not* hurt at all, which I did not expect. One possible reason: with lr 0.3 and ~127 images per label shard, a client's model may already fit its few classes very well after one epoch, so more epochs change little. I have only 2 seeds per cell, and the differences at the end are about one point, so I would not draw a strong conclusion here.

# Part 1.2 — Parallel clients with Ray

## Design (`fedl/ray_runner.py`)

* **One actor per selected client per round.** `ClientActor` is a Ray Core actor (`@ray.remote` class). At the start of a round the server creates one actor for each of the 4 sampled clients, calls `train.remote(...)` on all 4, waits with `ray.get`, and then kills the 4 actors with `ray.kill`. So at most 4 actors exist at any time, as the handout asks.
* **Resources.** Each actor is created with `num_cpus=1, num_gpus=0.25`. The process sees one GPU (`CUDA_VISIBLE_DEVICES`), and Ray is started with 1 GPU and 4 CPUs, so the 4 actors share the card and run at the same time. Each client therefore uses at most 1 CPU and at most 1 GPU (a quarter of one).
* **No data sharing.** At start-up each client's train split is put into Ray's object store once (`ray.put`). An actor receives only the two object references of *its own* client (images, labels). The global weights are put into the object store once per round and shared by the 4 actors.
* **The actor does the local training** with exactly the same `local_update` function as the sequential code, with the client's seed from (run seed, round, client id). It returns the new weights, $n_k$, timings, its process id and its GPU id.
* **Aggregation stays on the server** and sorts the results by client id, so the result does not depend on which actor finishes first.
* **Hyperparameters:** 4 clients per round ($C=0.04$), and otherwise the chosen configuration from Part 1.1 ($E=1$, $B=32$, lr 0.3), 1000 rounds, seed 0.

## Results

![**Part 1.2: aggregated training and validation loss (left) and accuracy (right) of the global model with Ray**, seed 0. Black dotted: the sequential run with the same seed (it lies exactly on the orange line). Grey band: two more sequential seeds of the same configuration.](../results/figures/p2_ray_curves.png){width=98%}

| | Ray run (seed 0) |
|---|---|
| final train / val accuracy | 0.8895 / 0.8116 |
| best val accuracy (round) | 0.8138 (round 945) |
| **test accuracy (`best.pt`)** | **0.8183** (`final.pt`: 0.8186) |
| same configuration, sequential, seeds 0–2: test accuracy (`best.pt`) | 0.8173 ± 0.0018 |
| wall-clock time, 1000 rounds | Ray 8957 s · sequential 77 s |

**The test accuracy with Ray is 81.8%.** With 4 instead of 10 clients per round, the test accuracy
after 1000 rounds is about the same as in Part 1.1 (0.8183 ± 0.0054 over 5 seeds); the sequential
seeds 0–2 of this configuration give 0.8173 ± 0.0018. The validation accuracy is a bit lower (0.8138 vs 0.8192),
which matches the grid result that more clients per round help, but only a little at this budget.

## Validation of the Ray implementation

**Same seed, same result, bit for bit.** Because every client's random numbers come from (seed, round, client id),
and results are sorted before averaging, a Ray run must give *exactly* the same model as the sequential run, not
just a similar one. I predicted a difference of exactly 0.

* `ray_equiv` (15 rounds, seed 7): largest weight difference **0.0**, largest val-accuracy difference 0.0.
* `ray_full_equiv` (the 1000-round run above vs the sequential twin, same machine and GPU model): final-weight difference **0.0**; of the 1001 logged rounds, 0 differ in any logged value (losses, accuracies, chosen clients). In the figure, the sequential line lies exactly on the Ray line.
* `order_sensitivity` shows why the sort is needed: aggregating the same 10 client results in reverse order *without* sorting changes the weights by 1.9e-09 (float32 addition is not associative). After 1000 rounds such tiny differences could grow into visibly different curves, and runs would not be reproducible. With sorting the difference is 0.0.

I see the "difference exactly 0" result as stronger evidence than "close curves": it means the actor really runs
the same computation on the same data, with the right client, seed and global weights.

**Actors exist only for the selected clients.** During every round I count the `ClientActor` entries in Ray's
actor table that are ALIVE: it was always 4 during the round and 0 at the start of the next
round (all 1000 rounds). Over the run, 4000 different worker processes were used,
i.e. a new process for each of the 4 × 1000 actor instances, so actors are not reused between rounds.

![**Ray actor timeline** of the first rounds (non-standard plot). Each bar is one actor: grey = start-up (new process, CUDA, receiving the client data), blue = local training, orange line = end of the round.](../results/figures/p2_ray_timeline.png){width=98%}

**What parallelism costs here (a result I did not expect to be so strong).** A Ray round took
8.9 ± 0.9 s, but the local training inside it only 0.47 s per actor. The other
8.1 s per round are actor start-up: Ray starts a new Python process, it imports PyTorch, initialises CUDA and receives
the data. The 4 actors start in parallel, but because they finish starting at slightly different times and the training
itself is so short, the 4 training intervals overlap only partly (on average 20% of a training interval is shared by all four;
see the timeline). The whole Ray run took 8957 s vs 77 s sequentially. For a model this small, creating actors
every round costs far more than it saves. The parallel version would only pay off if local training were much
longer than ~10 s (big models, many epochs) or if actors could be kept alive between rounds (which the handout
does not allow here, I think to keep memory low). On deepdish I also had to copy the conda environment to local
disk: from the NFS home directory, importing PyTorch in each new actor took ~13 s, and the first Ray test needed
minutes per round.

## Edge cases specific to Ray

| Edge case | Handling |
|---|---|
| Results come back in a different order each round | sorted by client id before averaging (bit-identical to sequential) |
| GPU memory / sharing | fractional GPU 0.25 per actor; the model is 0.4 MB, so 4 copies fit easily |
| Actor process sees no GPU although one was requested | the actor raises an error (CUDA enforcement also inside actors) |
| Non-determinism of GPU kernels in different processes | `torch.use_deterministic_algorithms(True)` and a fixed cuBLAS workspace in every actor (passed by `runtime_env`) |
| Read-only numpy arrays from the object store | copied before turning into tensors (PyTorch warned about non-writable arrays) |
| Actors outliving the round | killed explicitly; the ALIVE count before each round is 0 |
| Fewer GPUs/CPUs than actors | Ray queues an actor until resources are free; correctness does not change, only time |

# Part 2 — Differential privacy with the Laplace mechanism

## The mechanism as implemented, and three decisions

Every client perturbs its own images before training: $X'=X+\varepsilon$, with every one of the 784 entries of
$\varepsilon$ drawn independently from Laplace(0, $b$) (`numpy.random.Generator.laplace`). $X$ is the image exactly as
given (background 1.0); the inversion $1-X'$ happens afterwards inside the network, so the mechanism is the
handout's. Everything else (FedAvg, $C=0.1$, $E=1$, $B=32$, 1000 rounds, the network) is as in Part 1.1.

**Decision 1: noise is added once per client dataset, not every epoch.** Each client draws its noise once, for its
train and its val split, from its own random stream (seed, a fixed tag, client id), and from then on only holds
$X'$. My reasoning: the guarantee of the Laplace mechanism is about *one* release of $X'$. Everything computed from
$X'$ afterwards — every epoch, every local model, every update sent to the server — is post-processing and costs
no extra privacy. If a client drew fresh noise every epoch, each epoch would be a new release of the same image, and
the guarantees would add up (basic composition): with $C=0.1$ and 1000 rounds a client trains about 100 epochs, so
the ε would be about 100 times larger. Section 5.5 measures this with an attack.

**Decision 2: no clipping of $X'$ to [0, 1].** The background is exactly 1.0, so clipping removes all positive
noise there: a background pixel becomes $\min(1+\varepsilon,1)$, whose mean is $1-b/2$, and an ink pixel at 0 gets mean $+b/2$ (for small $b$; Section 5.5 has the exact formula for clipping on both sides). So clipping shrinks the contrast between ink and background by about $b$ and biases every pixel, while the
unclipped $X'$ is unbiased ($\mathbb{E}[X']=X$). Clipping is post-processing, so it does not change the privacy
guarantee either way; it is purely a question of accuracy. Inverting the image does not help here: after
inversion the background is at 0 and gets the same bias with the opposite sign. I measured the bias and the effect on accuracy (Section 5.5). The accuracy results are mixed, so the main reason I keep "no clipping" is that the handout defines $X'=X+\varepsilon$.

**Decision 3: tune the learning rate for every $b$, on the perturbed validation split.** Noisy inputs have a much
larger scale (std $\sqrt2\,b$ per pixel), so I expected the best learning rate to change with $b$. A private client
only has its perturbed val split, so I chose lr per $b$ by the aggregated *perturbed* val accuracy (seed 0, lr from
0.003 to 2; `dp_lr` group, 77 runs), and then ran 3 seeds with that lr. For diagnosis only, I also logged the
accuracy on the clean images (train and val), which a real client would not have. This decision turned out to be
the most interesting part of Part 2 (Section 5.4).

**What the server sees and what I report.** "Training accuracy" = global model on the perturbed train splits (the
data the clients train on). "Validation accuracy" = global model on the perturbed val splits. "Test accuracy" = on
the clean held-out test set, as the handout asks; I also report the accuracy on a perturbed copy of the test set.

## Formal privacy of $X'$ (edge case: what is a "neighbouring" dataset?)

For the Laplace mechanism, $f(D)+\text{Lap}(\Delta/\varepsilon_{\text{DP}})$ is $\varepsilon_{\text{DP}}$-DP, where $\Delta$
is the L1 sensitivity of $f$. Here $f$ is the identity on the pixels, so $\varepsilon_{\text{DP}}=\Delta/b$, and
everything depends on what we protect:

| unit of privacy | sensitivity $\Delta$ | $\varepsilon_{\text{DP}}$ | $b=0.1$ | $b=1$ |
|---|---|---|---|---|
| one pixel value (changes by at most 1) | 1 | $1/b$ | 10 | 1 |
| one whole image (all 784 pixels may change) | 784 | $784/b$ | 7,840 | 784 |
| one user (~318 images) | ~318 · 784 | ~250,000/$b$ | ~2.5 million | ~250,000 |

So the handout's mechanism gives a reasonable per-*pixel* guarantee for $b$ around 1, but for a whole image, which
is what I would actually want to protect, ε is 784 even at $b=1$ and in the thousands at $b=0.1$. In my understanding, a guarantee with
ε that large says almost nothing. Also, the mechanism only perturbs the images: the labels are used as they are, so they get no protection at all. This is why I also measure privacy empirically, with an attack.

## Results (questions 1, 2, 3)

![**Noisy images.** Three training images of one user at increasing $b$. Rows 1, 3, 5: $X'$ without clipping (shown on [−1, 2]); rows 2, 4, 6: the same $X'$ clipped to [0, 1].](../results/figures/p3_noisy_images.png){width=72%}

![**Aggregated training (left) and validation (right) accuracy vs communication round** for several noise scales, both on the perturbed data the clients hold. 3 seeds (band = min–max). The lr is the one chosen for each $b$.](../results/figures/p3_dp_curves.png){width=100%}

![**Question 2: final training accuracy and test accuracy vs noise scale $b$** (left, solid lines; mean ± sd over 3 seeds). The dashed line uses the learning rate that the *clean* val split would have chosen (an oracle that a private client does not have). Right: diagnostics of the same runs. Top axis: per-pixel ε = 1/b.](../results/figures/p3_dp_acc_vs_b.png){width=100%}

| $b$ | lr | final train acc (perturbed) | train acc on clean images | val acc (perturbed) | **test acc (clean)** | test acc, oracle lr | test acc on perturbed test |
|---|---|---|---|---|---|---|---|
| 0 | 0.3 | 0.892 | 0.892 | 0.814 | **0.815** ± 0.001 | same | 0.815 |
| 0.01 | 1.0 | 0.946 | 0.939 | 0.817 | **0.813** ± 0.005 | same | 0.812 |
| 0.03 | 1.0 | 0.982 | 0.924 | 0.806 | **0.813** ± 0.005 | same | 0.804 |
| 0.05 | 1.0 | 0.998 | 0.899 | 0.785 | **0.815** ± 0.004 | same | 0.784 |
| **0.1** | 1.0 | 1.000 | 0.842 | 0.706 | **0.797** ± 0.003 | same | 0.710 |
| 0.2 | 2.0 | 1.000 | 0.758 | 0.528 | **0.736** ± 0.006 | 0.743 | 0.533 |
| 0.3 | 0.01 | 0.493 | 0.560 | 0.407 | **0.563** ± 0.001 | 0.683 | 0.414 |
| 0.5 | 0.01 | 0.427 | 0.526 | 0.267 | **0.527** ± 0.002 | 0.547 | 0.266 |
| 0.75 | 0.01 | 0.413 | 0.451 | 0.159 | **0.450** ± 0.002 | same | 0.153 |
| 1.0 | 0.01 | 0.449 | 0.374 | 0.102 | **0.376** ± 0.010 | same | 0.096 |
| 1.5 | 0.003 | 0.224 | 0.215 | 0.068 | **0.220** ± 0.019 | 0.269 | 0.069 |
| 2.0 | 0.003 | 0.265 | 0.190 | 0.055 | **0.189** ± 0.011 | same | 0.054 |

All numbers are of `final.pt` after 1000 rounds, mean over 3 seeds. "same" = the oracle would choose the same lr.

**Question 1 (FedAvg on perturbed data, C = 10%).** For my chosen noise scale **$b=0.1$** (justified below), the
training accuracy on the perturbed data reaches 1.000 and the validation accuracy on the
perturbed data 0.706 (curves above). **The test accuracy is 0.797 ± 0.003**
(3 seeds), against 0.815 without noise.

**Question 3: how the noise scale affects training and test accuracy.** I see three regimes.

1. **$b\leq0.05$: little or no cost when the lr is tuned.** Test accuracy stays at 0.815–0.813 (no noise: 0.815). The noise is small compared with the ink/background difference of 1 (std 0.071 at $b=0.05$). The table uses lr 0.3 for $b=0$ (the Part 1.1 model) but lr 1.0 for these $b$, so I later tuned $b=0$ with the same rule. It also picks lr 1.0; its test accuracy is 0.812 ± 0.005 (3 seeds), so with the same lr $b\leq0.05$ costs nothing that I can measure. With lr fixed at 0.3 (seed 0 only) there is a small loss: 0.815, 0.811, 0.805 and 0.780 for $b$ = 0.01, 0.03, 0.05, 0.1. The higher lr also explains part of the higher training accuracy.
2. **$0.1\leq b\leq0.2$: test accuracy falls, while training accuracy goes *up* to 1.000.** This surprised me at first. My explanation: with continuous noise in 784 dimensions, every noisy training image is unique and almost surely linearly separable from the others, so the network can memorise the training set through the noise itself. The right panel shows it: on the *clean* versions of the same training images, accuracy falls (0.842 at $b=0.1$, 0.758 at $b=0.2$). So "training accuracy" stops measuring learning and starts measuring memorisation of noise. The gap between training and test accuracy is therefore not a sign of a bug, but of overfitting to the noise.
3. **$b\geq0.3$: accuracy collapses**, to 0.376 at $b=1$ and 0.189 at $b=2$ — still well above the majority class (0.056), so even very noisy images carry some signal when averaged over many images. The jump in the *training* curve between $b=0.2$ and $0.3$ (1.000 $\rightarrow$ 0.493) is mostly caused by the learning rate changing from 2.0 to 0.01 (next subsection), not by the noise alone; I want to be clear about this because the plot alone suggests otherwise.

Two more observations: (a) the model is better on clean test images than on perturbed ones (at $b=0.1$:
0.797 vs 0.710). I think this makes sense: the clean image is the mean of the noise
distribution the model was trained on, so it is a "typical" input; a new noisy image adds noise the model has
never seen. (b) The validation accuracy on perturbed data tracks the perturbed-test accuracy almost exactly, so the
perturbed validation set is an unbiased estimate of performance on *noisy* data, but not of performance on clean data.

**Which $b$ would I use? $b=0.1$.** My rule was: the largest $b$ whose accuracy on clean *validation* images is within about 3
points of the no-noise model (the rule uses no test data, but I must say that I set it after I had seen the whole table, including the test column, so it is not a blind choice; clean val data is also something a private client would not share). (Against the $b=0$ model with the tuned lr, whose val accuracy is 0.817, the rule gives the same $b$.) At $b=0.1$ the clean val accuracy is
0.792 vs 0.814; the next value, $b=0.2$, loses about 9 points. The noise at $b=0.1$ is
visible (std 0.14 per pixel), and it gives per-pixel ε = 10.
**But I do not think $b=0.1$ protects the images much**, and I want to be honest about that. The formal per-image ε
is 7,840, and in the attack below an attacker identifies 98.8% of the noisy images. With the
attack, meaningful protection starts around $b\approx1$ (14.1% identified), where the model only reaches
0.376 accuracy. So for this mechanism I could not find a $b$ that gives both real privacy and a useful model. In my
view this is a limit of perturbing the inputs: every pixel of every image is released, and the noise needed to hide
784 correlated pixels destroys the signal. A method that adds noise to the *model updates* (DP-SGD) is, as far as I know, the usual answer
(Section 6). If the data were less sensitive and I only wanted to blur single pixels, $b=0.1$ would be my choice.

## Tuning under privacy: a validation finding

The lr chosen on the perturbed val split is 1.0 for $b\leq0.1$, but drops to 0.01 for $b=0.3$ to $1$ and 0.003 above.
The *clean* val split (oracle, diagnostic only) would have chosen 1.0 at $b=0.3$ and
0.3 at $b=0.5$. With the oracle lr the test accuracy is 0.683 instead of
0.563 at $b=0.3$ (dashed line in the figure).

![**lr tuning for every $b$** (seed 0, accuracy on the perturbed val split, mean of the last 20 rounds). Red = chosen. Zeros at large lr and large $b$ are runs that diverged (non-finite weights) and were stopped.](../results/figures/p3_dp_lr_tuning.png){width=62%}

My explanation (not tested further): a large lr lets the model memorise the training noise (training accuracy 1.000); this
hurts on *new noisy* images, which is what the perturbed val split measures, but much less on clean images. A
small lr underfits, which looks better on noisy val data. So the model-selection signal a private client has
points in the wrong direction for clean-data accuracy. The runs with one fixed lr (0.3) for every $b$ agree:
at $b=0.3$ they reach 0.681 test accuracy. A practical consequence: if the goal is accuracy on
clean data, one would need some clean public validation data to tune, which a pure local-DP setting does not have.
For $b\geq1.5$ the chosen lr is at the lower edge of my grid; I did not extend it further because all learning
rates there give 3–7% perturbed-val accuracy, close to chance. Five runs diverged (non-finite weights): lr = 2
at $b=1$, and lr = 1 and 2 at $b=1.5$ and $b=2$. My code detects this and records it instead of crashing.

## Validation tests for Part 2

**The noise has the right distribution** (`laplace`, moments: all 19,908,896 noise values of the training data at each $b$; KS tests: a random 200,000 of them):

| $b$ | mean | std (expected $\sqrt2 b$) | mean $\lvert\varepsilon\rvert$ (expected $b$) | excess kurtosis (expected 3) | KS vs Laplace: p | KS vs Gaussian of same std: p |
|---|---|---|---|---|---|---|
| 0.05 | 2.6e-05 | 0.0707 (0.0707) | 0.0500 | 2.999 | 0.77 | 0e+00 |
| 0.3 | 1.5e-04 | 0.4244 (0.4243) | 0.3001 | 2.999 | 0.77 | 0e+00 |
| 1.0 | 5.1e-04 | 1.4145 (1.4142) | 1.0003 | 2.999 | 0.77 | 0e+00 |

The KS p-value is the same for every $b$ because I used the same seed, so the samples are the same numbers scaled by
$b$ (Laplace is a scale family). So the three rows are one independent KS test, not three. The Gaussian with the same variance is
rejected, which shows the test can tell the two apart. Neighbouring pixels are uncorrelated
(-0.0026), different seeds give independent noise, the same seed gives identical noise, and the
per-epoch sampler used in the "fresh noise" ablation has std 0.4243 at $b=0.3$.
**Noise is drawn once:** the hash of a client's training tensor is identical before and after 30 rounds of training
(`c167992c8f71f9dc9f1c353321e7d05a`).

![Histogram of the injected noise (log scale) with the Laplace density and a Gaussian of equal variance: the Laplace tails are much heavier.](../results/figures/val_laplace_hist.png){width=52%}

**$b=0$ reproduces the no-noise run exactly** (`b_zero`, 40 rounds): the weight difference is **0.0**,
because the noise has its own random stream and $b=0$ skips it. With $b=10^{-4}$ the weights differ
(by 9.4e-03), but the val accuracy is the same, as predicted. In the full 1000-round runs, the $b=0$ runs
(`dp_b0_s*`) and the Part 1.1 runs (`final_s*`) with the same seeds have identical final weights:
largest difference 0.0 over seeds 0–2.

**Clipping bias matches the closed form** (`clip_bias`). For $X\in\{0,1\}$ the mean of $\mathrm{clip}(X+\varepsilon,0,1)$ is
$X+\frac b2(e^{-X/b}-e^{-(1-X)/b})$:

| $b$ | background (X = 1): measured / expected | ink (X = 0): measured / expected | unclipped background mean |
|---|---|---|---|
| 0.1 | 0.9500 / 0.9500 | 0.0501 / 0.0500 | 1.0000 |
| 0.3 | 0.8554 / 0.8554 | 0.1450 / 0.1446 | 1.0000 |
| 1.0 | 0.6839 / 0.6839 | 0.3165 / 0.3161 | 0.9999 |

**Ablations: clipping and fresh noise** (this figure: same lr per $b$ as the main runs; clipping 3 seeds, fresh noise 2 seeds).

![Left: clean test accuracy with and without clipping. Right: noise drawn once (main) vs fresh noise every local epoch.](../results/figures/p3_dp_ablations.png){width=92%}

* **Clipping: the answer depends on the lr and on which test set I use.** My first comparison (figure above, left) gave the clipped runs the lr that was tuned for *unclipped* data. There clipping was lower on clean test images at every $b$ (for example 0.365 vs 0.563 at $b=0.3$). That was not fair, so I tuned the lr for the clipped data too (same 7 values, seed 0, perturbed val; then 3 seeds). I committed the rule and a prediction to `PLAN.md` first. Each cell is "no clipping / clipping":

| $b$ | clean test, lr from perturbed val | clean test, lr from clean val (oracle) | perturbed test, lr from perturbed val | lr used (perturbed val) |
|---|---|---|---|---|
| 0.05 | 0.815 / 0.807 | 0.815 / 0.807 | 0.784 / 0.800 | 1.0 / 1.0 |
| 0.1 | 0.797 / 0.778 | 0.797 / 0.778 | 0.710 / 0.753 | 1.0 / 1.0 |
| 0.3 | 0.563 / 0.621 | 0.683 / 0.621 | 0.414 / 0.471 | 0.01 / 1.0 |
| 0.5 | 0.527 / 0.364 | 0.547 / 0.504 | 0.266 / 0.313 | 0.01 / 0.03 |
| 1.0 | 0.376 / 0.263 | 0.376 / 0.376 | 0.096 / 0.157 | 0.01 / 0.01 |
| 2.0 | 0.189 / 0.222 | 0.189 / 0.286 | 0.054 / 0.083 | 0.003 / 0.01 |

![**Clipping with its own learning rate** (3 seeds, ±1 sd). Left: clean test accuracy, lr chosen on the perturbed val split; dotted = my first, unfair comparison. Middle: lr chosen on the clean val split. Right: accuracy on a perturbed test copy (clipped as well for the clipped runs).](../results/figures/p3_clip_tuned.png){width=100%}

On *perturbed* test images clipping is better at every $b$. On *clean* test images it is worse at $b\leq0.1$, better at $b=0.3$, worse at $b=0.5$ and $1$, and at $b=2$ the difference is within the spread. With the oracle lr it is worse up to $b=0.5$, equal at $b=1$ and better at $b=2$ (where the unclipped lr sits at the edge of my grid, so this point is uncertain). My prediction was that clipping still loses on clean test for $b\geq0.3$ with a smaller gap, and wins on perturbed test: the second half was right, the first half only partly. Part of the jumping at $b=0.3$ and $0.5$ comes from the lr that the perturbed val split picks (Section 5.4), not from clipping itself. At my chosen $b=0.1$ clipping is about 2 points worse on clean test and about 4 points better on perturbed test. So I would not say that clipping is good or bad in general.

* **Fresh noise every epoch is more accurate at small $b$** (0.823 vs 0.797 at $b=0.1$; 2 seeds), as I expected: new noise each epoch acts like data augmentation and prevents memorising one fixed noise pattern. At $b=0.3$ and $1$ (small lr) there is no difference. The accuracy gain is not free (next paragraph).

**An empirical privacy test** (`reid_attack`, non-standard). A strong attacker knows all 31,825 clean training
images and sees one noisy image $X'$; it guesses the source image as the nearest clean image in L1 distance (for
Laplace noise this is the maximum-likelihood guess). Chance is 1/31,825. Success rate over 1,000 queries:
0.996 at $b=0$ (not 1.000, I think because of the exact duplicates), 0.988 at $b=0.1$, 0.846 at $b=0.3$,
0.607 at $b=0.5$, 0.141 at $b=1$, 0.012 at $b=2$.

![Left: privacy–utility frontier — attack success vs clean test accuracy for every $b$ (main runs). Right: attack success when the attacker can average $k$ independent noisy copies of the same image ($b=2$), and the prediction "one copy with noise $b/\sqrt{k}$".](../results/figures/p3_privacy.png){width=95%}

The right panel is the quantitative reason for Decision 1. If a client released a fresh noisy copy every epoch, an
attacker who sees $k$ of them can average them, which (if the noise std is all that matters) works like one copy with noise $b/\sqrt k$. At
$b=2$, one copy is identified 0.7% of the time, 10 copies 18.5%, and 50 copies
79.7%. So averaging helps the attacker a lot, which is the composition effect measured
instead of derived. **But my quantitative prediction was wrong:** the attack improves more slowly than "one copy
with $b/\sqrt k$" (grey line); at $k=10$ that rule predicts about 0.45 and I measured 0.185. My guess is
that the average of $k$ Laplace variables is close to Gaussian, and for Gaussian noise the L1 nearest neighbour is no
longer the best rule (L2 would be), so my attacker is weaker than it could be. I have not tested this, so the
measured curve should be read as a lower bound on what an attacker could do.

## Edge cases specific to Part 2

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

# With three more months: further tests and experiments

In rough order of what I think would teach me most:

1. **Tune jointly, and with more seeds.** I tuned lr first (at $E=5$) and then $C$ and $E$; afterwards lr = 1.0 looked slightly better at $E=1$ on validation (not on test). The late tuning of the baselines showed how much an untuned lr can change a conclusion. A joint search over (lr, $E$, $B$, rounds) with 5+ seeds and a proper statistical test (paired over seeds) would tell me which of my 0.3–0.5-point differences are real. For Part 2, I would also tune the number of rounds per $b$, because the small learning rates chosen for large $b$ were probably not converged after 1000 rounds.
2. **Separate overfitting from client drift.** Large $E$ lowered the final val accuracy. A run with weight decay or dropout, and a run with FedProx (a proximal term towards the global model), would show which of the two causes it. The exact relation "E = 2 deviates from GD by O(lr²)" could be extended into a measured drift-vs-heterogeneity curve by mixing the IID and pathological partitions with a parameter.
3. **A proper privacy evaluation of the input mechanism.** My re-identification attack assumes the attacker knows the clean images. I would add (a) membership inference on the trained model, comparing clients' train vs val images, which is closer to what an attacker of a federated model can do, (b) a reconstruction attack (denoising $X'$ with a model trained on public EMNIST) to measure how much of each image an attacker can recover at each $b$, and (c) compare with DP-SGD on the client updates (clipping + Gaussian noise, with a privacy accountant), which protects a whole client's contribution with a meaningful ε. I suspect DP-SGD gives much better accuracy for the same formal ε, but I have not measured it.
4. **Noise-aware training for Part 2.** The model memorises the noise (perturbed-train accuracy 1.0 at moderate $b$). Denoising the inputs (e.g. a local average filter, which is post-processing and keeps the guarantee), a smaller first layer, or data augmentation with *simulated* extra noise might recover accuracy. A model selection rule that works under privacy (my perturbed-val rule picked bad learning rates for $b\geq0.3$) would also be worth studying: for example, a small public clean validation set, or a correction for the known noise level.
5. **Systems tests for Ray.** Use a model large enough that local training takes longer than the actor start-up, measure speed-up vs the number of parallel actors, and test failures (an actor that crashes or is slow): FedAvg should then continue with the clients that answered, with weights re-normalised over those clients. I would also test with more than one GPU and with actors that are kept alive between rounds, to measure the memory/time trade-off the handout mentions.
6. **More data checks.** Near-duplicates (not only exact copies), possibly mislabelled images (the classes with 4–15% accuracy are candidates), and a user-level split (some *users* only in test) to measure generalisation to new writers, which I think is the harder and more realistic question for federated learning.
