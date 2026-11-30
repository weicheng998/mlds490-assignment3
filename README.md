# MLDS 490 — Assignment 3: Federated Learning and Differential Privacy

Author: Weicheng (GitHub `weicheng998`) · Repository: https://github.com/weicheng998/mlds490-assignment3 ·
Report: [`report/report.pdf`](report/report.pdf)

FedAvg written from scratch (PyTorch only, no FL packages) on the 100-user Federated EMNIST subset (62 classes),
the same FedAvg with Ray Core actors (Part 1.2), and the Laplace input-perturbation mechanism X′ = X + Lap(0, b)
(Part 2). Model everywhere: a 2-layer fully connected network 784 → 128 → 62 with ReLU.

**Main results** (all numbers from `results/summary.json`; details in the report):

| | test accuracy (held-out, 3,621 images) |
|---|---|
| Part 1.1 FedAvg, C = 0.1, E = 1, B = 32, lr 0.3, 1000 rounds | 0.8183 ± 0.0054 (5 seeds) |
| Part 1.2 Ray actors, 4 clients per round | 0.8183 (seed 0; bit-identical to the sequential run) |
| Part 2 Laplace noise, b = 0.1 (chosen) | 0.7975 ± 0.0034 (3 seeds); b = 0: 0.815, b = 0.3: 0.563, b = 1: 0.376 |
| centralized SGD, tuned lr 0.1 (test) | 0.8182 ± 0.0017 (3 seeds) |
| for reference, **validation** accuracy: local-only / majority class | 0.662 / 0.056 |
 Requirements checklist: `REQUIREMENTS.md`.
Design decisions and the experiment plan: `PLAN.md`.

## Setup

```bash
conda activate myenv                 # deepdish: PyTorch 2.14.1+cu126, Python 3.11
pip install -r requirements.txt      # numpy, scipy, matplotlib, ray[default]==2.40.0
# data: put train_data.npy and test_data.npy (from Canvas) into data/   (not in the repo)
```

**CUDA is enforced.** `fedl.train`, `fedl.sweep`, `fedl.evaluate`, `fedl.baselines` and `fedl.validate` stop with an
error when no GPU is visible, and also when more than one GPU is visible (set `CUDA_VISIBLE_DEVICES` to one card).
`--allow-cpu` exists only for local smoke tests. `fedl.datastats`, `fedl.choose` and `fedl.plot` only read files.

**Ray on deepdish.** The home directory is on NFS, and a fresh Ray actor process needs ~13 s just to import torch
from there. I copied the conda env to local disk once (`rsync -a ~/.conda/envs/myenv/ /tmp/kgh4513/myenv/`) and
start Ray runs with `PY=/tmp/kgh4513/myenv/bin/python`; Ray workers use the driver's interpreter.

## Code

```
fedl/common.py      CUDA check, determinism, the MLP (784-128-62, input inverted to 1 - x), evaluation
fedl/data.py        loading, exact-duplicate removal, per-client 80/20 split, IID / pathological re-partition,
                    Laplace perturbation (once per client dataset, own RNG stream, optional clipping)
fedl/fedavg.py      FedAvg: client sampling, local SGD (hand-written backprop + autograd reference),
                    weighted aggregation, global-model metrics, first-10-rounds trace
fedl/ray_runner.py  Ray Core: one ClientActor per selected client per round (1 CPU, 1/4 GPU), killed after the round
fedl/train.py       one run -> results/runs/<name>/ (config, metrics.csv, summary, trace) + checkpoints/<name>/
fedl/sweep.py       named experiment groups (exact configs: python -m fedl.sweep --group <g> --list)
fedl/choose.py      hyperparameter choice from validation scores only -> results/choices.json
fedl/evaluate.py    held-out test evaluation (only this and datastats read test_data.npy)
fedl/baselines.py   majority class and local-only lower bounds (centralized upper bound = group "central")
fedl/validate.py    validation experiments -> results/validation/<test>.json
fedl/datastats.py   data inspection -> results/data/stats.json + data figures
fedl/plot.py        all figures -> results/figures/, all reported numbers -> results/summary.json
report/             report_src.md (text with {{placeholders}}), build.py, build.sh -> report.pdf
scripts/            run_group.sh (sharded runs on one host), remote.sh (detached start on deepdish), sync_*.sh
```

## Reproducing everything

All commands run from the repository root on a deepdish node. `run_group.sh <gpus> <procs per gpu> <groups>` runs
the shards of a group in parallel (several small processes share a card; each process sees one GPU). Finished runs
are skipped, so every command can be restarted. `SHARD0`/`NTOTAL` split one group over several hosts.

```bash
python -m fedl.datastats                                   # 1. data statistics and figures (no GPU)
bash scripts/run_group.sh 0,1,2,3 2 lr                     # 2. learning-rate sweep (C=0.1, E=5, B=32)
python -m fedl.choose                                      #    -> lr in results/choices.json
bash scripts/run_group.sh 0,1,2,3 2 grid central           # 3. C x E grid (3 seeds) + centralized baseline
CUDA_VISIBLE_DEVICES=0 python -m fedl.baselines   # majority class + local-only baseline
python -m fedl.choose                                      #    -> C, E
bash scripts/run_group.sh 0,1,2,3 2 final batch partition controls lr_e1 dp_lr dp_fixedlr   # 4. chosen config etc.
bash scripts/run_group.sh 3 1 ray_twin                     #    sequential twin: SAME host/GPU model as the Ray run
PY=/tmp/kgh4513/myenv/bin/python bash scripts/run_group.sh 2 1 ray                  #    Part 1.2 (Ray actors)
python -m fedl.choose                                      #    -> lr per noise scale b (+ clean-val oracle, diagnostic)
bash scripts/run_group.sh 0,1,2,3 2 dp dp_clip dp_fresh dp_oracle                   # 5. Part 2
bash scripts/run_group.sh 0,1,2,3 2 late_lr && python -m fedl.choose && bash scripts/run_group.sh 0,1,2,3 2 late_final   #    late lr tuning
bash scripts/final_checks.sh 0                             # 6. test accuracy of every run + validation suite
bash scripts/ray_checks.sh 2                               #    Ray tests (on the Ray host, after the Ray run)
bash scripts/sync_down.sh                                  # 7. (laptop) pull results
python -m fedl.plot && bash report/build.sh                # 8. figures, summary.json, report PDF
```

Single run: `python -m fedl.train --name test1 --C 0.1 --E 5 --B 32 --lr 0.3 --rounds 1000 --seed 0
[--b 0.3 --clip 0 --noise-mode once|fresh --partition natural|iid|pathological|pooled --executor seq|ray]`.

## Experiment groups (`fedl/sweep.py`)

| group | what | runs |
|---|---|---|
| `lr` | lr ∈ {0.01, 0.03, 0.1, 0.3, 1, 2, 3}, C=0.1, E=5, B=32, 2 seeds | 14 |
| `lr_e1` | check after choosing E = 1: lr ∈ {0.1, 1.0}, 2 seeds | 4 |
| `grid` | C ∈ {0.02, 0.05, 0.1} × E ∈ {1, 5, 10, 20}, 3 seeds | 36 |
| `central` | one "client" with all train data (1 round = 1 epoch), 3 seeds — upper bound | 3 |
| `final` | chosen (C, E, B, lr), 5 seeds, test accuracy | 5 |
| `batch` | B ∈ {8, 16, 64, full} at the chosen config, 2 seeds | 8 |
| `partition` | natural vs IID vs pathological (2 shards per client) × E ∈ {1, 5, 20}, 2 seeds | 18 |
| `controls` | shuffled labels; no de-duplication; uniform instead of n_k weights; 2 seeds | 6 |
| `ray` / `ray_twin` | Part 1.2: Ray actors, 4 clients/round; sequential twin with the same seed (+2 seeds) | 1 + 3 |
| `dp_lr` | lr ∈ {0.003, 0.01, 0.03, 0.1, 0.3, 1, 2} for every b > 0 (seed 0), chosen on the perturbed val split | 77 |
| `dp_oracle` | diagnostic: lr chosen on the *clean* val split, where it differs (b = 0.2, 0.3, 0.5, 1.5), 3 seeds | 12 |
| `dp` | b ∈ {0, 0.01, …, 2}, lr tuned per b, 3 seeds | 36 |
| `dp_fixedlr` | same lr for every b (seed 0) | 11 |
| `dp_clip` | clip X′ to [0, 1], 3 seeds | 18 |
| `late_lr` / `late_final` | lr tuning of the centralized baseline, of the clipped DP runs and of b = 0; then 3 seeds (protocol and predictions: `PLAN.md` section 6) | 64 + 39 |
| `dp_fresh` | fresh noise every local epoch instead of once, 2 seeds | 6 |

## Validation tests (`python -m fedl.validate --tests <name>`)

Every test writes its prediction and the measured numbers to `results/validation/<name>.json`; the report discusses
each one. "Expected" is what the test should show; several rows were updated after running, and the report says which predictions were wrong or not written down in advance.

| test | what it does | expected result |
|---|---|---|
| `gd_equiv` | FedAvg with C=1, E=1, full batch vs an independent autograd + `torch.optim.SGD` full-batch GD on the pooled data, 20 rounds, float64. Controls: uniform weights, E=2. E=2 deviation vs lr | diff ≈ 1e-16 every round; controls ≥ 1e-5; deviation ∝ lr² (log-log slope 2) |
| `subset_gd` | E=1 full batch with 10 random clients vs one GD step on the union of their data | diff ≈ 1e-16 |
| `manual_grad` | hand-written backprop vs autograd, several E and B, real client data | ≈ 1e-16 (float64), ≈ 1e-7 (float32) |
| `invariants` | lr = 0 leaves the model unchanged; averaging identical models; m = floor(C·K) for awkward C (0.29·100 = 28.999…); client sampler uniform without replacement (χ²) | exact 0; m(0.29) = 29; χ² p > 0.01 |
| `order_sensitivity` | aggregating the same client results in a different order | ~1e-8 or smaller difference unsorted, 0 after sorting by client id |
| `ray_equiv` | 15 rounds Ray vs sequential, same seed; ClientActors alive during / between rounds | bit-identical weights; 4 alive during, 0 between |
| `ray_full_equiv` | final weights of the 1000-round Ray run vs its sequential twin | bit-identical |
| `laplace` | noise mean, std (√2·b), E\|ε\| (b), excess kurtosis (3), KS vs Laplace and vs Gaussian of equal std, pixel correlation, same data tensor before and after training | all match; Gaussian rejected; data unchanged across rounds |
| `clip_bias` | mean of clipped X′ on background (X = 1) and ink (X = 0) pixels vs closed form | 1 − b/2 and b/2 |
| `b_zero` | b = 0 vs the no-noise run; b = 1e-4 | bit-identical; within 1 pp |
| `overfit_one_client` | one client alone for 600 epochs | train accuracy → ~1 (≥ 0.996 measured; at 300 epochs only 0.985–1.0) |
| `reid_attack` | attacker knowing all clean train images identifies the source of X′ by L1 nearest neighbour; vs b and vs k averaged fresh copies | ~1 at small b, falls with b, rises with k like b/√k |
| `dup_leak` | without de-duplication: accuracy on val images whose copy is in the same client's train split | I predicted ~100%; measured 0.800 vs 0.804 (no measurable leak at E = 1, since the model fits only ~89% of its train images). Reported as a wrong prediction |

Further checks are computed in `fedl/plot.py` from the runs (all in `summary.json`): first-10-rounds trace
(weights sum to 1, local loss < global loss, cosine similarity of client updates), centralized / local-only /
majority bounds, IID vs non-IID, round-to-round fluctuation vs number of clients, label-shuffle control, Ray actor
timeline, privacy–utility frontier.
