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
