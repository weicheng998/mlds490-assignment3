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
pip install -r requirements.txt                 # + train_data.npy / test_data.npy in data/
python -m fedl.datastats                        # data statistics (no GPU)
bash scripts/run_group.sh 0,1,2,3 2 lr          # lr sweep            -> python -m fedl.choose
bash scripts/run_group.sh 0,1,2,3 2 grid central                     # C x E grid, centralized
python -m fedl.baselines && python -m fedl.choose                    # local-only, majority; -> C, E
bash scripts/run_group.sh 0,1,2,3 2 final partition controls ray_twin batch lr_e1 dp_lr dp_fixedlr
PY=/tmp/kgh4513/myenv/bin/python bash scripts/run_group.sh 0 1 ray  # Part 1.2 (Ray actors)
python -m fedl.choose                                                # -> lr for every noise scale b
bash scripts/run_group.sh 0,1,2,3 2 dp dp_clip dp_fresh              # Part 2
python -m fedl.evaluate --all                                        # held-out test accuracy
python -m fedl.validate && python -m fedl.validate --tests dup_leak ray_full_equiv
python -m fedl.plot && bash report/build.sh                          # figures, summary.json, this PDF
```

Training, evaluation and validation **require CUDA** and stop with an error if no GPU (or more than one GPU) is
visible; `--allow-cpu` exists only for local smoke tests. Single run:
`python -m fedl.train --name x --C 0.1 --E 1 --B 32 --lr 0.3 --rounds 1000 --seed 0 [--b 0.3 --executor ray]`.

**Where the numbers come from.** Every number in this report is read from a result file. `fedl/plot.py` makes the
figures and collects the numbers into `results/summary.json`; `report/build.py` fills them into this text and
refuses to build if one is missing. Test accuracy is computed by `fedl/evaluate.py`, the only module that opens
`test_data.npy`; the training code never loads it, and every hyperparameter was chosen by `fedl/choose.py` from
validation accuracy only.

**How I approached validation.** Most of the grade is about showing the algorithm is correct and tuned, so for
each test I wrote down the expected outcome first (in `fedl/validate.py` and `README.md`), then measured. Where I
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
