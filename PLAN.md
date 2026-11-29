# Plan and decision log

## 1. Data findings (verified with `python -m fedl.datastats`, numbers in `results/data/stats.json`)
- `train_data.npy`: object array of 100 dicts; `images` is a *list* of 28×28 float32 arrays, `labels` a list of int32.
  `test_data.npy[0]` is the pooled test set (3,621 images). I convert both to arrays on load.
- 31,825 train images; per client 118–393 (median 331). Pixels in [0,1]; 88.7% of train pixels are exactly 1.0
  (white background), ink is near 0.
- 62 classes in train and test. Each client has 37–61 classes (median 56). Majority class (label 24) is 5.77% of
  train and 6.10% of test → majority-class baseline ≈ 6%.
- Exact duplicates in train: 83 pairs (no triples). 81 pairs are **adjacent images inside one client** (one per
  client for 81 clients — looks like an artefact of how the subset was built). 2 pairs are shared between clients 82
  and 83 (same label). All 83 pairs have the same label in both copies.
- 18 test images exactly equal a train image (same label), spread over 18 clients. 2 test-internal duplicate pairs.

## 2. Design decisions (and why)
| # | Decision | Reason |
|---|---|---|
| D1 | Model 784→128→62, ReLU, plain SGD (no momentum / weight decay) | handout "2-layer, 128 hidden"; plain SGD keeps FedAvg = GD equivalence exact |
| D2 | Input to the network: `1 − X` (ink = 1, background = 0) | sparse inputs; for an MLP this is an affine re-parametrisation (same function class), only the optimisation changes. Noise is added to the handout's X *before* inversion, so X′ is exactly the handout's mechanism |
| D3 | Drop the second copy of every exact duplicate **before** the 80/20 split (global dedup, keeps the first occurrence in client order) — 83 images removed | otherwise ≈26 pairs would straddle a client's train/val split and the val set would contain memorised images; global dedup also covers the 2 cross-client pairs |
| D4 | Keep the test set unchanged (3,621); also report accuracy on the 3,603 test images that are not in train | changing the test set would use test data for a data decision; the 18 overlaps are 0.5%, effect bounded by 0.5 pp |
| D5 | Per-client random 80/20 split, `n_val = round(0.2·n_k)`, seeded and fixed across all runs | the split is part of the problem, not of the run; stratification is impossible for classes with 1 sample per client |
| D6 | Number of clients per round m = max(1, floor(C·K + 1e-9)) | floor = "no more than C"; the 1e-9 guards against 0.29·100 = 28.999… |
| D7 | Aggregation weights n_k / Σ_selected n_k (n_k = local train size), asserted to sum to 1 | FedAvg as in McMahan et al.; server knows n_k |
| D8 | Each client's local RNG seeded from (seed, round, client id); results sorted by client id before averaging | Ray and sequential runs become bit-identical |
| D9 | Aggregated metrics = global model evaluated on the union of all 100 clients' train / val splits (sample-weighted) | the handout's "aggregated" metrics; equals the sum of per-client (correct, n) reports |
| D10 | Model selection on aggregated validation accuracy only; `train.py` never loads the test file | test data not used for training or selection |
| D11 | DP: noise drawn **once** per client dataset (train and val split), with its own RNG; no clipping (main) | each release of a noisy copy costs privacy; drawing once means rounds/epochs are post-processing. Clipping is measured as an ablation |
| D12 | Under DP: train/val metrics on the perturbed data (what a client holds); clean val logged as a diagnostic only; test on clean test data | privacy-consistent selection; handout asks for test accuracy on the held-out test data |

## 3. Experiment grid
- lr sweep (C=0.1, E=5, B=32): lr ∈ {0.01, 0.03, 0.1, 0.3}, 2 seeds.
- C × E grid: C ∈ {0.02, 0.05, 0.1}, E ∈ {1, 5, 10, 20}, 3 seeds, fixed number of rounds.
- Final config: 5 seeds, test accuracy mean ± std.
- Ray: 4 clients/round, 1 seed, full curve; sequential twin with the same seed.
- DP: b ∈ {0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0}, 3 seeds; clip ablation; fresh-noise-per-epoch ablation.
- Baselines: majority class, centralized SGD, local-only.

## 4. Validation tests (prediction first, then measure) — see README for commands
1. FedAvg(C=1,E=1,B=full) vs centralized GD, float64 → diff ~1e-15; negative controls (uniform weights, E=2); E=2 deviation scales as lr².
2. Ray vs sequential with same seed → identical parameters; live-actor count per round = 4; unsorted aggregation is not bit-identical.
3. Invariants: lr=0 leaves model unchanged; identical client models → aggregate equals them; weight sums.
4. Laplace statistics: mean, std = √2·b, mean |·| = b, kurtosis 6, KS vs Laplace / vs Gaussian; noise fixed across rounds.
5. b=0 bit-identical to no-noise run; tiny b ≈ b=0.
6. Clipping bias: background → 1 − b/2, ink → +b/2 (closed form); accuracy effect.
7. Label-shuffle control → val ≈ chance; single-client overfit → 100% train.
8. Bounds: majority (6%) < local-only < FedAvg ≤ centralized.
9. IID vs natural non-IID vs pathological (2 classes/client); gap grows with E.
10. C effect: round-to-round fluctuation shrinks with more clients.
11. Duplicate leakage: with duplicates kept, straddling val images get ~100% accuracy.
12. First-10-round trace: weights, local vs global loss, update norms, cosine similarity of client updates.
13. Formal ε per pixel (1/b) vs per image (784/b); empirical re-identification attack vs b; averaging attack for fresh-noise-per-epoch.
| D13 | Weighted average accumulated in float64, then cast to float32 | first version (float32 sums) moved the weights by 4.5e-8 even with lr = 0 (test `invariants` failed); float64 accumulation makes it exact |
