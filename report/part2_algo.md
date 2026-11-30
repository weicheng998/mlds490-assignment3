
# The algorithm and the design decisions

## FedAvg as implemented (`fedl/fedavg.py`)

The server keeps one flat weight vector $w$ for the network 784 $\rightarrow$ 128 $\rightarrow$ 62 (ReLU). In every communication round $t$:

1. **Sampling.** The server draws $m=\max(1,\lfloor C\cdot K+10^{-9}\rfloor)$ of the $K=100$ clients uniformly *without replacement* (numpy `Generator.choice`, seeded with the run seed).
2. **Local update.** Each selected client $k$ starts from $w$ and runs $E$ epochs of plain mini-batch SGD (batch $B$, learning rate $\eta$, no momentum, no weight decay) on its own 80% train split: a new random order every epoch, the last batch may be smaller, mean cross-entropy loss. The client's random numbers come from a seed made from (run seed, round, client id), so they do not depend on which process runs the client.
3. **Aggregation.** The results are **sorted by client id** and averaged with weights $a_k=n_k/\sum_{j\in S_t}n_j$, where $n_k$ is the size of client $k$'s train split (the server knows it). The code asserts $|\sum_k a_k-1|<10^{-12}$ every round; the sum is accumulated in float64 and cast back to float32.
4. **Metrics.** The *global* model is evaluated on the union of all 100 clients' train splits and on the union of their val splits (loss and accuracy). The checkpoint with the best aggregated val accuracy is kept as `best.pt`, the last one as `final.pt`.

**Reproducibility has a limit that I measured.** Runs with the same seed are bit-identical on the same GPU model, but not across GPU models. The same centralized run (lr 0.3, same seeds) on a GTX 1080 and on an RTX 2080 Ti is identical after one epoch and then drifts apart through rounding; the best val accuracy of a seed differed by up to 0.3 points. My runs used both GPU models, so differences of this size between two configurations should not be trusted. The bit-for-bit comparisons in this report (Ray, $b=0$) were made on one GPU model.

Plain SGD (no momentum, no server learning rate) was chosen on purpose: it is the algorithm in McMahan et al. (2017), and it makes the exact equivalence test in Section 3.5 possible.

**A speed detail that needed its own test.** On deepdish the CPU, not the GPU, limits this tiny model: one autograd step took 1.4 ms, and 0.5 ms with hand-written backpropagation for this two-layer network. I use the hand-written version for training and keep the autograd version as a reference. The `manual_grad` test shows that they agree to {{validation|manual_grad|max_abs_diff|torch.float64:.1e}} in float64. The GD-equivalence test in Section 3.5 also compares against an autograd + `torch.optim.SGD` reference that shares no code with my client update.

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
