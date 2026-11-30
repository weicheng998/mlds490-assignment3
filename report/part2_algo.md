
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
