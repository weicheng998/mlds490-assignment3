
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
| final train / val accuracy | {{ray|final_train:.4f}} / {{ray|final_val:.4f}} |
| best val accuracy (round) | {{ray|best_val:.4f}} (round {{ray|best_round}}) |
| **test accuracy (`best.pt`)** | **{{ray|test_best:.4f}}** (`final.pt`: {{ray|test_final:.4f}}) |
| same configuration, sequential, seeds 0–2: test accuracy (`best.pt`) | {{ray|seq_test|mean:.4f}} ± {{ray|seq_test|std:.4f}} |
| wall-clock time, 1000 rounds | Ray {{ray|seconds:.0f}} s · sequential {{ray|seq_seconds:.0f}} s |

**The test accuracy with Ray is {{ray|test_best:.1%}}.** With 4 instead of 10 clients per round, the test accuracy
after 1000 rounds is about the same as in Part 1.1 ({{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}} over 5 seeds); the sequential
seeds 0–2 of this configuration give {{ray|seq_test|mean:.4f}} ± {{ray|seq_test|std:.4f}}. The validation accuracy is a bit lower ({{ray|best_val:.4f}} vs {{final|best_val|mean:.4f}}),
which matches the grid result that more clients per round help, but only a little at this budget.

## Validation of the Ray implementation

**Same seed, same result, bit for bit.** Because every client's random numbers come from (seed, round, client id),
and results are sorted before averaging, a Ray run must give *exactly* the same model as the sequential run, not
just a similar one. I predicted a difference of exactly 0.

* `ray_equiv` (15 rounds, seed 7): largest weight difference **{{validation|ray_equiv|max_abs_weight_diff}}**, largest val-accuracy difference {{validation|ray_equiv|max_val_acc_diff}}.
* `ray_full_equiv` (the 1000-round run above vs the sequential twin, same machine and GPU model): final-weight difference **{{validation|ray_full_equiv|final_max_abs_diff}}**; of the {{validation|ray_full_equiv|rounds_compared}} logged rounds, {{validation|ray_full_equiv|rows_with_any_difference}} differ in any logged value (losses, accuracies, chosen clients). In the figure, the sequential line lies exactly on the Ray line.
* `order_sensitivity` shows why the sort is needed: aggregating the same 10 client results in reverse order *without* sorting changes the weights by {{validation|order_sensitivity|diff_unsorted_reverse:.1e}} (float32 addition is not associative). After 1000 rounds such tiny differences could grow into visibly different curves, and runs would not be reproducible. With sorting the difference is {{validation|order_sensitivity|diff_sorted}}.

I see the "difference exactly 0" result as stronger evidence than "close curves": it means the actor really runs
the same computation on the same data, with the right client, seed and global weights.

**Actors exist only for the selected clients.** During every round I count the `ClientActor` entries in Ray's
actor table that are ALIVE: it was always {{ray|alive_during|0}} during the round and {{ray|alive_before|0}} at the start of the next
round (all {{ray|rounds_logged}} rounds). Over the run, {{ray|distinct_pids}} different worker processes were used,
i.e. a new process for each of the 4 × {{ray|rounds_logged}} actor instances, so actors are not reused between rounds.

![**Ray actor timeline** of the first rounds (non-standard plot). Each bar is one actor: grey = start-up (new process, CUDA, receiving the client data), blue = local training, orange line = end of the round.](../results/figures/p2_ray_timeline.png){width=98%}

**What parallelism costs here (a result I did not expect to be so strong).** A Ray round took
{{ray|round_seconds|mean:.1f}} ± {{ray|round_seconds|std:.1f}} s, but the local training inside it only {{ray|train_seconds|mean:.2f}} s per actor. The other
{{ray|startup_seconds|mean:.1f}} s per round are actor start-up: Ray starts a new Python process, it imports PyTorch, initialises CUDA and receives
the data. The 4 actors start in parallel, but because they finish starting at slightly different times and the training
itself is so short, the 4 training intervals overlap only partly (on average {{ray|train_overlap_frac|mean:.0%}} of a training interval is shared by all four;
see the timeline). The whole Ray run took {{ray|seconds:.0f}} s vs {{ray|seq_seconds:.0f}} s sequentially. For a model this small, creating actors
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
