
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
