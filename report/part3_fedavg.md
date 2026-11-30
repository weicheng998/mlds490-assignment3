
# Part 1.1 — FedAvg

## Tuning: learning rate, then C and E (questions 3 and 4)

I tuned in two steps, always by aggregated validation accuracy (mean of the last 20 of 1000 rounds):

1. **Learning rate** at $C=0.1$, $E=5$, $B=32$, 2 seeds, lr from 0.01 to 3.
2. **$C\times E$ grid** with that lr: $C\in\{0.02,0.05,0.1\}$ (2, 5, 10 clients per round; the handout allows at most 10%) and $E\in\{1,5,10,20\}$, 3 seeds each, 36 runs.

![**Learning-rate sweep.** Left: val accuracy vs round (band = min–max over 2 seeds). Right: train and val accuracy at the end (mean of the last 20 rounds) vs lr.](../results/figures/p1_lr_sweep.png){width=95%}

The lr curve has the shape I hoped for: too small is slow (lr 0.01: {{lr_sweep|0.01|tail20_val|mean:.3f}}), there is a
broad top (0.1: {{lr_sweep|0.1|tail20_val|mean:.3f}}, **0.3: {{lr_sweep|0.3|tail20_val|mean:.3f}}**, 1.0: {{lr_sweep|1.0|tail20_val|mean:.3f}}),
then it becomes unstable (2.0: {{lr_sweep|2.0|tail20_val|mean:.3f}} with large swings) and breaks down at 3.0
({{lr_sweep|3.0|tail20_val|mean:.3f}}, about chance). Since the best value is inside the range I tried, I think lr = 0.3 is a fair
choice and not an artefact of the grid edge.

![**C × E grid**, mean ± sd over 3 seeds of the last 20 rounds. Left: validation accuracy. Middle: training accuracy. Right: the gap between them.](../results/figures/p1_grid_heatmap.png){width=100%}

![**Learning curves of the grid.** Left: $C=0.1$ and different $E$. Right: $E=5$ and different $C$. Top: validation, bottom: training accuracy (band = min–max over 3 seeds).](../results/figures/p1_grid_curves.png){width=92%}

**What I see in the grid.**

* **More clients per round is better**, for every $E$: at $E=1$ the val accuracy goes {{grid|C=0.02,E=1|val|mean:.3f}} $\rightarrow$ {{grid|C=0.05,E=1|val|mean:.3f}} $\rightarrow$ {{grid|C=0.1,E=1|val|mean:.3f}} for $C$ = 0.02 $\rightarrow$ 0.05 $\rightarrow$ 0.1. The curves with $C=0.02$ are also visibly noisier. I measured this: the standard deviation of the round-to-round change of the val accuracy (last 300 rounds, $E=5$) is {{fluctuation_E5|0.02|mean:.4f}}, {{fluctuation_E5|0.05|mean:.4f}} and {{fluctuation_E5|0.1|mean:.4f}} for $m$ = 2, 5, 10. I had predicted that it shrinks; the simplest model is that it goes like $1/\sqrt{m}$ (the aggregate is an average of $m$ client updates), which would give a ratio of $\sqrt{5}=2.2$ between $m=2$ and $m=10$; I measured {{fluctuation_E5|0.02|mean:.4f}}/{{fluctuation_E5|0.1|mean:.4f}}, i.e. a bit more than predicted. I am not sure where the extra comes from; my guess is that with only 2 clients one unusual writer can move the model a lot.
* **More local epochs make training faster at first but end lower.** $E\geq5$ reaches 75% val accuracy in {{grid|C=0.1,E=5|rounds_to_075|mean:.0f}} rounds ($E=5$) and {{grid|C=0.1,E=20|rounds_to_075|mean:.0f}} rounds ($E=20$), against {{grid|C=0.1,E=1|rounds_to_075|mean:.0f}} for $E=1$ (all $C=0.1$). After 1000 rounds the order is reversed: {{grid|C=0.1,E=1|val|mean:.3f}} ($E=1$), {{grid|C=0.1,E=5|val|mean:.3f}}, {{grid|C=0.1,E=10|val|mean:.3f}}, {{grid|C=0.1,E=20|val|mean:.3f}} ($E=20$). At the same time the *training* accuracy is higher for large $E$ ({{grid|C=0.1,E=20|train|mean:.3f}} vs {{grid|C=0.1,E=1|train|mean:.3f}}), so the gap grows from {{grid|C=0.1,E=1|gap|mean:.3f}} to {{grid|C=0.1,E=20|gap|mean:.3f}}. I think this is mostly overfitting: each round, a client with ~250 images does 20 epochs over them, so the models get very good at the training writers. Client drift (each client moving towards its own optimum) may add to it, and I cannot separate the two with these runs. The centralized model shows the same overfitting (Section 3.4): its val accuracy peaks around epoch {{baselines|central|best_epoch|mean:.0f}} and then falls.
* The seed-to-seed spread is small (most standard deviations are 0.001–0.004), so differences of about 0.01 between cells are, I believe, real, but differences of 0.002–0.003 may be noise with 3 seeds.

**Choice: $C=0.1$, $E=1$, $B=32$, lr = 0.3.** This is the best cell by the pre-set criterion (also by best-round val accuracy: {{grid|C=0.1,E=1|best_val|mean:.3f}}). The choice depends on the budget of 1000 rounds. With only ~200 rounds, $E=5$ would have been better ({{grid|C=0.1,E=5|val_at_200|mean:.3f}} vs {{grid|C=0.1,E=1|val_at_200|mean:.3f}} at round 200), and $E=1$ means more communication for the same accuracy early on. In a real system where communication is expensive I would probably choose $E=5$.

**Two checks of the tuning that I did after the choice** (2 seeds each, chosen config otherwise):

* *Was lr = 0.3 (tuned at E = 5) right for E = 1?* lr 0.1: {{lr_e1|0.1|tail_val|mean:.3f}}; **0.3: {{lr_e1|0.3|tail_val|mean:.3f}}**; 1.0: {{lr_e1|1.0|tail_val|mean:.3f}}. So lr = 1.0 would have been about half a point better on validation. I kept 0.3 because I had fixed the selection protocol beforehand and the difference is small. This is a limitation of tuning in two steps instead of jointly.
* *Batch size* (lr fixed at 0.3): B = 8: {{batch|8|tail_val|mean:.3f}}, 16: {{batch|16|tail_val|mean:.3f}}, **32: {{batch|32|tail_val|mean:.3f}}**, 64: {{batch|64|tail_val|mean:.3f}}, full batch: {{batch|0|tail_val|mean:.3f}}. Full batch is much worse because each client then does only one gradient step per round. B = 16 is about 0.4 points better on val than 32, but took {{batch|16|seconds|mean:.0f}} s instead of {{batch|32|seconds|mean:.0f}} s.

## Results with the chosen hyperparameters (questions 2, 3 and 5)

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

**The test accuracy is {{final|test_acc_best|mean:.1%}} ± {{final|test_acc_best|std:.1%}}** (individual seeds: {{final|test_acc_best|values|0:.4f}}, {{final|test_acc_best|values|1:.4f}}, {{final|test_acc_best|values|2:.4f}}, {{final|test_acc_best|values|3:.4f}}, {{final|test_acc_best|values|4:.4f}}).
It is very close to the validation accuracy, which I take as a sign that the validation-based choices did not
overfit the validation set much. Removing the 18 test images that also appear in training changes the number by
less than 0.001, so the overlap does not matter here.

**Discussion of the curves.** The loss drops fast in the first ~100 rounds, then slowly. The train and val curves
are together until about round 100 and then separate: the train loss keeps falling to {{final|final_train_loss|mean:.2f}} while the val
loss flattens at {{final|final_val_loss|mean:.2f}}. The val loss was still (slowly) decreasing at the end
(lowest at round {{final|min_val_loss_round|mean:.0f}} on average), so with $E=1$ the model had not started to overfit in the sense of a
rising val loss, but most of the later gain is on the training data. The run-to-run spread is small; the bands
are hard to see.

![**Per-class test accuracy** of the chosen model (mean of 5 seeds). Blue: digits, orange: upper case, green: lower case.](../results/figures/p1_per_class.png){width=95%}

Where the errors are: digits {{final|digit_acc:.2f}}, upper case {{final|upper_acc:.2f}}, lower case {{final|lower_acc:.2f}} (mean per-class
accuracy). The worst classes are all lower-case letters ("{{final|worst_classes|0|c}}" {{final|worst_classes|0|acc:.2f}},
"{{final|worst_classes|1|c}}" {{final|worst_classes|1|acc:.2f}}, "{{final|worst_classes|2|c}}" {{final|worst_classes|2|acc:.2f}}, "{{final|worst_classes|3|c}}" {{final|worst_classes|3|acc:.2f}}, "{{final|worst_classes|4|c}}" {{final|worst_classes|4|acc:.2f}}).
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

* **Weights sum to 1** every round (largest deviation $10^{-16}$), and the aggregated update equals the weighted mean of the client updates to {{trace|agg_check:.1e}} (float32 rounding).
* **The global loss decreases every round**: it did in {{trace|loss_decreased_rounds}} of 10 rounds (4.14 $\rightarrow$ {{trace|train_loss_after|9:.2f}}).
* **A client's own loss falls during its local update** — true for {{trace|local_lt_before:.0%}} of the 100 client updates, not 100%. The exceptions are visible as orange points *above* blue ones (e.g. round 3). With lr = 0.3 and a fresh, untrained model, one epoch of 8 steps can overshoot for some clients. I did not predict this, but I think it is harmless: the loss of the averaged model still falls, and these clients are averaged with nine others.
* **Averaging undoes part of each client's progress**: for {{trace|global_after_gt_local:.0%}} of client updates, the client's loss under the new global model is higher than under its own local model (green above orange). This is the cost of averaging over different writers, and it is what makes larger $E$ less useful later.
* **Client updates agree less as training goes on.** The mean pairwise cosine is {{trace|mean_cos|0:.2f}} in round 1 and {{trace|mean_cos|9:.2f}} in round 10. At the start, every client mostly learns the same thing ("which classes are frequent"); later the updates become more specific to each writer. Over the first 10 rounds at $E=5$, the mean cosine is {{trace|mean_cos_iid_E5:.2f}} for the IID partition, {{trace|mean_cos_natural_E5:.2f}} for the natural one and {{trace|mean_cos_pathological_E5:.3f}} for the pathological one. This is the order I would expect from how different the clients' data are (I had not written it down before).
* One surprise: the val accuracy after round 2 ({{trace|val_acc_after|1:.3f}}) is *lower* than after round 1 ({{trace|val_acc_after|0:.3f}}) and equal to the majority-class rate, while the loss still decreased. I think the model went through a phase of predicting mostly the frequent class "O"; by round 10 it is at {{trace|val_acc_after|9:.3f}}.

## Upper and lower bounds

* **Majority class** (always "O"): {{baselines|majority|val_acc:.3f}} val accuracy. A client predicting its own most frequent class: {{baselines|majority|local_majority_val_acc:.3f}}.
* **Local only**: every client trains its own model on its own train split (same network, lr, $B$), no communication; the number of epochs ({{baselines|local_only|best_epoch|0}} for seed 0) is chosen on the clients' own val splits. Accuracy on their own val splits: **{{baselines|local_only|own_val|mean:.3f}}**; on the pooled val set of all users (i.e. how well one user's model reads other people's writing): only {{baselines|local_only|pooled_val|mean:.3f}}.
* **Centralized**: one model trained with the same SGD on the pooled train data (3 seeds). Best val accuracy {{baselines|central|best_val|mean:.3f}} at epoch {{baselines|central|best_epoch|mean:.0f}} on average, then it overfits (train accuracy {{baselines|central|tail_train|mean:.3f}}, val {{baselines|central|tail_val|mean:.3f}} after 200 epochs). Test accuracy of `best.pt`: {{baselines|central|test_best|mean:.4f}} ± {{baselines|central|test_best|std:.4f}}. These runs (and the figure) use the FedAvg lr of 0.3. Later I tuned the centralized lr as well (0.01, 0.03, 0.1, 0.3, 1.0; 3 seeds; rule committed before running): best val accuracy {{late|central|0.01|best_val|mean:.3f}}, {{late|central|0.03|best_val|mean:.3f}}, {{late|central|0.1|best_val|mean:.3f}}, {{late|central|0.3|best_val|mean:.3f}}, {{late|central|1.0|best_val|mean:.3f}}. **lr {{late|central_lr}} is best: val {{late|central_chosen|best_val|mean:.4f}} ± {{late|central_chosen|best_val|std:.4f}}, test {{late|central_chosen|test_best|mean:.4f}} ± {{late|central_chosen|test_best|std:.4f}}.**

![Left: validation accuracy of the bounds and of FedAvg (best round; error bars = sd over seeds). Right: learning curves of the local-only (mean over clients) and centralized baselines.](../results/figures/p1_baselines.png){width=95%}

On validation the order is what I predicted: majority $\ll$ local only < FedAvg ≤ centralized (FedAvg {{final|best_val|mean:.4f}}, tuned centralized {{late|central_chosen|best_val|mean:.4f}}). On the *test* set the tuned centralized model ({{late|central_chosen|test_best|mean:.4f}} ± {{late|central_chosen|test_best|std:.4f}}) and FedAvg ({{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}}) are the same. Before the tuning I had written that centralized would end slightly above FedAvg on test; that was wrong. I was surprised that the gap is so small. My reading is that the non-IID-ness between writers is mild here (Section 3.6), and that the small model is the limit, not the federated training. Collaboration helps a lot:
{{perclient|frac_clients_fedavg_better:.0%}} of the clients get a better accuracy on their own val split from the global model than from their own local model.

![Left: val accuracy of the global FedAvg model on each client's val split vs the client's size (colour = number of classes). Right: the same against the local-only model of that client; dots above the diagonal are clients that gain from federation.](../results/figures/p1_perclient.png){width=92%}

The per-client accuracy of the global model ranges from {{perclient|min:.2f}} to {{perclient|max:.2f}} (median {{perclient|median:.2f}}). It is
correlated with the client's size (r = {{perclient|corr_size:.2f}}). I think part of this is only noise: small clients have small val splits
(the smallest has 23 images), so their accuracy varies more.

## Validation tests for FedAvg

### FedAvg with C = 1, E = 1, full batch is exactly centralized gradient descent

**Reasoning.** With all clients, one local step of full-batch GD from $w$ and weights $n_k/n$,
$w-\eta\sum_k\frac{n_k}{n}\nabla L_k(w)=w-\eta\nabla L(w)$, because the pooled mean loss is
$L=\sum_k\frac{n_k}{n}L_k$. So the two must agree up to rounding in every round. This tests the sampling (all
clients), the client update, the weights and the aggregation together. **Prediction:** about $10^{-15}$ in float64.

**Measured** (`gd_equiv`, float64, lr 0.1, 20 rounds, reference = `torch.optim.SGD` + autograd on the pooled
data): the largest difference over all 20 rounds and all 108,478 parameters is
**{{validation|gd_equiv|max_over_rounds:.1e}}** (a single step changes the weights by up to {{validation|gd_equiv|first_step_max_abs_change:.1e}}).
In float32 the difference after one round is {{validation|gd_equiv|float32_max_abs_diff:.1e}}. A test that always passes proves nothing,
so I also ran two **negative controls** that must fail:

* uniform weights $1/K$ instead of $n_k/n$: difference {{validation|gd_equiv|max_abs_diff_uniform_weights:.1e}} after one round (more than 11 orders of magnitude larger);
* $E=2$ compared with two GD steps: {{validation|gd_equiv|max_abs_diff_E2_vs_2GDsteps:.1e}}.

![Left: FedAvg vs GD per round (float64) and the two controls. Right: deviation of FedAvg with E = 2 from two GD steps vs the learning rate.](../results/figures/val_gd_equiv.png){width=92%}

**A second prediction from the same reasoning.** With $E=2$ each client takes its second step from its *own*
intermediate point, so the difference from 2 global GD steps is $\eta^2\sum_k\frac{n_k}{n}H_k\nabla L_k - \eta^2 H\nabla L$, i.e.
second order in the learning rate. I predicted a slope of 2 on a log-log plot; I measured
**{{validation|gd_equiv|e2_loglog_slope:.2f}}** over lr from 0.003 to 0.3. The slope between neighbouring points is 1.72, 1.73,
1.99 and 2.02 (from small to large lr). So the second-order behaviour is clear, but the slope is below 2 at the *small*
learning rates, where I expected the theory to fit best. I do not know why; I checked that the differences there
(L2 norm about $10^{-6}$ at lr 0.003) are still far above float64 rounding. One possible reason is the ReLU: the Hessian is not smooth,
so the Taylor argument may not hold exactly, but I have not tested this. This deviation is, as I understand it, the
"client drift" of FedAvg in its simplest form.

`subset_gd` repeats the exact check with a random 10% of the clients (lr 0.2): FedAvg equals one GD step on the
union of those 10 clients' data to {{validation|subset_gd|max_abs_diff:.1e}}. So the weights are normalised over the *selected* clients, as they should be.

### Invariants and the sampler

* **lr = 0** for 5 rounds: the weights change by exactly {{validation|invariants|lr0_max_change}}, and the val accuracy is the same number in every round. *This test failed in my first version*: the change was $4.5\times10^{-8}$, because averaging ten identical float32 vectors with weights that sum to 1 in float64 is not exact in float32. After accumulating the average in float64 the change is exactly 0. The old error was harmless, but it would have made "lr = 0 does nothing" untrue, and it is the reason the aggregation is done in float64.
* **Averaging identical client models** returns the same model: difference {{validation|invariants|identical_models_agg_diff}}.
* **Number of clients per round:** `int(C*K)` gives {{validation|invariants|m|0.29|naive_int}} for C = 0.29 and {{validation|invariants|m|0.57|naive_int}} for C = 0.57; mine gives {{validation|invariants|m|0.29|mine}} and {{validation|invariants|m|0.57|mine}}. C = 0.001 gives 1 client, not 0.
* **The sampler is uniform**: over 2,000 simulated rounds with C = 0.1, each client was chosen {{validation|invariants|sampler_counts_min:.0f}}–{{validation|invariants|sampler_counts_max:.0f}} times (expected 200), $\chi^2$ p = {{validation|invariants|sampler_chi2_p:.2f}}, and no client appeared twice in a round.

### Negative and positive controls on real training

* **Shuffled labels** (labels permuted within each client, so images carry no information about labels): val accuracy {{controls|shuffle|tail_val|mean:.3f}} at the end, best {{controls|shuffle|best_val|mean:.3f}}, which is at the majority-class level ({{baselines|majority|val_acc:.3f}}), while the training accuracy creeps up to {{controls|shuffle|tail_train|mean:.3f}} by memorising. This is what I predicted. It suggests the pipeline does not give labels away. It cannot say anything about duplicates, because the labels are shuffled and the duplicates are removed in these runs.
* **Uniform weights** in real training (2 seeds): {{controls|uniformw|tail_val|mean:.4f}} vs {{final|final_val|mean:.4f}} with $n_k$ weights. I would expect only a small effect, because the client sizes are similar (118–393). The exact GD test above is where the weighting matters.
* **Can the optimiser fit?** (`overfit_one_client`) One client alone, its own data only. *My first prediction was wrong*: I expected ~100% training accuracy after 300 epochs, and lr 0.1 gave {{validation|overfit_one_client|epoch300_lr01|0:.3f}}, {{validation|overfit_one_client|epoch300_lr01|1:.3f}}, {{validation|overfit_one_client|epoch300_lr01|2:.3f}} for three clients. After 600 epochs every run is at ≥ {{validation|overfit_one_client|min_final:.3f}} (lr 1.0 reaches 1.000), while the own-val accuracy stays around {{validation|overfit_one_client|val_final_mean:.2f}}. So the model and optimiser can memorise; it is only slower than I thought.

### Duplicate leakage (why I de-duplicated)

`dup_leak` uses the two runs trained *without* de-duplication (`ctl_nodedup`). In that split, {{validation|dup_leak|n_straddling}} val images have an exact copy in the same client's train split (I expected about 26). Accuracy on those images: **{{validation|dup_leak|seed0|acc_straddling:.3f}}** vs {{validation|dup_leak|seed0|acc_other:.3f}} on the other val images (seed 0; seed 1: {{validation|dup_leak|seed1|acc_straddling:.3f}} vs {{validation|dup_leak|seed1|acc_other:.3f}}). **My prediction (about 100%) was wrong:** I see no sign of a leak. But the test is weak. With 25 images, one image is 4 points and the standard error is about 8 points, so I cannot tell 0.80 from the 0.89 that the model reaches on its training images. With $E=1$ the model does not memorise its training data, which I think is why 100% was too high. The effect on the total val accuracy is below 0.01 points. I still remove the duplicates, because a val image that is also a training image is wrong in principle and the effect could be larger for a model that overfits more.

## IID vs natural vs pathological partitions (changing the problem structure)

To see how much the federated structure itself costs, I kept the pooled train and val data **exactly the same**
and only changed who holds which image: *natural* (each writer's own data), *IID* (shuffled and dealt back with
the same client sizes), and *pathological* (sorted by label, cut into 200 shards, 2 shards per client, so ~2
classes per client, as in McMahan et al.). Same hyperparameters, $E\in\{1,5,20\}$, 2 seeds.

![Validation accuracy for the three partitions (band = min–max over 2 seeds).](../results/figures/p1_partition.png){width=100%}

| partition | E = 1 | E = 5 | E = 20 | val at round 50, E = 1 / 5 / 20 |
|---|---|---|---|---|
| IID | {{partition|iid,E=1|val|mean:.3f}} | {{partition|iid,E=5|val|mean:.3f}} | {{partition|iid,E=20|val|mean:.3f}} | {{partition|iid,E=1|val_at_50|mean:.3f}} / {{partition|iid,E=5|val_at_50|mean:.3f}} / {{partition|iid,E=20|val_at_50|mean:.3f}} |
| natural | {{partition|natural,E=1|val|mean:.3f}} | {{partition|natural,E=5|val|mean:.3f}} | {{partition|natural,E=20|val|mean:.3f}} | {{partition|natural,E=1|val_at_50|mean:.3f}} / {{partition|natural,E=5|val_at_50|mean:.3f}} / {{partition|natural,E=20|val_at_50|mean:.3f}} |
| pathological | {{partition|pathological,E=1|val|mean:.3f}} | {{partition|pathological,E=5|val|mean:.3f}} | {{partition|pathological,E=20|val|mean:.3f}} | {{partition|pathological,E=1|val_at_50|mean:.3f}} / {{partition|pathological,E=5|val_at_50|mean:.3f}} / {{partition|pathological,E=20|val_at_50|mean:.3f}} |

**Predictions and outcome.**

1. *IID ≥ natural $\gg$ pathological.* Confirmed. The natural split costs only about one point against IID, but the pathological split costs about 8 points and learns much more slowly and noisily. This supports my reading that the natural non-IID-ness of this data is mild.
2. *The cost of non-IID data grows with E* (more local steps = more drift). **Only partly right.** Early in training (round 50) the IID − natural gap does grow with $E$. After 1000 rounds it is {{partition|iid,E=1|val|mean:.3f}} − {{partition|natural,E=1|val|mean:.3f}} at $E=1$, smaller at $E=5$ and largest at $E=20$, so it is not monotone. And for the pathological split, larger $E$ did *not* hurt at all, which I did not expect. One possible reason: with lr 0.3 and ~127 images per label shard, a client's model may already fit its few classes very well after one epoch, so more epochs change little. I have only 2 seeds per cell, and the differences at the end are about one point, so I would not draw a strong conclusion here.
