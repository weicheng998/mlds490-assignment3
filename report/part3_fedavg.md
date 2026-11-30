
# Part 1.1: FedAvg

## Trying different learning rates, C and E (questions 3 and 4)

I tuned in two steps. Each time I looked at the validation accuracy, averaged over the last 20 of 1000 rounds:

1. **Learning rate** at $C=0.1$, $E=5$, $B=32$, 2 seeds, lr from 0.01 to 3.
2. **$C\times E$ grid** with that lr: $C\in\{0.02,0.05,0.1\}$ (2, 5, 10 clients per round; the handout allows at most 10%) and $E\in\{1,5,10,20\}$, 3 seeds each, 36 runs.

![**Learning-rate sweep.** Left: val accuracy vs round (band = min–max over 2 seeds). Right: train and val accuracy at the end (mean of the last 20 rounds) vs lr.](../results/figures/p1_lr_sweep.png){width=95%}

This is the shape I was hoping for. A small lr is slow (0.01: {{lr_sweep|0.01|tail20_val|mean:.3f}}), then there's a wide top (0.1: {{lr_sweep|0.1|tail20_val|mean:.3f}}, **0.3: {{lr_sweep|0.3|tail20_val|mean:.3f}}**, 1.0: {{lr_sweep|1.0|tail20_val|mean:.3f}}). At 2.0 it gets shaky ({{lr_sweep|2.0|tail20_val|mean:.3f}}), and at 3.0 it falls apart ({{lr_sweep|3.0|tail20_val|mean:.3f}}, about chance). The best value is in the middle of what I tried, so I went with 0.3.

![**C × E grid**, mean ± sd over 3 seeds of the last 20 rounds. Left: validation accuracy. Middle: training accuracy. Right: the gap between them.](../results/figures/p1_grid_heatmap.png){width=100%}

![**Learning curves of the grid.** Left: $C=0.1$ and different $E$. Right: $E=5$ and different $C$. Top: validation, bottom: training accuracy (band = min–max over 3 seeds).](../results/figures/p1_grid_curves.png){width=92%}

What I see here:

* **More clients per round helps**, for every $E$. At $E=1$ the val accuracy goes {{grid|C=0.02,E=1|val|mean:.3f}} $\rightarrow$ {{grid|C=0.05,E=1|val|mean:.3f}} $\rightarrow$ {{grid|C=0.1,E=1|val|mean:.3f}} for $C$ = 0.02 $\rightarrow$ 0.05 $\rightarrow$ 0.1. The $C=0.02$ curves are also more jumpy. To put a number on it, I took the standard deviation of the change in val accuracy from one round to the next (last 300 rounds, $E=5$): {{fluctuation_E5|0.02|mean:.4f}}, {{fluctuation_E5|0.05|mean:.4f}} and {{fluctuation_E5|0.1|mean:.4f}} for $m$ = 2, 5, 10. I expected it to shrink with $m$. If it went like $1/\sqrt{m}$, the ratio between $m=2$ and $m=10$ would be $\sqrt{5}=2.2$; I got {{fluctuation_E5|0.02|mean:.4f}}/{{fluctuation_E5|0.1|mean:.4f}}, which is a bit more. I'm not sure why. Maybe with 2 clients one unusual writer can pull the model a lot.
* **More local epochs start faster but end lower.** With $C=0.1$, it takes {{grid|C=0.1,E=5|rounds_to_075|mean:.0f}} rounds to reach 75% val accuracy with $E=5$ and {{grid|C=0.1,E=20|rounds_to_075|mean:.0f}} with $E=20$, but {{grid|C=0.1,E=1|rounds_to_075|mean:.0f}} with $E=1$. After 1000 rounds it's the other way around: {{grid|C=0.1,E=1|val|mean:.3f}} ($E=1$), {{grid|C=0.1,E=5|val|mean:.3f}}, {{grid|C=0.1,E=10|val|mean:.3f}}, {{grid|C=0.1,E=20|val|mean:.3f}} ($E=20$). The *training* accuracy is higher for large $E$ ({{grid|C=0.1,E=20|train|mean:.3f}} vs {{grid|C=0.1,E=1|train|mean:.3f}}), so the gap grows from {{grid|C=0.1,E=1|gap|mean:.3f}} to {{grid|C=0.1,E=20|gap|mean:.3f}}. To me this looks like overfitting: a client goes over its ~250 images 20 times per round. Client drift could also play a part, and I can't tell the two apart with these runs. The centralized model overfits in a similar way (Section 3.4): its val accuracy peaks around epoch {{baselines|central|best_epoch|mean:.0f}} and then drops.
* Different seeds give similar results (most standard deviations are 0.001–0.004). So I believe differences of about 0.01, but 0.002–0.003 could just be noise with 3 seeds.

**I picked $C=0.1$, $E=1$, $B=32$, lr = 0.3.** It had the best score by the rule I set before (and also the best single round: {{grid|C=0.1,E=1|best_val|mean:.3f}}). This depends on having 1000 rounds. With only ~200 rounds, $E=5$ would win ({{grid|C=0.1,E=5|val_at_200|mean:.3f}} vs {{grid|C=0.1,E=1|val_at_200|mean:.3f}} at round 200). If communication were expensive, I'd probably pick $E=5$.

After picking, I checked two more things (2 seeds each):

* *Was lr = 0.3 (tuned at E = 5) right for E = 1?* lr 0.1: {{lr_e1|0.1|tail_val|mean:.3f}}; **0.3: {{lr_e1|0.3|tail_val|mean:.3f}}**; 1.0: {{lr_e1|1.0|tail_val|mean:.3f}}. So lr = 1.0 would have been about half a point better on validation. I kept 0.3 because I had fixed the rule before and the difference is small. It would have been better to tune lr and $E$ together.
* *Batch size* (lr fixed at 0.3): B = 8: {{batch|8|tail_val|mean:.3f}}, 16: {{batch|16|tail_val|mean:.3f}}, **32: {{batch|32|tail_val|mean:.3f}}**, 64: {{batch|64|tail_val|mean:.3f}}, full batch: {{batch|0|tail_val|mean:.3f}}. Full batch is much worse, because then each client takes only one step per round. B = 16 is about 0.4 points better on val than 32, but took {{batch|16|seconds|mean:.0f}} s instead of {{batch|32|seconds|mean:.0f}} s.

## Results with the settings I picked (questions 2, 3 and 5)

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

**The test accuracy is {{final|test_acc_best|mean:.1%}} ± {{final|test_acc_best|std:.1%}}** (the five seeds: {{final|test_acc_best|values|0:.4f}}, {{final|test_acc_best|values|1:.4f}}, {{final|test_acc_best|values|2:.4f}}, {{final|test_acc_best|values|3:.4f}}, {{final|test_acc_best|values|4:.4f}}). It's very close to the validation accuracy, so I don't think my tuning overfit the validation set much. Leaving out the 18 test images that also appear in training changes it by less than 0.001.

About the curves: the loss drops fast in the first ~100 rounds and slowly after that. Train and val stay together until about round 100. Then the train loss keeps going down to {{final|final_train_loss|mean:.2f}}, while the val loss levels off at {{final|final_val_loss|mean:.2f}}. The val loss was still going down a little near the end (lowest at round {{final|min_val_loss_round|mean:.0f}} on average), so it hadn't started to rise, but most of the later progress is only on the training data. The five seeds are so close that the bands are hard to see.

![**Per-class test accuracy** of the chosen model (mean of 5 seeds). Blue: digits, orange: upper case, green: lower case.](../results/figures/p1_per_class.png){width=95%}

Where does it go wrong? Digits get {{final|digit_acc:.2f}}, upper case {{final|upper_acc:.2f}}, and lower case only {{final|lower_acc:.2f}} (mean per-class accuracy). The worst ones are all lower case ("{{final|worst_classes|0|c}}" {{final|worst_classes|0|acc:.2f}}, "{{final|worst_classes|1|c}}" {{final|worst_classes|1|acc:.2f}}, "{{final|worst_classes|2|c}}" {{final|worst_classes|2|acc:.2f}}, "{{final|worst_classes|3|c}}" {{final|worst_classes|3|acc:.2f}}, "{{final|worst_classes|4|c}}" {{final|worst_classes|4|acc:.2f}}). Some look just like their upper-case version ("o" 0.15 vs "O" 0.92, "z" 0.24 vs "Z" 0.53, "v" 0.17 vs "V" 0.51), so my guess is that the model goes for the more common one. I doubt any model could get all of these right. Each lower-case class has only a few dozen test images, so these numbers are noisy.

## Watching the first 10 rounds

To see what really happens inside, I saved everything about the first 10 rounds of seed 0: which clients were picked, their weights, their loss before and after training, and how big and how similar their updates were.

![**First 10 rounds (seed 0).** Top left: for every selected client, its training loss under the global model at the start of the round (blue), after its own local epoch (orange) and under the new global model (green); black = global loss on all train data. Top right: size of the client updates and of the global update, and mean cosine between client updates. Bottom: cosine similarity matrices between the 10 client updates in rounds 1, 2, 5, 10.](../results/figures/p1_trace10.png){width=100%}

What I saw:

* **The weights sum to 1** every round (off by at most $10^{-16}$), and the new global model matches the weighted average of the clients to {{trace|agg_check:.1e}}, which is float32 rounding.
* **The global loss goes down every round**, in {{trace|loss_decreased_rounds}} of 10 rounds (4.14 $\rightarrow$ {{trace|train_loss_after|9:.2f}}).
* **A client's own loss usually goes down when it trains**, but only for {{trace|local_lt_before:.0%}} of the 100 client updates. The others are the orange points *above* the blue ones (e.g. round 3). I didn't expect that. I think with lr = 0.3 and an untrained model, 8 steps can overshoot. It seems harmless, because each client is averaged with nine others and the global loss still goes down.
* **Averaging takes back part of the progress.** For {{trace|global_after_gt_local:.0%}} of the updates, the client's loss is higher under the new global model than under its own local model (green above orange). I think this is the price of averaging different writers, and maybe why a large $E$ helps less later.
* **Clients agree less over time.** The average cosine between two client updates is {{trace|mean_cos|0:.2f}} in round 1 and {{trace|mean_cos|9:.2f}} in round 10. At first I think everyone learns the same thing (which classes are common), and later it gets more personal. Over the first 10 rounds at $E=5$ the cosine is {{trace|mean_cos_iid_E5:.2f}} for IID data, {{trace|mean_cos_natural_E5:.2f}} for the real users and {{trace|mean_cos_pathological_E5:.3f}} for the extreme split. That order makes sense to me, though I hadn't written it down before.
* One surprise: the val accuracy after round 2 ({{trace|val_acc_after|1:.3f}}) is *lower* than after round 1 ({{trace|val_acc_after|0:.3f}}), and it equals the majority-class rate, even though the loss went down. Maybe the model was mostly guessing "O" for a moment. By round 10 it's at {{trace|val_acc_after|9:.3f}}.

## Comparing with simple baselines

* **Majority class** (always "O"): {{baselines|majority|val_acc:.3f}} val accuracy. A client predicting its own most frequent class: {{baselines|majority|local_majority_val_acc:.3f}}.
* **Local only**: every client trains its own model on its own train split (same network, lr, $B$), no communication; the number of epochs ({{baselines|local_only|best_epoch|0}} for seed 0) is chosen on the clients' own val splits. Accuracy on their own val splits: **{{baselines|local_only|own_val|mean:.3f}}**; on everybody's val data (so, reading other people's writing): only {{baselines|local_only|pooled_val|mean:.3f}}.
* **Centralized**: one model trained with the same SGD on the pooled train data (3 seeds). Best val accuracy {{baselines|central|best_val|mean:.3f}} at epoch {{baselines|central|best_epoch|mean:.0f}} on average, then it overfits (train accuracy {{baselines|central|tail_train|mean:.3f}}, val {{baselines|central|tail_val|mean:.3f}} after 200 epochs). Test accuracy of `best.pt`: {{baselines|central|test_best|mean:.4f}} ± {{baselines|central|test_best|std:.4f}}. These runs (and the figure) use the FedAvg lr of 0.3. Later I tuned the centralized lr as well (0.01, 0.03, 0.1, 0.3, 1.0; 3 seeds; I wrote down the rule first): best val accuracy {{late|central|0.01|best_val|mean:.3f}}, {{late|central|0.03|best_val|mean:.3f}}, {{late|central|0.1|best_val|mean:.3f}}, {{late|central|0.3|best_val|mean:.3f}}, {{late|central|1.0|best_val|mean:.3f}}. **lr {{late|central_lr}} is best: val {{late|central_chosen|best_val|mean:.4f}} ± {{late|central_chosen|best_val|std:.4f}}, test {{late|central_chosen|test_best|mean:.4f}} ± {{late|central_chosen|test_best|std:.4f}}.**

![Left: validation accuracy of the bounds and of FedAvg (best round; error bars = sd over seeds). Right: learning curves of the local-only (mean over clients) and centralized baselines.](../results/figures/p1_baselines.png){width=95%}

On validation I got the order I expected: majority $\ll$ local only < FedAvg ≤ centralized (FedAvg {{final|best_val|mean:.4f}}, tuned centralized {{late|central_chosen|best_val|mean:.4f}}). On the *test* set, the tuned centralized model ({{late|central_chosen|test_best|mean:.4f}} ± {{late|central_chosen|test_best|std:.4f}}) and FedAvg ({{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}}) are the same. I had predicted centralized would be slightly better, so I was wrong there. I was surprised the gap is so small. Maybe the users are not that different from each other (Section 3.6), and the small network is what holds it back. Working together pays off for most users, though: {{perclient|frac_clients_fedavg_better:.0%}} of them get a better accuracy from the global model than from their own.

![Left: val accuracy of the global FedAvg model on each client's val split vs the client's size (colour = number of classes). Right: the same against the local-only model of that client; dots above the diagonal are clients that gain from federation.](../results/figures/p1_perclient.png){width=92%}

The global model's accuracy on single clients goes from {{perclient|min:.2f}} to {{perclient|max:.2f}} (median {{perclient|median:.2f}}). Bigger clients tend to do better (r = {{perclient|corr_size:.2f}}). Part of that is probably noise, since the smallest client has only 23 val images.

## How I checked FedAvg (validation tests)

### Does FedAvg turn into plain gradient descent when it should?

If every client takes part ($C=1$) and takes one full-batch step ($E=1$), FedAvg should be the same as normal gradient descent on all the data, because
$w-\eta\sum_k\frac{n_k}{n}\nabla L_k(w)=w-\eta\nabla L(w)$ when $L=\sum_k\frac{n_k}{n}L_k$. So the two should match up to rounding in every round. I like this test because it checks the client training, the weights and the averaging all at once. I expected a difference of about $10^{-15}$ in float64.

I ran 20 rounds in float64 with lr 0.1 (`gd_equiv`) and compared with `torch.optim.SGD` on the pooled data. The biggest difference over all rounds and all 108,478 parameters is **{{validation|gd_equiv|max_over_rounds:.1e}}** (for scale, one step changes a weight by up to {{validation|gd_equiv|first_step_max_abs_change:.1e}}). In float32 it's {{validation|gd_equiv|float32_max_abs_diff:.1e}} after one round. A test that can't fail isn't worth much, so I also tried two things that *should* break it:

* uniform weights $1/K$ instead of $n_k/n$: difference {{validation|gd_equiv|max_abs_diff_uniform_weights:.1e}} after one round (more than 11 orders of magnitude larger);
* $E=2$ compared with two GD steps: {{validation|gd_equiv|max_abs_diff_E2_vs_2GDsteps:.1e}}.

![Left: FedAvg vs GD per round (float64) and the two controls. Right: deviation of FedAvg with E = 2 from two GD steps vs the learning rate.](../results/figures/val_gd_equiv.png){width=92%}

I also used this to check something else. With $E=2$, each client takes its second step from its *own* point, so the difference from two normal GD steps is $\eta^2\sum_k\frac{n_k}{n}H_k\nabla L_k - \eta^2 H\nabla L$, which grows with the square of the lr. So I expected a slope of 2 on a log-log plot, and I got
**{{validation|gd_equiv|e2_loglog_slope:.2f}}** over lr from 0.003 to 0.3. The slope between neighbouring points is 1.72, 1.73,
1.99 and 2.02 (from small to large lr). It is close to 2, but too low at the *small*
learning rates, where I thought the theory should fit best. I don't know why. The differences there
(L2 norm about $10^{-6}$ at lr 0.003) are far too big to be rounding. Maybe it's the kinks in the ReLU, but I haven't tested that. As I understand it, this difference is "client drift" in its simplest form.

I did the same with a random 10% of the clients (`subset_gd`, lr 0.2). FedAvg matches one GD step on those 10 clients' data to {{validation|subset_gd|max_abs_diff:.1e}}, so the weights are normalised over the *selected* clients, as they should be.

### Some smaller checks

* **lr = 0 should do nothing.** After 5 rounds the weights change by exactly {{validation|invariants|lr0_max_change}} and the val accuracy stays the same. *This failed the first time!* The weights moved by $4.5\times10^{-8}$, because averaging ten identical float32 vectors isn't exact. It was harmless, but I switched the averaging to float64 and now it's exactly 0.
* **Averaging identical models** gives the same model back: difference {{validation|invariants|identical_models_agg_diff}}.
* **Number of clients per round:** `int(C*K)` gives {{validation|invariants|m|0.29|naive_int}} for C = 0.29 and {{validation|invariants|m|0.57|naive_int}} for C = 0.57; mine gives {{validation|invariants|m|0.29|mine}} and {{validation|invariants|m|0.57|mine}}. C = 0.001 gives 1 client, not 0.
* **Every client gets picked equally often.** Over 2,000 fake rounds with C = 0.1, each client was picked {{validation|invariants|sampler_counts_min:.0f}}–{{validation|invariants|sampler_counts_max:.0f}} times (200 expected), $\chi^2$ p = {{validation|invariants|sampler_chi2_p:.2f}}, and nobody was picked twice in the same round.

### Checks with real training runs

* **Shuffled labels.** If I shuffle the labels within each client, there is nothing to learn. Val accuracy ends at {{controls|shuffle|tail_val|mean:.3f}} (best {{controls|shuffle|best_val|mean:.3f}}), about the majority-class level ({{baselines|majority|val_acc:.3f}}), while training accuracy creeps up to {{controls|shuffle|tail_train|mean:.3f}} from memorising. That's what I expected, so it seems the pipeline doesn't give the labels away. It says nothing about the duplicates, since they're removed in these runs.
* **Equal weights instead of $n_k$** (2 seeds): {{controls|uniformw|tail_val|mean:.4f}} vs {{batch|32|tail_val|mean:.4f}} with $n_k$ (same two seeds, last 20 rounds). Almost no difference, which makes sense because the clients have similar sizes (118–393). The weights only show up in the exact test above.
* **Can it memorise one client?** (`overfit_one_client`) I expected ~100% training accuracy after 300 epochs on one client's data. *That was wrong*: with lr 0.1 I got {{validation|overfit_one_client|epoch300_lr01|0:.3f}}, {{validation|overfit_one_client|epoch300_lr01|1:.3f}}, {{validation|overfit_one_client|epoch300_lr01|2:.3f}} for three clients. After 600 epochs every run is at ≥ {{validation|overfit_one_client|min_final:.3f}} (1.000 with lr 1.0), and the client's own val accuracy stays around {{validation|overfit_one_client|val_final_mean:.2f}}. So it can memorise, it's just slower than I thought.

### Do the duplicates matter?

To see if removing duplicates was worth it, I trained two runs *without* removing them (`dup_leak`). Then {{validation|dup_leak|n_straddling}} val images have an exact copy in the same client's training data (I expected about 26). The accuracy on those is **{{validation|dup_leak|seed0|acc_straddling:.3f}}** vs {{validation|dup_leak|seed0|acc_other:.3f}} on the other val images (seed 0; seed 1: {{validation|dup_leak|seed1|acc_straddling:.3f}} vs {{validation|dup_leak|seed1|acc_other:.3f}}). I had predicted about 100%, so **I was wrong**. But the test is weak: with 25 images, one image is worth 4 points and the standard error is about 8 points. I can't tell 0.80 from the 0.89 the model gets on its training images. With $E=1$ the model doesn't really memorise its training data, which is probably why my guess was too high. The effect on the total val accuracy is below 0.01 points. I still remove them, because a val image shouldn't also be a training image.

## What if the data were split between clients differently?

How much does it cost that the data is spread over different writers? To find out, I kept all train and val images **exactly the same** and only changed who holds which one: *natural* (each writer's own data), *IID* (shuffled and dealt back out), and *pathological* (sorted by label so that each client gets 2 chunks, about 2 classes, like in McMahan et al.). I tried $E\in\{1,5,20\}$ with 2 seeds.

![Validation accuracy for the three partitions (band = min–max over 2 seeds).](../results/figures/p1_partition.png){width=100%}

| partition | E = 1 | E = 5 | E = 20 | val at round 50, E = 1 / 5 / 20 |
|---|---|---|---|---|
| IID | {{partition|iid,E=1|val|mean:.3f}} | {{partition|iid,E=5|val|mean:.3f}} | {{partition|iid,E=20|val|mean:.3f}} | {{partition|iid,E=1|val_at_50|mean:.3f}} / {{partition|iid,E=5|val_at_50|mean:.3f}} / {{partition|iid,E=20|val_at_50|mean:.3f}} |
| natural | {{partition|natural,E=1|val|mean:.3f}} | {{partition|natural,E=5|val|mean:.3f}} | {{partition|natural,E=20|val|mean:.3f}} | {{partition|natural,E=1|val_at_50|mean:.3f}} / {{partition|natural,E=5|val_at_50|mean:.3f}} / {{partition|natural,E=20|val_at_50|mean:.3f}} |
| pathological | {{partition|pathological,E=1|val|mean:.3f}} | {{partition|pathological,E=5|val|mean:.3f}} | {{partition|pathological,E=20|val|mean:.3f}} | {{partition|pathological,E=1|val_at_50|mean:.3f}} / {{partition|pathological,E=5|val_at_50|mean:.3f}} / {{partition|pathological,E=20|val_at_50|mean:.3f}} |

Compared with what I predicted:

1. *IID ≥ natural $\gg$ pathological.* Yes. The real users cost only about one point compared with IID. The extreme split costs about 8 points and is slower and more jumpy. So I think the real users aren't that different from each other.
2. *A larger E makes non-IID data worse.* **Only partly.** Early on (round 50) the gap does grow with $E$. After 1000 rounds it's {{partition|iid,E=1|val|mean:.3f}} − {{partition|natural,E=1|val|mean:.3f}} at $E=1$, smaller at $E=5$ and largest at $E=20$, so there's no steady trend. For the extreme split, a larger $E$ didn't hurt at all, which surprised me. Maybe with lr 0.3 and ~127 images per chunk, a client already knows its few classes after one epoch. I only have 2 seeds and the final differences are about one point, so I wouldn't conclude much from this.
