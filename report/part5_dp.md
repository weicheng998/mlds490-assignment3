
# Part 2: Differential privacy

## What I did, and three choices I had to make

Every client adds noise to its own images before training: $X'=X+\varepsilon$, where each of the 784 entries of $\varepsilon$ comes from Laplace(0, $b$). $X$ is the image as given (background 1.0). The network flips it to $1-X'$ afterwards, so the noise is exactly the handout's. Everything else is as in Part 1.1 ($C=0.1$, $E=1$, $B=32$, 1000 rounds).

**Choice 1: add the noise once, not every epoch.** Each client draws its noise one time, for its train and val data, and from then on it only has $X'$. As I understand it, the privacy promise is about *one* release of $X'$, and anything computed from $X'$ later is free. With new noise every epoch, each epoch would be another look at the same image, and the privacy cost adds up. A client trains about 100 epochs here ($C=0.1$, 1000 rounds), so ε would be about 100 times larger. Section 5.5 tries this with an attack.

**Choice 2: don't clip $X'$ to [0, 1].** The background is exactly 1.0, so clipping throws away all the positive noise there. A background pixel becomes $\min(1+\varepsilon,1)$, which is $1-b/2$ on average, and an ink pixel at 0 becomes $+b/2$ (for small $b$; the exact formula is in Section 5.5). So clipping takes away about $b$ of the contrast, while without it $\mathbb{E}[X']=X$. Clipping doesn't change the privacy, since it happens after the noise. Flipping the image first doesn't help either, the same thing just happens at 0. In my experiments clipping sometimes helps and sometimes hurts (Section 5.5), so I mostly kept "no clipping" because the handout says $X'=X+\varepsilon$.

**Choice 3: tune the learning rate for every $b$, on the noisy validation data.** Noisy inputs are much larger (std $\sqrt2\,b$ per pixel), so I expected the best lr to change with $b$. A private client only has noisy val data, so I picked the lr by the *noisy* val accuracy (seed 0, lr from 0.003 to 2, 77 runs) and then ran 3 seeds. Just to understand what's going on, I also logged the accuracy on the clean images, which a real client wouldn't share. This turned out to be the most interesting part (Section 5.4).

**What I call what.** Training and validation accuracy are measured on the *noisy* train and val data. Test accuracy is on the clean test set. I also report it on a noisy copy of the test set.

## How private is this on paper? (edge case)

The Laplace mechanism is $\varepsilon_{\text{DP}}$-DP with $\varepsilon_{\text{DP}}=\Delta/b$, where $\Delta$ is how much the data can change (the L1 sensitivity). So it all depends on what I want to protect:

| unit of privacy | sensitivity $\Delta$ | $\varepsilon_{\text{DP}}$ | $b=0.1$ | $b=1$ |
|---|---|---|---|---|
| one pixel value (changes by at most 1) | 1 | $1/b$ | {{eps|3|eps_pixel:.0f}} | {{eps|8|eps_pixel:.0f}} |
| one whole image (all 784 pixels may change) | 784 | $784/b$ | {{eps|3|eps_image:,.0f}} | {{eps|8|eps_image:,.0f}} |
| one user (~318 images) | ~318 · 784 | ~250,000/$b$ | ~2.5 million | ~250,000 |

For a single pixel, $b$ around 1 is a reasonable promise. But I'd want to protect a whole image, and there ε is 784 even at $b=1$ and in the thousands at $b=0.1$. As far as I understand, an ε that large says almost nothing. Also, only the images get noise; the labels aren't protected at all. That's why I also tried an attack.

## Results (questions 1, 2, 3)

![**Noisy images.** Three training images of one user at increasing $b$. Rows 1, 3, 5: $X'$ without clipping (shown on [−1, 2]); rows 2, 4, 6: the same $X'$ clipped to [0, 1].](../results/figures/p3_noisy_images.png){width=72%}

![**Aggregated training (left) and validation (right) accuracy vs communication round** for several noise scales, both on the perturbed data the clients hold. 3 seeds (band = min–max). The lr is the one chosen for each $b$.](../results/figures/p3_dp_curves.png){width=100%}

![**Question 2: final training accuracy and test accuracy vs noise scale $b$** (left, solid lines; mean ± sd over 3 seeds). The dashed line uses the learning rate that the *clean* val split would have chosen (an oracle that a private client does not have). Right: diagnostics of the same runs. Top axis: per-pixel ε = 1/b.](../results/figures/p3_dp_acc_vs_b.png){width=100%}

| $b$ | lr | final train acc (perturbed) | train acc on clean images | val acc (perturbed) | **test acc (clean)** | test acc, oracle lr | test acc on perturbed test |
|---|---|---|---|---|---|---|---|
| 0 | {{dp|0|lr}} | {{dp|0|final_train|mean:.3f}} | {{dp|0|final_train_clean|mean:.3f}} | {{dp|0|final_val|mean:.3f}} | **{{dp|0|test_final|mean:.3f}}** ± {{dp|0|test_final|std:.3f}} | same | {{dp|0|test_noisy_final|mean:.3f}} |
| 0.01 | {{dp|0.01|lr}} | {{dp|0.01|final_train|mean:.3f}} | {{dp|0.01|final_train_clean|mean:.3f}} | {{dp|0.01|final_val|mean:.3f}} | **{{dp|0.01|test_final|mean:.3f}}** ± {{dp|0.01|test_final|std:.3f}} | same | {{dp|0.01|test_noisy_final|mean:.3f}} |
| 0.03 | {{dp|0.03|lr}} | {{dp|0.03|final_train|mean:.3f}} | {{dp|0.03|final_train_clean|mean:.3f}} | {{dp|0.03|final_val|mean:.3f}} | **{{dp|0.03|test_final|mean:.3f}}** ± {{dp|0.03|test_final|std:.3f}} | same | {{dp|0.03|test_noisy_final|mean:.3f}} |
| 0.05 | {{dp|0.05|lr}} | {{dp|0.05|final_train|mean:.3f}} | {{dp|0.05|final_train_clean|mean:.3f}} | {{dp|0.05|final_val|mean:.3f}} | **{{dp|0.05|test_final|mean:.3f}}** ± {{dp|0.05|test_final|std:.3f}} | same | {{dp|0.05|test_noisy_final|mean:.3f}} |
| **0.1** | {{dp|0.1|lr}} | {{dp|0.1|final_train|mean:.3f}} | {{dp|0.1|final_train_clean|mean:.3f}} | {{dp|0.1|final_val|mean:.3f}} | **{{dp|0.1|test_final|mean:.3f}}** ± {{dp|0.1|test_final|std:.3f}} | same | {{dp|0.1|test_noisy_final|mean:.3f}} |
| 0.2 | {{dp|0.2|lr}} | {{dp|0.2|final_train|mean:.3f}} | {{dp|0.2|final_train_clean|mean:.3f}} | {{dp|0.2|final_val|mean:.3f}} | **{{dp|0.2|test_final|mean:.3f}}** ± {{dp|0.2|test_final|std:.3f}} | {{dp_best|0.2|test_final|mean:.3f}} | {{dp|0.2|test_noisy_final|mean:.3f}} |
| 0.3 | {{dp|0.3|lr}} | {{dp|0.3|final_train|mean:.3f}} | {{dp|0.3|final_train_clean|mean:.3f}} | {{dp|0.3|final_val|mean:.3f}} | **{{dp|0.3|test_final|mean:.3f}}** ± {{dp|0.3|test_final|std:.3f}} | {{dp_best|0.3|test_final|mean:.3f}} | {{dp|0.3|test_noisy_final|mean:.3f}} |
| 0.5 | {{dp|0.5|lr}} | {{dp|0.5|final_train|mean:.3f}} | {{dp|0.5|final_train_clean|mean:.3f}} | {{dp|0.5|final_val|mean:.3f}} | **{{dp|0.5|test_final|mean:.3f}}** ± {{dp|0.5|test_final|std:.3f}} | {{dp_best|0.5|test_final|mean:.3f}} | {{dp|0.5|test_noisy_final|mean:.3f}} |
| 0.75 | {{dp|0.75|lr}} | {{dp|0.75|final_train|mean:.3f}} | {{dp|0.75|final_train_clean|mean:.3f}} | {{dp|0.75|final_val|mean:.3f}} | **{{dp|0.75|test_final|mean:.3f}}** ± {{dp|0.75|test_final|std:.3f}} | same | {{dp|0.75|test_noisy_final|mean:.3f}} |
| 1.0 | {{dp|1.0|lr}} | {{dp|1.0|final_train|mean:.3f}} | {{dp|1.0|final_train_clean|mean:.3f}} | {{dp|1.0|final_val|mean:.3f}} | **{{dp|1.0|test_final|mean:.3f}}** ± {{dp|1.0|test_final|std:.3f}} | same | {{dp|1.0|test_noisy_final|mean:.3f}} |
| 1.5 | {{dp|1.5|lr}} | {{dp|1.5|final_train|mean:.3f}} | {{dp|1.5|final_train_clean|mean:.3f}} | {{dp|1.5|final_val|mean:.3f}} | **{{dp|1.5|test_final|mean:.3f}}** ± {{dp|1.5|test_final|std:.3f}} | {{dp_best|1.5|test_final|mean:.3f}} | {{dp|1.5|test_noisy_final|mean:.3f}} |
| 2.0 | {{dp|2.0|lr}} | {{dp|2.0|final_train|mean:.3f}} | {{dp|2.0|final_train_clean|mean:.3f}} | {{dp|2.0|final_val|mean:.3f}} | **{{dp|2.0|test_final|mean:.3f}}** ± {{dp|2.0|test_final|std:.3f}} | same | {{dp|2.0|test_noisy_final|mean:.3f}} |

All numbers are of `final.pt` after 1000 rounds, mean over 3 seeds. "same" = the oracle would choose the same lr.

**Question 1.** With the noise scale I picked, **$b=0.1$** (I explain why below), the training accuracy on the noisy data reaches {{dp|0.1|final_train|mean:.3f}} and the validation accuracy on the noisy data {{dp|0.1|final_val|mean:.3f}} (curves above). **The test accuracy is {{dp|0.1|test_final|mean:.3f}} ± {{dp|0.1|test_final|std:.3f}}** (3 seeds), compared with {{dp|0|test_final|mean:.3f}} without noise.

**Question 3: what does the noise do?** I see three ranges.

1. **$b\leq0.05$: hardly any cost.** Test accuracy stays at {{dp|0.05|test_final|mean:.3f}}–{{dp|0.01|test_final|mean:.3f}} (no noise: {{dp|0|test_final|mean:.3f}}). The noise is small (std {{validation|laplace|b|0.05|std:.3f}} at $b=0.05$) compared with the difference of 1 between ink and background. One thing to watch: the table uses lr 0.3 for $b=0$ but lr 1.0 for these $b$. So I later tuned $b=0$ the same way. It also picks lr {{late|b0|lr}}, with test accuracy {{late|b0|test_final|mean:.3f}} ± {{late|b0|test_final|std:.3f}} (3 seeds), so I can't measure any cost here. With lr fixed at 0.3 (seed 0 only) there is a small loss: {{dp_fixedlr|0.01|test_final:.3f}}, {{dp_fixedlr|0.03|test_final:.3f}}, {{dp_fixedlr|0.05|test_final:.3f}} and {{dp_fixedlr|0.1|test_final:.3f}} for $b$ = 0.01, 0.03, 0.05, 0.1. The higher lr also explains part of the higher training accuracy.
2. **$0.1\leq b\leq0.2$: test accuracy drops, but training accuracy goes *up* to 1.000.** That confused me at first. I think the model memorises the noise: with noise on 784 pixels every image is unique and easy to tell apart. On the *clean* versions of the same training images the accuracy drops ({{dp|0.1|final_train_clean|mean:.3f}} at $b=0.1$, {{dp|0.2|final_train_clean|mean:.3f}} at $b=0.2$). So here the training accuracy mostly shows how well the noise is memorised, and the big gap to the test accuracy looks like overfitting and not like a bug.
3. **$b\geq0.3$: it falls apart.** Test accuracy goes down to {{dp|1.0|test_final|mean:.3f}} at $b=1$ and {{dp|2.0|test_final|mean:.3f}} at $b=2$. That's still well above always guessing the majority class (0.056), so there is some signal left even in very noisy images. The sudden drop of the *training* curve between $b=0.2$ and $0.3$ ({{dp|0.2|final_train|mean:.3f}} $\rightarrow$ {{dp|0.3|final_train|mean:.3f}}) comes mostly from the lr changing from {{dp|0.2|lr}} to {{dp|0.3|lr}} (next section), not just from the noise. You can't see that in the plot.

Two more things I noticed. First, the model does better on clean test images than on noisy ones (at $b=0.1$: {{dp|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_noisy_final|mean:.3f}}). I think that makes sense, because a clean image is the average of the noisy ones it trained on. Second, the noisy validation accuracy is almost the same as the noisy test accuracy, so it's a good guide for *noisy* data but not for clean data.

**Which $b$ would I use? $b=0.1$.** My rule was to take the largest $b$ that stays within about 3 points of the no-noise model on clean *validation* images. At $b=0.1$ the clean val accuracy is {{dp|0.1|final_val_clean|mean:.3f}} vs {{dp|0|final_val_clean|mean:.3f}}; at $b=0.2$ I'd lose about 9 points. (Compared with the tuned $b=0$ model, val accuracy {{late|b0|final_val|mean:.3f}}, the rule picks the same $b$.) The noise is visible (std 0.14 per pixel) and the per-pixel ε is 10. I have to admit two things. I made the rule after seeing the whole table, including the test column, so it's not a blind choice. And a private client wouldn't share clean val data.

**But I don't think $b=0.1$ protects the images much.** The ε for a whole image is 7,840, and in the attack below, {{validation|reid_attack|b|0.1:.1%}} of the noisy images are identified. Real protection starts around $b\approx1$ ({{validation|reid_attack|b|1.0:.1%}} identified), but there the model only gets {{dp|1.0|test_final|mean:.3f}}. So I couldn't find a $b$ that is both private and useful. I think that's because the noise needed to hide 784 pixels also destroys the picture. As far as I know, people usually add noise to the *model updates* instead (DP-SGD, Section 6).

## A surprise when tuning the learning rate

On the noisy val data, the best lr is {{choices|dp_lr|0.1}} for $b\leq0.1$, but it drops to {{choices|dp_lr|0.3}} for $b=0.3$ to $1$ and 0.003 above. On the *clean* val data it would have been {{choices|dp_lr_cleanval_oracle|0.3}} at $b=0.3$ and {{choices|dp_lr_cleanval_oracle|0.5}} at $b=0.5$. This makes a big difference: at $b=0.3$ the test accuracy would be {{dp_best|0.3|test_final|mean:.3f}} instead of {{dp|0.3|test_final|mean:.3f}} (dashed line in the figure).

![**lr tuning for every $b$** (seed 0, accuracy on the perturbed val split, mean of the last 20 rounds). Red = chosen. Zeros at large lr and large $b$ are runs that diverged (non-finite weights) and were stopped.](../results/figures/p3_dp_lr_tuning.png){width=62%}

My guess (I haven't tested it) is this. A large lr lets the model memorise the noise (training accuracy 1.000). That hurts on *new noisy* images, which is what the noisy val data measures, but much less on clean images. A small lr learns less, and that looks better on noisy data. So a private client is pushed in the wrong direction if the goal is clean accuracy. The runs with lr 0.3 for every $b$ point the same way: at $b=0.3$ they get {{dp_fixedlr|0.3|test_final:.3f}}. To avoid this, one would need some clean public data for tuning.

For $b\geq1.5$ the chosen lr is the smallest one I tried. I didn't go lower, because every lr there gives 3–7% on noisy val, close to chance. Five runs blew up (lr = 2 at $b=1$, and lr = 1 and 2 at $b=1.5$ and $b=2$). The code notices this and stops.

## How I checked Part 2 (validation tests)

**Is the noise really Laplace?** (`laplace`; moments from all {{validation|laplace|b|0.3|n:,}} noise values of the training data at each $b$; KS tests: a random 200,000 of them):

| $b$ | mean | std (expected $\sqrt2 b$) | mean $\lvert\varepsilon\rvert$ (expected $b$) | excess kurtosis (expected 3) | KS vs Laplace: p | KS vs Gaussian of same std: p |
|---|---|---|---|---|---|---|
| 0.05 | {{validation|laplace|b|0.05|mean:.1e}} | {{validation|laplace|b|0.05|std:.4f}} ({{validation|laplace|b|0.05|std_expected:.4f}}) | {{validation|laplace|b|0.05|mean_abs:.4f}} | {{validation|laplace|b|0.05|excess_kurtosis:.3f}} | {{validation|laplace|b|0.05|ks_laplace_p:.2f}} | {{validation|laplace|b|0.05|ks_normal_p:.0e}} |
| 0.3 | {{validation|laplace|b|0.3|mean:.1e}} | {{validation|laplace|b|0.3|std:.4f}} ({{validation|laplace|b|0.3|std_expected:.4f}}) | {{validation|laplace|b|0.3|mean_abs:.4f}} | {{validation|laplace|b|0.3|excess_kurtosis:.3f}} | {{validation|laplace|b|0.3|ks_laplace_p:.2f}} | {{validation|laplace|b|0.3|ks_normal_p:.0e}} |
| 1.0 | {{validation|laplace|b|1.0|mean:.1e}} | {{validation|laplace|b|1.0|std:.4f}} ({{validation|laplace|b|1.0|std_expected:.4f}}) | {{validation|laplace|b|1.0|mean_abs:.4f}} | {{validation|laplace|b|1.0|excess_kurtosis:.3f}} | {{validation|laplace|b|1.0|ks_laplace_p:.2f}} | {{validation|laplace|b|1.0|ks_normal_p:.0e}} |

It looks like it. The KS p-value is the same in every row because I used the same seed, so the samples are the same numbers times $b$. That means it is really one test, not three. A Gaussian with the same variance is
rejected, so the test can tell them apart. Neighbouring pixels are uncorrelated
({{validation|laplace|b|0.3|neighbour_pixel_corr:.4f}}), different seeds give independent noise, the same seed gives identical noise, and the
per-epoch sampler used in the "fresh noise" ablation has std {{validation|laplace|b|0.3|torch_sampler_std:.4f}} at $b=0.3$.
**It is drawn only once:** the hash of a client's training tensor is identical before and after 30 rounds of training
(`{{validation|laplace|data_hash_round0}}`).

![Histogram of the injected noise (log scale) with the Laplace density and a Gaussian of equal variance: the Laplace tails are much heavier.](../results/figures/val_laplace_hist.png){width=52%}

**Is $b=0$ the same as no noise?** Yes (`b_zero`, 40 rounds). The weight difference is **{{validation|b_zero|max_abs_diff_b0}}**,
because the noise has its own random stream and $b=0$ skips it. With $b=10^{-4}$ the weights differ
(by {{validation|b_zero|max_abs_diff_b1em4:.1e}}), but the val accuracy is the same, as predicted. In the full 1000-round runs, the $b=0$ runs
(`dp_b0_s*`) and the Part 1.1 runs (`final_s*`) with the same seeds have identical final weights:
largest difference {{b0_vs_final|max_weight_diff}} over seeds 0–2.

**Does clipping shift the pixels as I calculated?** Yes (`clip_bias`). For $X\in\{0,1\}$ the mean of $\mathrm{clip}(X+\varepsilon,0,1)$ is
$X+\frac b2(e^{-X/b}-e^{-(1-X)/b})$:

| $b$ | background (X = 1): measured / expected | ink (X = 0): measured / expected | unclipped background mean |
|---|---|---|---|
| 0.1 | {{validation|clip_bias|b|0.1|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.1|bg_expected:.4f}} | {{validation|clip_bias|b|0.1|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|0.1|ink_expected:.4f}} | {{validation|clip_bias|b|0.1|bg_mean_unclipped:.4f}} |
| 0.3 | {{validation|clip_bias|b|0.3|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|bg_expected:.4f}} | {{validation|clip_bias|b|0.3|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|ink_expected:.4f}} | {{validation|clip_bias|b|0.3|bg_mean_unclipped:.4f}} |
| 1.0 | {{validation|clip_bias|b|1.0|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|1.0|bg_expected:.4f}} | {{validation|clip_bias|b|1.0|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|1.0|ink_expected:.4f}} | {{validation|clip_bias|b|1.0|bg_mean_unclipped:.4f}} |

**What do clipping and fresh noise change?** (this figure: same lr per $b$ as the main runs; clipping 3 seeds, fresh noise 2 seeds).

![Left: clean test accuracy with and without clipping. Right: noise drawn once (main) vs fresh noise every local epoch.](../results/figures/p3_dp_ablations.png){width=92%}

* **Clipping: it depends.** My first comparison (figure above, left) gave the clipped runs the lr that was tuned for *unclipped* data. There clipping was lower on clean test images at every $b$ (for example {{dp_clip|0.3|test_final|mean:.3f}} vs {{dp|0.3|test_final|mean:.3f}} at $b=0.3$). That wasn't fair, so I tuned the lr for the clipped data too (same 7 values, seed 0, perturbed val; then 3 seeds). I wrote the rule and a prediction into `PLAN.md` first. Each cell is "no clipping / clipping":

| $b$ | clean test, lr from perturbed val | clean test, lr from clean val (oracle) | perturbed test, lr from perturbed val | lr used (perturbed val) |
|---|---|---|---|---|
| 0.05 | {{dp|0.05|test_final|mean:.3f}} / {{late|clip|0.05|test_final|mean:.3f}} | {{dp_best|0.05|test_final|mean:.3f}} / {{late|clip_oracle|0.05|test_final|mean:.3f}} | {{dp|0.05|test_noisy_final|mean:.3f}} / {{late|clip|0.05|test_noisy_final|mean:.3f}} | {{dp|0.05|lr}} / {{late|clip|0.05|lr}} |
| 0.1 | {{dp|0.1|test_final|mean:.3f}} / {{late|clip|0.1|test_final|mean:.3f}} | {{dp_best|0.1|test_final|mean:.3f}} / {{late|clip_oracle|0.1|test_final|mean:.3f}} | {{dp|0.1|test_noisy_final|mean:.3f}} / {{late|clip|0.1|test_noisy_final|mean:.3f}} | {{dp|0.1|lr}} / {{late|clip|0.1|lr}} |
| 0.3 | {{dp|0.3|test_final|mean:.3f}} / {{late|clip|0.3|test_final|mean:.3f}} | {{dp_best|0.3|test_final|mean:.3f}} / {{late|clip_oracle|0.3|test_final|mean:.3f}} | {{dp|0.3|test_noisy_final|mean:.3f}} / {{late|clip|0.3|test_noisy_final|mean:.3f}} | {{dp|0.3|lr}} / {{late|clip|0.3|lr}} |
| 0.5 | {{dp|0.5|test_final|mean:.3f}} / {{late|clip|0.5|test_final|mean:.3f}} | {{dp_best|0.5|test_final|mean:.3f}} / {{late|clip_oracle|0.5|test_final|mean:.3f}} | {{dp|0.5|test_noisy_final|mean:.3f}} / {{late|clip|0.5|test_noisy_final|mean:.3f}} | {{dp|0.5|lr}} / {{late|clip|0.5|lr}} |
| 1.0 | {{dp|1.0|test_final|mean:.3f}} / {{late|clip|1.0|test_final|mean:.3f}} | {{dp_best|1.0|test_final|mean:.3f}} / {{late|clip_oracle|1.0|test_final|mean:.3f}} | {{dp|1.0|test_noisy_final|mean:.3f}} / {{late|clip|1.0|test_noisy_final|mean:.3f}} | {{dp|1.0|lr}} / {{late|clip|1.0|lr}} |
| 2.0 | {{dp|2.0|test_final|mean:.3f}} / {{late|clip|2.0|test_final|mean:.3f}} | {{dp_best|2.0|test_final|mean:.3f}} / {{late|clip_oracle|2.0|test_final|mean:.3f}} | {{dp|2.0|test_noisy_final|mean:.3f}} / {{late|clip|2.0|test_noisy_final|mean:.3f}} | {{dp|2.0|lr}} / {{late|clip|2.0|lr}} |

![**Clipping with its own learning rate** (3 seeds, ±1 sd). Left: clean test accuracy, lr chosen on the perturbed val split; dotted = my first, unfair comparison. Middle: lr chosen on the clean val split. Right: accuracy on a perturbed test copy (clipped as well for the clipped runs).](../results/figures/p3_clip_tuned.png){width=100%}

On *noisy* test images clipping is better at every $b$. On *clean* test images it's worse at $b\leq0.1$, better at $b=0.3$, worse at $b=0.5$ and $1$, and at $b=2$ too close to call. With the lr from clean val it's worse up to $b=0.5$, equal at $b=1$ and better at $b=2$ (but there the unclipped lr is at the edge of my grid, so I don't trust that point much). I had predicted that clipping loses on clean test for $b\geq0.3$ by a smaller amount, and wins on noisy test. The second part was right, the first only partly. Some of the jumping at $b=0.3$ and $0.5$ comes from which lr the noisy val data picks (Section 5.4), not from clipping itself. At my $b=0.1$ clipping is about 2 points worse on clean test and about 4 points better on noisy test. So I wouldn't call it good or bad in general.

* **New noise every epoch helps at small $b$** ({{dp_fresh|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_final|mean:.3f}} at $b=0.1$; 2 seeds), as I expected. It works like data augmentation, so the model can't memorise one noise pattern. At $b=0.3$ and $1$ (small lr) there's no difference. But it costs privacy, as the next test shows.

**Can someone guess whose image it is?** (`reid_attack`, non-standard plot). Imagine an attacker who knows all {{validation|reid_attack|n_pool:,}} clean training
images and sees one noisy image $X'$. The attacker picks the closest clean image in L1 distance (the best guess for
Laplace noise). Chance is 1/{{validation|reid_attack|n_pool:,}}. Success rate over 1,000 queries:
{{validation|reid_attack|b|0:.3f}} at $b=0$ (not 1.000, I think because of the exact duplicates), {{validation|reid_attack|b|0.1:.3f}} at $b=0.1$, {{validation|reid_attack|b|0.3:.3f}} at $b=0.3$,
{{validation|reid_attack|b|0.5:.3f}} at $b=0.5$, {{validation|reid_attack|b|1.0:.3f}} at $b=1$, {{validation|reid_attack|b|2.0:.3f}} at $b=2$.

![Left: privacy–utility frontier — attack success vs clean test accuracy for every $b$ (main runs). Right: attack success when the attacker can average $k$ independent noisy copies of the same image ($b=2$), and the prediction "one copy with noise $b/\sqrt{k}$".](../results/figures/p3_privacy.png){width=95%}

The right panel is why I add noise only once. If a client released a new noisy copy every epoch, an attacker could average $k$ of them. If only the noise std mattered, that would be like one copy with noise $b/\sqrt k$. At $b=2$, one copy is identified {{validation|reid_attack|k|1:.1%}} of the time, 10 copies {{validation|reid_attack|k|10:.1%}}, and 50 copies {{validation|reid_attack|k|50:.1%}}. So averaging helps the attacker a lot. **My prediction was off, though:** it's slower than $b/\sqrt k$ (grey line). At $k=10$ I'd expect about 0.45 and got {{validation|reid_attack|k|10:.3f}}. Maybe the average of $k$ Laplace values is closer to a Gaussian, and then L2 would be the better distance, so a smarter attacker could do better. I haven't tested that.

## Edge cases in Part 2

| Edge case | Handling |
|---|---|
| $b=0$ | no noise drawn at all; bit-identical to the no-noise run |
| Noise drawn again by mistake (each epoch / round / evaluation) | drawn once in `perturb()` before training; data hash unchanged after training |
| Noise RNG interfering with training randomness | separate stream per (seed, tag, client), so batch order and client sampling do not change with $b$ |
| Pixels outside [0, 1] after noise | kept (unbiased); clipping measured as an ablation |
| Huge input scale at large $b$ (std 2.8 at $b=2$) $\rightarrow$ divergence | lr tuned per $b$; divergence detected and recorded |
| Val split of a private client | perturbed with the same mechanism (it is the client's data too); clean versions only for diagnostics |
| Test images | clean, as in the handout; a perturbed copy is reported separately |
| What "privacy" ε means | per pixel vs per image vs per user table above |
