
# Part 2 — Differential privacy with the Laplace mechanism

## The mechanism as implemented, and three decisions

Every client perturbs its own images before training: $X'=X+\varepsilon$, with every one of the 784 entries of
$\varepsilon$ drawn independently from Laplace(0, $b$) (`numpy.random.Generator.laplace`). $X$ is the image exactly as
given (background 1.0); the inversion $1-X'$ happens afterwards inside the network, so the mechanism is the
handout's. Everything else (FedAvg, $C=0.1$, $E=1$, $B=32$, 1000 rounds, the network) is as in Part 1.1.

**Decision 1: noise is added once per client dataset, not every epoch.** Each client draws its noise once, for its
train and its val split, from its own random stream (seed, a fixed tag, client id), and from then on only holds
$X'$. My reasoning: the guarantee of the Laplace mechanism is about *one* release of $X'$. Everything computed from
$X'$ afterwards — every epoch, every local model, every update sent to the server — is post-processing and costs
no extra privacy. If a client drew fresh noise every epoch, each epoch would be a new release of the same image, and
the guarantees would add up (basic composition): with $C=0.1$ and 1000 rounds a client trains about 100 epochs, so
the ε would be about 100 times larger. Section 5.5 measures this with an attack.

**Decision 2: no clipping of $X'$ to [0, 1].** The background is exactly 1.0, so clipping removes all positive
noise there: a background pixel becomes $\min(1+\varepsilon,1)$, whose mean is $1-b/2$, and an ink pixel at 0 gets mean $+b/2$ (for small $b$; Section 5.5 has the exact formula for clipping on both sides). So clipping shrinks the contrast between ink and background by about $b$ and biases every pixel, while the
unclipped $X'$ is unbiased ($\mathbb{E}[X']=X$). Clipping is post-processing, so it does not change the privacy
guarantee either way; it is purely a question of accuracy. Inverting the image does not help here: after
inversion the background is at 0 and gets the same bias with the opposite sign. I measured the bias and the effect on accuracy (Section 5.5). The accuracy results are mixed, so the main reason I keep "no clipping" is that the handout defines $X'=X+\varepsilon$.

**Decision 3: tune the learning rate for every $b$, on the perturbed validation split.** Noisy inputs have a much
larger scale (std $\sqrt2\,b$ per pixel), so I expected the best learning rate to change with $b$. A private client
only has its perturbed val split, so I chose lr per $b$ by the aggregated *perturbed* val accuracy (seed 0, lr from
0.003 to 2; `dp_lr` group, 77 runs), and then ran 3 seeds with that lr. For diagnosis only, I also logged the
accuracy on the clean images (train and val), which a real client would not have. This decision turned out to be
the most interesting part of Part 2 (Section 5.4).

**What the server sees and what I report.** "Training accuracy" = global model on the perturbed train splits (the
data the clients train on). "Validation accuracy" = global model on the perturbed val splits. "Test accuracy" = on
the clean held-out test set, as the handout asks; I also report the accuracy on a perturbed copy of the test set.

## Formal privacy of $X'$ (edge case: what is a "neighbouring" dataset?)

For the Laplace mechanism, $f(D)+\text{Lap}(\Delta/\varepsilon_{\text{DP}})$ is $\varepsilon_{\text{DP}}$-DP, where $\Delta$
is the L1 sensitivity of $f$. Here $f$ is the identity on the pixels, so $\varepsilon_{\text{DP}}=\Delta/b$, and
everything depends on what we protect:

| unit of privacy | sensitivity $\Delta$ | $\varepsilon_{\text{DP}}$ | $b=0.1$ | $b=1$ |
|---|---|---|---|---|
| one pixel value (changes by at most 1) | 1 | $1/b$ | {{eps|3|eps_pixel:.0f}} | {{eps|8|eps_pixel:.0f}} |
| one whole image (all 784 pixels may change) | 784 | $784/b$ | {{eps|3|eps_image:,.0f}} | {{eps|8|eps_image:,.0f}} |
| one user (~318 images) | ~318 · 784 | ~250,000/$b$ | ~2.5 million | ~250,000 |

So the handout's mechanism gives a reasonable per-*pixel* guarantee for $b$ around 1, but for a whole image, which
is what I would actually want to protect, ε is 784 even at $b=1$ and in the thousands at $b=0.1$. In my understanding, a guarantee with
ε that large says almost nothing. Also, the mechanism only perturbs the images: the labels are used as they are, so they get no protection at all. This is why I also measure privacy empirically, with an attack.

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

**Question 1 (FedAvg on perturbed data, C = 10%).** For my chosen noise scale **$b=0.1$** (justified below), the
training accuracy on the perturbed data reaches {{dp|0.1|final_train|mean:.3f}} and the validation accuracy on the
perturbed data {{dp|0.1|final_val|mean:.3f}} (curves above). **The test accuracy is {{dp|0.1|test_final|mean:.3f}} ± {{dp|0.1|test_final|std:.3f}}**
(3 seeds), against {{dp|0|test_final|mean:.3f}} without noise.

**Question 3: how the noise scale affects training and test accuracy.** I see three regimes.

1. **$b\leq0.05$: little or no cost when the lr is tuned.** Test accuracy stays at {{dp|0.05|test_final|mean:.3f}}–{{dp|0.01|test_final|mean:.3f}} (no noise: {{dp|0|test_final|mean:.3f}}). The noise is small compared with the ink/background difference of 1 (std {{validation|laplace|b|0.05|std:.3f}} at $b=0.05$). The table uses lr 0.3 for $b=0$ (the Part 1.1 model) but lr 1.0 for these $b$, so I later tuned $b=0$ with the same rule. It also picks lr {{late|b0|lr}}; its test accuracy is {{late|b0|test_final|mean:.3f}} ± {{late|b0|test_final|std:.3f}} (3 seeds), so with the same lr $b\leq0.05$ costs nothing that I can measure. With lr fixed at 0.3 (seed 0 only) there is a small loss: {{dp_fixedlr|0.01|test_final:.3f}}, {{dp_fixedlr|0.03|test_final:.3f}}, {{dp_fixedlr|0.05|test_final:.3f}} and {{dp_fixedlr|0.1|test_final:.3f}} for $b$ = 0.01, 0.03, 0.05, 0.1. The higher lr also explains part of the higher training accuracy.
2. **$0.1\leq b\leq0.2$: test accuracy falls, while training accuracy goes *up* to 1.000.** This surprised me at first. My explanation: with continuous noise in 784 dimensions, every noisy training image is unique and almost surely linearly separable from the others, so the network can memorise the training set through the noise itself. The right panel shows it: on the *clean* versions of the same training images, accuracy falls ({{dp|0.1|final_train_clean|mean:.3f}} at $b=0.1$, {{dp|0.2|final_train_clean|mean:.3f}} at $b=0.2$). So "training accuracy" stops measuring learning and starts measuring memorisation of noise. The gap between training and test accuracy is therefore not a sign of a bug, but of overfitting to the noise.
3. **$b\geq0.3$: accuracy collapses**, to {{dp|1.0|test_final|mean:.3f}} at $b=1$ and {{dp|2.0|test_final|mean:.3f}} at $b=2$ — still well above the majority class (0.056), so even very noisy images carry some signal when averaged over many images. The jump in the *training* curve between $b=0.2$ and $0.3$ ({{dp|0.2|final_train|mean:.3f}} $\rightarrow$ {{dp|0.3|final_train|mean:.3f}}) is mostly caused by the learning rate changing from {{dp|0.2|lr}} to {{dp|0.3|lr}} (next subsection), not by the noise alone; I want to be clear about this because the plot alone suggests otherwise.

Two more observations: (a) the model is better on clean test images than on perturbed ones (at $b=0.1$:
{{dp|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_noisy_final|mean:.3f}}). I think this makes sense: the clean image is the mean of the noise
distribution the model was trained on, so it is a "typical" input; a new noisy image adds noise the model has
never seen. (b) The validation accuracy on perturbed data tracks the perturbed-test accuracy almost exactly, so the
perturbed validation set is an unbiased estimate of performance on *noisy* data, but not of performance on clean data.

**Which $b$ would I use? $b=0.1$.** My rule was: the largest $b$ whose accuracy on clean *validation* images is within about 3
points of the no-noise model (the rule uses no test data, but I must say that I set it after I had seen the whole table, including the test column, so it is not a blind choice; clean val data is also something a private client would not share). (Against the $b=0$ model with the tuned lr, whose val accuracy is {{late|b0|final_val|mean:.3f}}, the rule gives the same $b$.) At $b=0.1$ the clean val accuracy is
{{dp|0.1|final_val_clean|mean:.3f}} vs {{dp|0|final_val_clean|mean:.3f}}; the next value, $b=0.2$, loses about 9 points. The noise at $b=0.1$ is
visible (std 0.14 per pixel), and it gives per-pixel ε = 10.
**But I do not think $b=0.1$ protects the images much**, and I want to be honest about that. The formal per-image ε
is 7,840, and in the attack below an attacker identifies {{validation|reid_attack|b|0.1:.1%}} of the noisy images. With the
attack, meaningful protection starts around $b\approx1$ ({{validation|reid_attack|b|1.0:.1%}} identified), where the model only reaches
{{dp|1.0|test_final|mean:.3f}} accuracy. So for this mechanism I could not find a $b$ that gives both real privacy and a useful model. In my
view this is a limit of perturbing the inputs: every pixel of every image is released, and the noise needed to hide
784 correlated pixels destroys the signal. A method that adds noise to the *model updates* (DP-SGD) is, as far as I know, the usual answer
(Section 6). If the data were less sensitive and I only wanted to blur single pixels, $b=0.1$ would be my choice.

## Tuning under privacy: a validation finding

The lr chosen on the perturbed val split is {{choices|dp_lr|0.1}} for $b\leq0.1$, but drops to {{choices|dp_lr|0.3}} for $b=0.3$ to $1$ and 0.003 above.
The *clean* val split (oracle, diagnostic only) would have chosen {{choices|dp_lr_cleanval_oracle|0.3}} at $b=0.3$ and
{{choices|dp_lr_cleanval_oracle|0.5}} at $b=0.5$. With the oracle lr the test accuracy is {{dp_best|0.3|test_final|mean:.3f}} instead of
{{dp|0.3|test_final|mean:.3f}} at $b=0.3$ (dashed line in the figure).

![**lr tuning for every $b$** (seed 0, accuracy on the perturbed val split, mean of the last 20 rounds). Red = chosen. Zeros at large lr and large $b$ are runs that diverged (non-finite weights) and were stopped.](../results/figures/p3_dp_lr_tuning.png){width=62%}

My explanation (not tested further): a large lr lets the model memorise the training noise (training accuracy 1.000); this
hurts on *new noisy* images, which is what the perturbed val split measures, but much less on clean images. A
small lr underfits, which looks better on noisy val data. So the model-selection signal a private client has
points in the wrong direction for clean-data accuracy. The runs with one fixed lr (0.3) for every $b$ agree:
at $b=0.3$ they reach {{dp_fixedlr|0.3|test_final:.3f}} test accuracy. A practical consequence: if the goal is accuracy on
clean data, one would need some clean public validation data to tune, which a pure local-DP setting does not have.
For $b\geq1.5$ the chosen lr is at the lower edge of my grid; I did not extend it further because all learning
rates there give 3–7% perturbed-val accuracy, close to chance. Five runs diverged (non-finite weights): lr = 2
at $b=1$, and lr = 1 and 2 at $b=1.5$ and $b=2$. My code detects this and records it instead of crashing.

## Validation tests for Part 2

**The noise has the right distribution** (`laplace`, moments: all {{validation|laplace|b|0.3|n:,}} noise values of the training data at each $b$; KS tests: a random 200,000 of them):

| $b$ | mean | std (expected $\sqrt2 b$) | mean $\lvert\varepsilon\rvert$ (expected $b$) | excess kurtosis (expected 3) | KS vs Laplace: p | KS vs Gaussian of same std: p |
|---|---|---|---|---|---|---|
| 0.05 | {{validation|laplace|b|0.05|mean:.1e}} | {{validation|laplace|b|0.05|std:.4f}} ({{validation|laplace|b|0.05|std_expected:.4f}}) | {{validation|laplace|b|0.05|mean_abs:.4f}} | {{validation|laplace|b|0.05|excess_kurtosis:.3f}} | {{validation|laplace|b|0.05|ks_laplace_p:.2f}} | {{validation|laplace|b|0.05|ks_normal_p:.0e}} |
| 0.3 | {{validation|laplace|b|0.3|mean:.1e}} | {{validation|laplace|b|0.3|std:.4f}} ({{validation|laplace|b|0.3|std_expected:.4f}}) | {{validation|laplace|b|0.3|mean_abs:.4f}} | {{validation|laplace|b|0.3|excess_kurtosis:.3f}} | {{validation|laplace|b|0.3|ks_laplace_p:.2f}} | {{validation|laplace|b|0.3|ks_normal_p:.0e}} |
| 1.0 | {{validation|laplace|b|1.0|mean:.1e}} | {{validation|laplace|b|1.0|std:.4f}} ({{validation|laplace|b|1.0|std_expected:.4f}}) | {{validation|laplace|b|1.0|mean_abs:.4f}} | {{validation|laplace|b|1.0|excess_kurtosis:.3f}} | {{validation|laplace|b|1.0|ks_laplace_p:.2f}} | {{validation|laplace|b|1.0|ks_normal_p:.0e}} |

The KS p-value is the same for every $b$ because I used the same seed, so the samples are the same numbers scaled by
$b$ (Laplace is a scale family). So the three rows are one independent KS test, not three. The Gaussian with the same variance is
rejected, which shows the test can tell the two apart. Neighbouring pixels are uncorrelated
({{validation|laplace|b|0.3|neighbour_pixel_corr:.4f}}), different seeds give independent noise, the same seed gives identical noise, and the
per-epoch sampler used in the "fresh noise" ablation has std {{validation|laplace|b|0.3|torch_sampler_std:.4f}} at $b=0.3$.
**Noise is drawn once:** the hash of a client's training tensor is identical before and after 30 rounds of training
(`{{validation|laplace|data_hash_round0}}`).

![Histogram of the injected noise (log scale) with the Laplace density and a Gaussian of equal variance: the Laplace tails are much heavier.](../results/figures/val_laplace_hist.png){width=52%}

**$b=0$ reproduces the no-noise run exactly** (`b_zero`, 40 rounds): the weight difference is **{{validation|b_zero|max_abs_diff_b0}}**,
because the noise has its own random stream and $b=0$ skips it. With $b=10^{-4}$ the weights differ
(by {{validation|b_zero|max_abs_diff_b1em4:.1e}}), but the val accuracy is the same, as predicted. In the full 1000-round runs, the $b=0$ runs
(`dp_b0_s*`) and the Part 1.1 runs (`final_s*`) with the same seeds have identical final weights:
largest difference {{b0_vs_final|max_weight_diff}} over seeds 0–2.

**Clipping bias matches the closed form** (`clip_bias`). For $X\in\{0,1\}$ the mean of $\mathrm{clip}(X+\varepsilon,0,1)$ is
$X+\frac b2(e^{-X/b}-e^{-(1-X)/b})$:

| $b$ | background (X = 1): measured / expected | ink (X = 0): measured / expected | unclipped background mean |
|---|---|---|---|
| 0.1 | {{validation|clip_bias|b|0.1|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.1|bg_expected:.4f}} | {{validation|clip_bias|b|0.1|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|0.1|ink_expected:.4f}} | {{validation|clip_bias|b|0.1|bg_mean_unclipped:.4f}} |
| 0.3 | {{validation|clip_bias|b|0.3|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|bg_expected:.4f}} | {{validation|clip_bias|b|0.3|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|ink_expected:.4f}} | {{validation|clip_bias|b|0.3|bg_mean_unclipped:.4f}} |
| 1.0 | {{validation|clip_bias|b|1.0|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|1.0|bg_expected:.4f}} | {{validation|clip_bias|b|1.0|ink_mean_clipped:.4f}} / {{validation|clip_bias|b|1.0|ink_expected:.4f}} | {{validation|clip_bias|b|1.0|bg_mean_unclipped:.4f}} |

**Ablations: clipping and fresh noise** (this figure: same lr per $b$ as the main runs; clipping 3 seeds, fresh noise 2 seeds).

![Left: clean test accuracy with and without clipping. Right: noise drawn once (main) vs fresh noise every local epoch.](../results/figures/p3_dp_ablations.png){width=92%}

* **Clipping: the answer depends on the lr and on which test set I use.** My first comparison (figure above, left) gave the clipped runs the lr that was tuned for *unclipped* data. There clipping was lower on clean test images at every $b$ (for example {{dp_clip|0.3|test_final|mean:.3f}} vs {{dp|0.3|test_final|mean:.3f}} at $b=0.3$). That was not fair, so I tuned the lr for the clipped data too (same 7 values, seed 0, perturbed val; then 3 seeds). I committed the rule and a prediction to `PLAN.md` first. Each cell is "no clipping / clipping":

| $b$ | clean test, lr from perturbed val | clean test, lr from clean val (oracle) | perturbed test, lr from perturbed val | lr used (perturbed val) |
|---|---|---|---|---|
| 0.05 | {{dp|0.05|test_final|mean:.3f}} / {{late|clip|0.05|test_final|mean:.3f}} | {{dp_best|0.05|test_final|mean:.3f}} / {{late|clip_oracle|0.05|test_final|mean:.3f}} | {{dp|0.05|test_noisy_final|mean:.3f}} / {{late|clip|0.05|test_noisy_final|mean:.3f}} | {{dp|0.05|lr}} / {{late|clip|0.05|lr}} |
| 0.1 | {{dp|0.1|test_final|mean:.3f}} / {{late|clip|0.1|test_final|mean:.3f}} | {{dp_best|0.1|test_final|mean:.3f}} / {{late|clip_oracle|0.1|test_final|mean:.3f}} | {{dp|0.1|test_noisy_final|mean:.3f}} / {{late|clip|0.1|test_noisy_final|mean:.3f}} | {{dp|0.1|lr}} / {{late|clip|0.1|lr}} |
| 0.3 | {{dp|0.3|test_final|mean:.3f}} / {{late|clip|0.3|test_final|mean:.3f}} | {{dp_best|0.3|test_final|mean:.3f}} / {{late|clip_oracle|0.3|test_final|mean:.3f}} | {{dp|0.3|test_noisy_final|mean:.3f}} / {{late|clip|0.3|test_noisy_final|mean:.3f}} | {{dp|0.3|lr}} / {{late|clip|0.3|lr}} |
| 0.5 | {{dp|0.5|test_final|mean:.3f}} / {{late|clip|0.5|test_final|mean:.3f}} | {{dp_best|0.5|test_final|mean:.3f}} / {{late|clip_oracle|0.5|test_final|mean:.3f}} | {{dp|0.5|test_noisy_final|mean:.3f}} / {{late|clip|0.5|test_noisy_final|mean:.3f}} | {{dp|0.5|lr}} / {{late|clip|0.5|lr}} |
| 1.0 | {{dp|1.0|test_final|mean:.3f}} / {{late|clip|1.0|test_final|mean:.3f}} | {{dp_best|1.0|test_final|mean:.3f}} / {{late|clip_oracle|1.0|test_final|mean:.3f}} | {{dp|1.0|test_noisy_final|mean:.3f}} / {{late|clip|1.0|test_noisy_final|mean:.3f}} | {{dp|1.0|lr}} / {{late|clip|1.0|lr}} |
| 2.0 | {{dp|2.0|test_final|mean:.3f}} / {{late|clip|2.0|test_final|mean:.3f}} | {{dp_best|2.0|test_final|mean:.3f}} / {{late|clip_oracle|2.0|test_final|mean:.3f}} | {{dp|2.0|test_noisy_final|mean:.3f}} / {{late|clip|2.0|test_noisy_final|mean:.3f}} | {{dp|2.0|lr}} / {{late|clip|2.0|lr}} |

![**Clipping with its own learning rate** (3 seeds, ±1 sd). Left: clean test accuracy, lr chosen on the perturbed val split; dotted = my first, unfair comparison. Middle: lr chosen on the clean val split. Right: accuracy on a perturbed test copy (clipped as well for the clipped runs).](../results/figures/p3_clip_tuned.png){width=100%}

On *perturbed* test images clipping is better at every $b$. On *clean* test images it is worse at $b\leq0.1$, better at $b=0.3$, worse at $b=0.5$ and $1$, and at $b=2$ the difference is within the spread. With the oracle lr it is worse up to $b=0.5$, equal at $b=1$ and better at $b=2$ (where the unclipped lr sits at the edge of my grid, so this point is uncertain). My prediction was that clipping still loses on clean test for $b\geq0.3$ with a smaller gap, and wins on perturbed test: the second half was right, the first half only partly. Part of the jumping at $b=0.3$ and $0.5$ comes from the lr that the perturbed val split picks (Section 5.4), not from clipping itself. At my chosen $b=0.1$ clipping is about 2 points worse on clean test and about 4 points better on perturbed test. So I would not say that clipping is good or bad in general.

* **Fresh noise every epoch is more accurate at small $b$** ({{dp_fresh|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_final|mean:.3f}} at $b=0.1$; 2 seeds), as I expected: new noise each epoch acts like data augmentation and prevents memorising one fixed noise pattern. At $b=0.3$ and $1$ (small lr) there is no difference. The accuracy gain is not free (next paragraph).

**An empirical privacy test** (`reid_attack`, non-standard). A strong attacker knows all {{validation|reid_attack|n_pool:,}} clean training
images and sees one noisy image $X'$; it guesses the source image as the nearest clean image in L1 distance (for
Laplace noise this is the maximum-likelihood guess). Chance is 1/{{validation|reid_attack|n_pool:,}}. Success rate over 1,000 queries:
{{validation|reid_attack|b|0:.3f}} at $b=0$ (not 1.000, I think because of the exact duplicates), {{validation|reid_attack|b|0.1:.3f}} at $b=0.1$, {{validation|reid_attack|b|0.3:.3f}} at $b=0.3$,
{{validation|reid_attack|b|0.5:.3f}} at $b=0.5$, {{validation|reid_attack|b|1.0:.3f}} at $b=1$, {{validation|reid_attack|b|2.0:.3f}} at $b=2$.

![Left: privacy–utility frontier — attack success vs clean test accuracy for every $b$ (main runs). Right: attack success when the attacker can average $k$ independent noisy copies of the same image ($b=2$), and the prediction "one copy with noise $b/\sqrt{k}$".](../results/figures/p3_privacy.png){width=95%}

The right panel is the quantitative reason for Decision 1. If a client released a fresh noisy copy every epoch, an
attacker who sees $k$ of them can average them, which (if the noise std is all that matters) works like one copy with noise $b/\sqrt k$. At
$b=2$, one copy is identified {{validation|reid_attack|k|1:.1%}} of the time, 10 copies {{validation|reid_attack|k|10:.1%}}, and 50 copies
{{validation|reid_attack|k|50:.1%}}. So averaging helps the attacker a lot, which is the composition effect measured
instead of derived. **But my quantitative prediction was wrong:** the attack improves more slowly than "one copy
with $b/\sqrt k$" (grey line); at $k=10$ that rule predicts about 0.45 and I measured {{validation|reid_attack|k|10:.3f}}. My guess is
that the average of $k$ Laplace variables is close to Gaussian, and for Gaussian noise the L1 nearest neighbour is no
longer the best rule (L2 would be), so my attacker is weaker than it could be. I have not tested this, so the
measured curve should be read as a lower bound on what an attacker could do.

## Edge cases specific to Part 2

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
