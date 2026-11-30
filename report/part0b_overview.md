
# Overview of results and validation tests {-}

**Main results.**

| | result |
|---|---|
| Part 1.1, FedAvg ($C=0.1$, $E=1$, $B=32$, lr 0.3, 1000 rounds) | test accuracy **{{final|test_acc_best|mean:.4f}} ± {{final|test_acc_best|std:.4f}}** (5 seeds) |
| Part 1.2, Ray actors, 4 clients per round | test accuracy **{{ray|test_best:.4f}}**; bit-identical to the sequential run with the same seed |
| Part 2, Laplace noise $b=0.1$ (my choice) | test accuracy **{{dp|0.1|test_final|mean:.4f}} ± {{dp|0.1|test_final|std:.4f}}** (3 seeds) |
| bounds | majority class {{baselines|majority|val_acc:.3f}} · local-only {{baselines|local_only|own_val|mean:.3f}} · centralized, tuned lr {{late|central_chosen|best_val|mean:.3f}} (val) |

**Validation tests.** "Prediction" is what I wrote in `PLAN.md` or the test code before the run. A dagger (†) marks expectations that I did not write down beforehand, so they are weaker evidence. Details and discussion are in the sections given.

| test (section) | prediction | measured | verdict |
|---|---|---|---|
| FedAvg (C=1, E=1, full batch) = centralized GD (3.5) | ~1e-15, 20 rounds | {{validation|gd_equiv|max_over_rounds:.1e}} | as predicted |
| negative controls: uniform weights / E=2 (3.5) | much larger than 1e-16 | {{validation|gd_equiv|max_abs_diff_uniform_weights:.1e}} / {{validation|gd_equiv|max_abs_diff_E2_vs_2GDsteps:.1e}} | as predicted |
| E=2 deviation from GD vs lr (3.5) | slope 2 (log-log) | {{validation|gd_equiv|e2_loglog_slope:.2f}} | roughly; below 2 at small lr (not explained) |
| subset of clients = GD on their union (3.5) | ~1e-15 | {{validation|subset_gd|max_abs_diff:.1e}} | as predicted |
| hand-written backprop = autograd (2.1) | ~1e-15 | {{validation|manual_grad|max_abs_diff|torch.float64:.1e}} | as predicted |
| lr = 0 leaves the model unchanged (3.5) | exactly 0 | {{validation|invariants|lr0_max_change}} | **failed first** (4.5e-8, float32 aggregation); fixed |
| m = floor(C·K), uniform sampler (3.5) | m(0.29) = 29; χ² p > 0.01 | {{validation|invariants|m|0.29|mine}}; p = {{validation|invariants|sampler_chi2_p:.2f}} | as predicted |
| shuffled labels (3.5) | ≈ majority class | val {{controls|shuffle|tail_val|mean:.3f}} | as predicted |
| one client can be memorised (3.5) | ~100% after 300 epochs | {{validation|overfit_one_client|epoch300_lr01|0:.3f}} at 300, ≥ {{validation|overfit_one_client|min_final:.3f}} at 600 | slower than predicted |
| duplicate leakage (3.5) | ~100% on leaked val images | {{validation|dup_leak|seed0|acc_straddling:.3f}} vs {{validation|dup_leak|seed0|acc_other:.3f}} | **wrong**: no leak seen, but only 25 images |
| fluctuation vs clients per round (3.1) | shrinks with $m$; $1/\sqrt m$ (ratio 2.2)† | ratio {{fluctuation_E5|0.02|mean:.4f}}/{{fluctuation_E5|0.1|mean:.4f}} | roughly, a bit larger |
| IID ≥ natural $\gg$ pathological (3.6) | yes | {{partition|iid,E=1|val|mean:.3f}} / {{partition|natural,E=1|val|mean:.3f}} / {{partition|pathological,E=1|val|mean:.3f}} | as predicted |
| non-IID cost grows with E (3.6) | yes | only early in training | **partly wrong** |
| bounds: majority < local < FedAvg ≤ centralized (3.4) | yes | val: yes; test: FedAvg {{final|test_acc_best|mean:.4f}} vs tuned centralized {{late|central_chosen|test_best|mean:.4f}} | val: as predicted; test: a tie |
| first-10-rounds trace (3.3) | weights sum to 1, loss falls every round, local loss < global | sums 1, {{trace|loss_decreased_rounds}}/10 rounds, {{trace|local_lt_before:.0%}} of clients | mostly; a few local overshoots |
| Ray = sequential, same seed, 1000 rounds (4.3) | bit-identical | weight diff {{validation|ray_full_equiv|final_max_abs_diff}}, {{validation|ray_full_equiv|rows_with_any_difference}} differing rows | as predicted |
| actors only for selected clients (4.3) | 4 alive during, 0 between rounds | {{ray|alive_during|0}} / {{ray|alive_before|0}} | as predicted |
| sorting by client id matters (4.3) | ~1e-8 unsorted, 0 sorted | {{validation|order_sensitivity|diff_unsorted_reverse:.1e}} / {{validation|order_sensitivity|diff_sorted}} | as predicted |
| Laplace statistics (5.5) | std √2·b, kurtosis 3, KS ok, Gaussian rejected | e.g. b=0.3: {{validation|laplace|b|0.3|std:.4f}} vs {{validation|laplace|b|0.3|std_expected:.4f}}, kurtosis {{validation|laplace|b|0.3|excess_kurtosis:.2f}} | as predicted |
| b = 0 reproduces no-noise run (5.5) | bit-identical | {{validation|b_zero|max_abs_diff_b0}} (40 rounds), {{b0_vs_final|max_weight_diff}} (1000 rounds) | as predicted |
| clipping bias (5.5) | about 1 − b/2 and b/2 (exact closed form in 5.5) | b=0.3: {{validation|clip_bias|b|0.3|bg_mean_clipped:.4f}} / {{validation|clip_bias|b|0.3|ink_mean_clipped:.4f}} | as predicted |
| clipping helps at large b (5.5) | yes† | see the next rows | mixed |
| clipping with its own lr, $b\geq0.3$ (5.5) | loses on clean test with a smaller gap; wins on perturbed test | clean: wins at 0.3, loses at 0.5 and 1, unclear at 2; perturbed: wins everywhere | **partly wrong** |
| tuned centralized ends above FedAvg on test (3.4) | slightly above | {{late|central_chosen|test_best|mean:.4f}} vs {{final|test_acc_best|mean:.4f}} | **wrong**: a tie |
| tuned $b=0$ (5.3) | picks lr 1.0; val gain < 1 point, no test gain | lr {{late|b0|lr}}; val {{late|b0|tail_val|mean:.3f}}; test {{late|b0|test_final|mean:.3f}} | as predicted |
| training acc rises with b (noise memorised) (5.3) | yes† | 1.000 for b in 0.1–0.2 | yes, but lr also differs |
| fresh noise more accurate but less private (5.5) | yes† / yes | {{dp_fresh|0.1|test_final|mean:.3f}} vs {{dp|0.1|test_final|mean:.3f}}; attack improves with k | as predicted, but slower than b/√k |
| perturbed-val lr choice is good for clean accuracy (5.4) | assumed† | not for b ≥ 0.3 | **wrong**: an important limitation |
