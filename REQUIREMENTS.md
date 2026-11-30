# REQUIREMENTS — MLDS 490 Assignment 3 (from the handout, line by line)

Source of truth: `mlds_assignment3.pdf`. Due date moved by the instructor to **Dec 30, 2026**.
Status column is filled in at the end (Section "Final check").

## A. Every part must address (handout "Summary")
- [x] A1. For each part: description of the solution + corresponding plots.
- [x] A2. For each part: **edge cases** — what can arise, how I handled them, how I made sure they are handled correctly.
- [x] A3. For each part: **tests that validate correctness** beyond asking AI — change parameters / problem structure and check the output matches the prediction; reduce stochasticity; isolate the first 10 steps (rounds) and look at how the quantities interact.
- [x] A4. At least one **non-standard plot** (per part, "for each part ... implement at least one plot that is non-standard").
- [x] A5. Directions + documentation for how to run validation and test experiments (what each test does, how it validates).
- [x] A6. Quantitative, convincing evidence. Not unit tests / format checks; use ML reasoning to show the algorithm is correctly implemented and appropriately tuned.
- [x] A7. Answer: "Given an additional 3 months, what other validation tests and experiments would you perform?"

## B. Submission (PDF on Canvas)
- [x] B1. GitHub username, repository name, link to the public GitHub repo.
- [x] B2. Instructions for how to run the code.
- [x] B3. Labeled and formatted plots for each part.
- [x] B4. Responses to all discussion questions.
- [x] B5. All code in the GitHub repo (public). No raw data, no large checkpoints, no credentials.

## C. Part 1.1 — FedAvg on Federated EMNIST
- [x] C1. Each user = one client; a client's samples = its local data. 62 classes, 28×28 images. Accuracy is the metric.
- [x] C2. Implement FedAvg myself (standard Python packages only; no FL-specific packages). Server knows each client's sample count.
- [x] C3. (1) Describe the class distribution of the overall dataset **and of 5 users of my choice**.
- [x] C4. (2) Split each local dataset 80% train / 20% validation; **plot aggregated training and validation loss and accuracy vs. communication rounds**.
- [x] C5. (3) Each round randomly select C = 10% of all clients to do local updates.
- [x] C6. (4) Compare training and validation accuracy for different C (≤ 10%) and local epochs E.
- [x] C7. (5) Pick good hyperparameters; evaluate the chosen model on the held-out test data; **report test accuracy**.
- [x] C8. Model: 2-layer fully connected NN, 128 hidden units, ReLU (my interpretation: 784→128→62; state in report).
- [x] C9. Test data not used in any part of training (my interpretation: also not for model selection).
- [x] C10. Local data never shared among clients.

## D. Part 1.2 — Parallel clients with Ray
- [x] D1. Use Ray (Ray Core only) to run client updates in parallel.
- [x] D2. Each client used in a round is one instance of an Actor; the Actor does the local training.
- [x] D3. Actors only for the clients selected in that round (memory overhead) — create per round, destroy after.
- [x] D4. Sample **4 clients per round**; allocate resources to run them in parallel.
- [x] D5. Each client uses ≤ 1 CPU and ≤ 1 GPU.
- [x] D6. Plot aggregated training and validation loss and accuracy vs. rounds; report test accuracy.
- [x] D7. Same model (784→128→62, ReLU).
- [x] D8. (Learn Ray basics — nothing to hand in, but the report should show I understand Actors/resources.)

## E. Part 2 — Differential privacy (Laplace mechanism on the input data)
- [x] E1. X′ = X + ε, ε is 28×28, each entry i.i.d. Laplace(0, b), density 1/(2b)·exp(−|x|/b).
- [x] E2. X′ is used for the local training at each client.
- [x] E3. (1) FedAvg, same model, C = 10%, on perturbed data: **plot aggregated training and validation accuracy vs. rounds**; evaluate on held-out test data; report test accuracy.
- [x] E4. (2) Several noise scales: **plot of final training accuracy and test accuracy (y) vs. noise scale b (x)**.
- [x] E5. (3) Describe the relationship between b and training/test accuracy; **choose a b** that protects privacy while keeping quality; justify briefly.
- [x] E6. Code on GitHub, answers + plots in the PDF.

## F. Grading weights (for effort allocation)
Implementation 5 · Plots + discussion 10 · **Edge cases and tests 75** · Report formatting/readability 10.

## G. My own (user) requirements, not in the handout
- [x] G1. CUDA enforced for training/eval (`--allow-cpu` only for local smoke tests); one GPU via `CUDA_VISIBLE_DEVICES`.
- [x] G2. Aggregation weights sum to 1 over selected clients (checked every round).
- [x] G3. Aggregated metrics are those of the GLOBAL model.
- [x] G4. Seeds → reproducible runs; several seeds + variance where it matters.
- [x] G5. FedAvg(C=1, E=1, full batch) == one centralized full-batch GD step, to floating-point precision.
- [x] G6. Ray run == sequential run with the same seeds (sort by client id before averaging).
- [x] G7. b = 0 reproduces the no-noise run.
- [x] G8. Injected noise has Laplace(0, b) statistics (std √2·b).
- [x] G9. Noise added once per client dataset (not every epoch) — justified.
- [x] G10. Clip / no clip / invert decision for X′ (background = 1.0), justified and measured.
- [x] G11. Val splits missing classes; C·K not an integer; centralized + local-only bounds; IID vs non-IID; ~6% majority baseline; first-10-rounds trace; formal ε per pixel vs per image.
- [x] G12. Duplicates (83 train pairs, 18 train/test overlaps) investigated, decision documented.
- [x] G13. Public repo `weicheng998/mlds490-assignment3`; README with exact commands for every experiment and test, what each checks, expected result.
- [x] G14. Report: first person, plain, tentative interpretation, exact numbers; every number from `results/summary.json`.

## Final check (2026-11-29, against the built report)
All items above are covered. Where each one is answered:
- A1–A3 every part: report Sections 3 (Part 1.1), 4 (Part 1.2), 5 (Part 2), each with edge-case table and validation subsection; Section 2.3 general edge cases. A4 non-standard plots: first-10-rounds cosine/loss trace + per-client scatter (Part 1.1), Ray actor timeline (Part 1.2), privacy–utility frontier + averaging attack (Part 2). A5: README tables + report overview. A6: overview table of all tests with prediction/measurement/verdict. A7: Section 6.
- B1–B2: report front page and "How to run"; B3 all figures labelled with captions; B4 all questions answered; B5 public repo, data/checkpoints git-ignored, no credentials.
- C3 Section 1.1 (+ figure); C4 Section 3.2 main curves; C5 C=0.1 main; C6 Section 3.1 grid; C7 test acc 0.8183 ± 0.0054; C8 784-128-62 stated; C9 selection uses val only; training no longer opens the test file (loader fixed 2026-11-30); C10 per-client tensors, actors get only own refs.
- D1–D7 Section 4; D6 curves + test 0.8183.
- E1–E5 Section 5.3–5.4; E4 figure p3_dp_acc_vs_b; E5 choice b = 0.1 with honest caveat.
- G1–G14: CUDA check in fedl/common.py (fired correctly once when a launch lost CUDA_VISIBLE_DEVICES); weights asserted; global-model metrics; seeds; GD equivalence 3.9e-16; Ray bit-identical; b = 0 bit-identical; Laplace stats; noise once; clip measured; C*K tolerance; bounds; IID/non-IID; majority 5.6%; trace; eps table; duplicates; README; report style.

Correction (2026-11-30): the boxes above were first ticked in bulk on 2026-11-29. On 2026-11-30 the built PDF and a fresh
clone were read against the list. Problems found and fixed: B2 (commands cut off at the page edge, missing steps), B5
(results/data/stats.json was git-ignored by mistake), C9 (loader opened the test file), and several sentences that did not
match the numbers (duplicate leak, clipping, upper bound, predictions not recorded in advance).

Known limitations (also in the report): lr tuned before E (lr 1.0 slightly better on val at E = 1); results are bit-reproducible only on the same GPU model; DP lr at b >= 1.5 at the grid edge; perturbed-val lr choice hurts clean accuracy at b >= 0.3; 2 seeds for partition/controls/fresh-noise.
