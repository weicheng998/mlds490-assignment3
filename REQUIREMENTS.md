# REQUIREMENTS — MLDS 490 Assignment 3 (from the handout, line by line)

Source of truth: `mlds_assignment3.pdf`. Due date moved by the instructor to **Dec 30, 2026**.
Status column is filled in at the end (Section "Final check").

## A. Every part must address (handout "Summary")
- [ ] A1. For each part: description of the solution + corresponding plots.
- [ ] A2. For each part: **edge cases** — what can arise, how I handled them, how I made sure they are handled correctly.
- [ ] A3. For each part: **tests that validate correctness** beyond asking AI — change parameters / problem structure and check the output matches the prediction; reduce stochasticity; isolate the first 10 steps (rounds) and look at how the quantities interact.
- [ ] A4. At least one **non-standard plot** (per part, "for each part ... implement at least one plot that is non-standard").
- [ ] A5. Directions + documentation for how to run validation and test experiments (what each test does, how it validates).
- [ ] A6. Quantitative, convincing evidence. Not unit tests / format checks; use ML reasoning to show the algorithm is correctly implemented and appropriately tuned.
- [ ] A7. Answer: "Given an additional 3 months, what other validation tests and experiments would you perform?"

## B. Submission (PDF on Canvas)
- [ ] B1. GitHub username, repository name, link to the public GitHub repo.
- [ ] B2. Instructions for how to run the code.
- [ ] B3. Labeled and formatted plots for each part.
- [ ] B4. Responses to all discussion questions.
- [ ] B5. All code in the GitHub repo (public). No raw data, no large checkpoints, no credentials.

## C. Part 1.1 — FedAvg on Federated EMNIST
- [ ] C1. Each user = one client; a client's samples = its local data. 62 classes, 28×28 images. Accuracy is the metric.
- [ ] C2. Implement FedAvg myself (standard Python packages only; no FL-specific packages). Server knows each client's sample count.
- [ ] C3. (1) Describe the class distribution of the overall dataset **and of 5 users of my choice**.
- [ ] C4. (2) Split each local dataset 80% train / 20% validation; **plot aggregated training and validation loss and accuracy vs. communication rounds**.
- [ ] C5. (3) Each round randomly select C = 10% of all clients to do local updates.
- [ ] C6. (4) Compare training and validation accuracy for different C (≤ 10%) and local epochs E.
- [ ] C7. (5) Pick good hyperparameters; evaluate the chosen model on the held-out test data; **report test accuracy**.
- [ ] C8. Model: 2-layer fully connected NN, 128 hidden units, ReLU (my interpretation: 784→128→62; state in report).
- [ ] C9. Test data not used in any part of training (my interpretation: also not for model selection).
- [ ] C10. Local data never shared among clients.

## D. Part 1.2 — Parallel clients with Ray
- [ ] D1. Use Ray (Ray Core only) to run client updates in parallel.
- [ ] D2. Each client used in a round is one instance of an Actor; the Actor does the local training.
- [ ] D3. Actors only for the clients selected in that round (memory overhead) — create per round, destroy after.
- [ ] D4. Sample **4 clients per round**; allocate resources to run them in parallel.
- [ ] D5. Each client uses ≤ 1 CPU and ≤ 1 GPU.
- [ ] D6. Plot aggregated training and validation loss and accuracy vs. rounds; report test accuracy.
- [ ] D7. Same model (784→128→62, ReLU).
- [ ] D8. (Learn Ray basics — nothing to hand in, but the report should show I understand Actors/resources.)

## E. Part 2 — Differential privacy (Laplace mechanism on the input data)
- [ ] E1. X′ = X + ε, ε is 28×28, each entry i.i.d. Laplace(0, b), density 1/(2b)·exp(−|x|/b).
- [ ] E2. X′ is used for the local training at each client.
- [ ] E3. (1) FedAvg, same model, C = 10%, on perturbed data: **plot aggregated training and validation accuracy vs. rounds**; evaluate on held-out test data; report test accuracy.
- [ ] E4. (2) Several noise scales: **plot of final training accuracy and test accuracy (y) vs. noise scale b (x)**.
- [ ] E5. (3) Describe the relationship between b and training/test accuracy; **choose a b** that protects privacy while keeping quality; justify briefly.
- [ ] E6. Code on GitHub, answers + plots in the PDF.

## F. Grading weights (for effort allocation)
Implementation 5 · Plots + discussion 10 · **Edge cases and tests 75** · Report formatting/readability 10.

## G. My own (user) requirements, not in the handout
- [ ] G1. CUDA enforced for training/eval (`--allow-cpu` only for local smoke tests); one GPU via `CUDA_VISIBLE_DEVICES`.
- [ ] G2. Aggregation weights sum to 1 over selected clients (checked every round).
- [ ] G3. Aggregated metrics are those of the GLOBAL model.
- [ ] G4. Seeds → reproducible runs; several seeds + variance where it matters.
- [ ] G5. FedAvg(C=1, E=1, full batch) == one centralized full-batch GD step, to floating-point precision.
- [ ] G6. Ray run == sequential run with the same seeds (sort by client id before averaging).
- [ ] G7. b = 0 reproduces the no-noise run.
- [ ] G8. Injected noise has Laplace(0, b) statistics (std √2·b).
- [ ] G9. Noise added once per client dataset (not every epoch) — justified.
- [ ] G10. Clip / no clip / invert decision for X′ (background = 1.0), justified and measured.
- [ ] G11. Val splits missing classes; C·K not an integer; centralized + local-only bounds; IID vs non-IID; ~6% majority baseline; first-10-rounds trace; formal ε per pixel vs per image.
- [ ] G12. Duplicates (83 train pairs, 18 train/test overlaps) investigated, decision documented.
- [ ] G13. Public repo `weicheng998/mlds490-assignment3`; README with exact commands for every experiment and test, what each checks, expected result.
- [ ] G14. Report: first person, plain, tentative interpretation, exact numbers; every number from `results/summary.json`.

## Final check
(filled in at the end)
