
# What I would do with three more months

Roughly in the order of what I'd learn most from:

1. **Tune everything together, with more seeds.** I tuned lr first (at $E=5$) and then $C$ and $E$, and later lr = 1.0 looked slightly better at $E=1$ on validation (not on test). The clipping experiment also showed me how much an untuned lr can change a conclusion. I'd search lr, $E$, $B$ and the number of rounds together, with at least 5 seeds and a paired statistical test, to see which of my 0.3–0.5-point differences are real. For large $b$ I'd also train longer, since those runs use a tiny lr and probably weren't finished after 1000 rounds.
2. **Find out why a large $E$ ends lower.** Is it overfitting or client drift? I'd try weight decay or dropout for the first, and FedProx for the second. I'd also mix the IID and extreme splits step by step and see how the drift grows.
3. **Attack the model in more realistic ways.** My attacker already knows all the clean images. I'd try membership inference on the trained model, and a network trained on public EMNIST that tries to remove the noise. I'd also compare with DP-SGD, which adds noise to the updates. I suspect it gives better accuracy for the same ε, but I haven't measured it.
4. **Help the model live with the noise.** It memorises the noise at moderate $b$ (training accuracy 1.0). Smoothing the noisy images first wouldn't cost any privacy, and a smaller network or extra simulated noise might help too. I'd also look for a better way to pick the lr without clean data, since mine picked badly for $b\geq0.3$.
5. **Give Ray something harder to do.** With a bigger model I could measure when running in parallel starts to pay off. I'd also test what happens when an actor crashes or is slow, use more than one GPU, and see what keeping actors alive would save.
6. **Look at the data more.** I only looked for exact copies, so I'd look for near-copies and wrong labels too (the classes with 4–15% accuracy are the first place to check). And I'd hold out some *users* completely, to see how well the model reads handwriting from people it has never seen. I think that's the more realistic question.
