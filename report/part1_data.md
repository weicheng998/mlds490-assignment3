
# Looking at the data (Part 1.1, question 1)

## What is in the files, and the class distribution

The training file has 100 dictionaries, one per user (client). The images come as a Python *list* of 28×28 arrays and so do the labels, so I turn both into arrays first. The test file is one pooled set. Here is what I counted with `python -m fedl.datastats`.

| | |
|---|---|
| train images | {{data|n_train:,}} over {{data|n_clients}} users: {{data|per_client_min}} to {{data|per_client_max}} per user (median {{data|per_client_median:.0f}}) |
| test images | {{data|n_test:,}}, all {{data|n_classes_test}} classes present |
| pixels | in [{{data|pixel_min:.0f}}, {{data|pixel_max:.0f}}]; {{data|frac_pixels_eq_1:.1%}} of all pixels are exactly 1.0 (white background), ink is near 0 |
| classes | 62 (labels 0–9 digits, 10–35 upper case, 36–61 lower case, the LEAF order): {{data|frac_digits:.1%}} digits, {{data|frac_upper:.1%}} upper case, {{data|frac_lower:.1%}} lower case |
| most frequent class | "{{data|majority_class}}" with {{data|majority_frac_train:.2%}} of train and {{data|majority_frac_test:.2%}} of test, so always guessing it gives about 6% |
| rarest class | "{{data|rarest_class}}" with {{data|rarest_count}} train images |
| classes per user | {{data|classes_per_client_min}} to {{data|classes_per_client_max}} (median {{data|classes_per_client_median:.0f}}) |
| label shift between users | median total-variation distance between a user's label distribution and the overall one: {{data|tv_client_to_overall_median:.2f}} (train vs test overall: {{data|tv_train_test:.3f}}) |

![**Class distribution** of the whole training set (top) and of 5 users I picked on purpose: the smallest user, the largest, the one with the fewest classes, the one with the most classes, and a median-size user. Colours: digits, upper case, lower case. Dashed line: uniform 1/62.](../results/figures/data_class_dist.png){width=95%}

The classes are far from balanced. Digits are about 30% of the data even though they are only 10 of the 62 classes, so each digit gets about 3%, while the average letter gets about 1.3%. A few letters beat every digit: "O" (5.8%), "e" (5.3%), "S" (5.1%), "l" (5.0%) and "t" (4.2%). I don't know why; maybe it comes from the forms people filled in. The rarest class is "{{data|rarest_class}}".

The five users show that the data is **not IID**, but mostly in a mild way. The smallest user (25) has only {{data|users|25|n}} images; {{data|users|25|frac_digits:.0%}} of them are digits and it has {{data|users|25|n_classes}} classes. User 36 writes almost no lower-case letters ({{data|users|36|frac_lower:.0%}}) and has only {{data|users|36|n_classes}} classes. The big users (67, 63) look close to the overall picture (TV distance {{data|users|67|tv_to_overall:.2f}} and {{data|users|63|tv_to_overall:.2f}}). People also have different handwriting, which a histogram can't show. I suspect that matters more here, but I didn't run an experiment that separates the two (Section 3.6 changes both at once).

![Left: images per user. Middle: classes per user. Right: classes per user in the 80% train and 20% val split.](../results/figures/data_sizes.png){width=92%}

## Duplicate images (edge case)

I hashed every image and found **{{data|dup_groups}} pairs of exact duplicates** in the training data. Both copies always have the same label:

* **{{data|dup_adjacent_same_client}} pairs are two consecutive images of the same user** (index *i* and *i*+1), one
  pair in each of {{data|dup_adjacent_same_client}} users. That is too regular for someone writing the same character twice,
  so my guess is that it comes from how the subset was made.
* **{{data|dup_cross_client}} pairs are shared between users 82 and 83.**
* **{{data|test_in_train}} test images are exact copies of a training image** (same label), spread over {{data|test_in_train}} different users.

![Some duplicate pairs. Top row: the copy I keep. Bottom row: the copy I remove. Columns 5–6 are the pairs shared by users 82 and 83.](../results/figures/data_duplicates.png){width=85%}

What I did about it:

1. *I removed the second copy of every pair before the 80/20 split* ({{data|removed_by_dedup}} images removed, {{data|n_after_dedup:,}} left). Otherwise one copy could end up in a user's training data and the other in their validation data. I expected about 81·2·0.8·0.2 ≈ 26 of those, and for them the validation score would just measure memory. Section 3.5 tests whether this matters. It also takes care of the 2 pairs shared by two users.
2. *I left the test set alone.* Changing it would mean using the test data to make a decision. The overlap is only {{data|test_in_train}}/{{data|n_test:,}} = 0.5% of it, so it can move the test accuracy by at most 0.5 points. I also report the accuracy on the 3,603 test images that don't appear in training.

## The 80/20 split (edge cases)

I split each user's data at random, 80% train and 20% validation (`n_val = round(0.2·n_k)`), with the same seed for every run. That
gives {{data|n_train_split:,}} train and {{data|n_val_split:,}} validation images.

* **Some classes are missing from a user's validation split.** A user's val split has only {{data|val_classes_per_client_min}}–{{data|val_classes_per_client_max}} classes (median {{data|val_classes_per_client_median:.0f}}). For {{data|clients_with_val_class_missing_from_train}} of 100 users there is a val image whose class isn't in their own training data ({{data|frac_val_images_class_unseen_locally:.1%}} of all val images). I can't stratify, because users often wrote a class only once. I think it's fine for FedAvg, since all val splits **together** contain all {{data|pooled_val_classes}} classes (at least {{data|pooled_val_min_count}} images each) and their label mix is close to the training one (TV distance {{data|tv_pooled_train_val:.3f}}). It does hurt the *local-only* baseline (Section 3.4), because nobody can predict a class they never saw. For per-class accuracy, a class with no examples counts as "undefined", not as 0.
* **Small users.** The smallest user has {{data|per_client_min}} images (117 after removing its duplicate), so 94 for training and 23 for validation. Its own val accuracy is very noisy, so I only make decisions with the numbers over all users.
