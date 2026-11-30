
# Data (Part 1.1, question 1)

## What is in the files

`train_data.npy` is an object array of 100 dictionaries, one per user (client). `images` is a Python *list* of
28×28 float32 arrays and `labels` a list of int32, so I convert both to arrays when loading. `test_data.npy[0]`
holds the pooled held-out test set. I checked the numbers below myself with `python -m fedl.datastats`.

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

**Description.** Overall, the classes are far from uniform. Digits are about 30% of the data although they are
only 10 of the 62 classes, so each digit is about 3% of the data, while the average letter is about 1.3%.
A few letters are much more frequent than any digit: "O" (5.8%), "e" (5.3%), "S" (5.1%), "l" (5.0%) and "t" (4.2%).
I do not know why; my guess is that it comes from the forms the writers filled in. The rarest class is "{{data|rarest_class}}".
The five users show that the federated split is **not IID**, but mostly in a mild way. The
smallest user (25) has only {{data|users|25|n}} images; {{data|users|25|frac_digits:.0%}} of them are digits and it has
{{data|users|25|n_classes}} classes. User 36 writes almost no lower-case letters ({{data|users|36|frac_lower:.0%}}) and has only
{{data|users|36|n_classes}} classes. The large users (67, 63) are close to the overall distribution (TV distance
{{data|users|67|tv_to_overall:.2f}} and {{data|users|63|tv_to_overall:.2f}}). Besides label skew, each user has their
own handwriting style (feature skew), which the histograms cannot show. I think this is the more important kind
of non-IID-ness for this data set, but I did not run an experiment that separates the two (Section 3.6 changes both at once).

![Left: images per user. Middle: classes per user. Right: classes per user in the 80% train and 20% val split.](../results/figures/data_sizes.png){width=92%}

## Duplicates and train/test overlap (edge case)

I hashed every image. There are **{{data|dup_groups}} pairs of exact duplicates** in the training data (no larger
groups), and all pairs have the same label in both copies:

* **{{data|dup_adjacent_same_client}} pairs are two consecutive images of the same user** (index *i* and *i*+1), one
  pair in each of {{data|dup_adjacent_same_client}} users. This regular pattern makes me think it is an artefact of how the
  subset was cut, not a person writing the same character twice — but this is only a guess.
* **{{data|dup_cross_client}} pairs are shared between users 82 and 83.**
* **{{data|test_in_train}} test images are exact copies of a training image** (same label), spread over {{data|test_in_train}} different users.

![Some duplicate pairs. Top row: the copy I keep. Bottom row: the copy I remove. Columns 5–6 are the pairs shared by users 82 and 83.](../results/figures/data_duplicates.png){width=85%}

**What I did and why.**

1. *Remove the second copy of every duplicate before the 80/20 split* (keep the first occurrence in user order;
   {{data|removed_by_dedup}} images removed, {{data|n_after_dedup:,}} left). If I kept them, a pair could land on both
   sides of a user's split: with 81 within-user pairs and an 80/20 split I expected about
   81·2·0.8·0.2 ≈ 26 such pairs, and then the validation set would partly measure memorisation. The `dup_leak`
   test in Section 3.5 measures this effect directly. Removing duplicates globally also covers the 2 cross-user
   pairs (otherwise one copy could be in user 82's training data and the other in user 83's validation data).
2. *Keep the test set as given.* Changing the test set would mean using the test data to make a data decision,
   and the 18 overlaps are only {{data|test_in_train}}/{{data|n_test:,}} = 0.5% of it, so they can change the test
   accuracy by at most 0.5 points. Instead I report the test accuracy also on the
   3,603 test images that do not appear in the training data.

## The 80/20 split (edge cases)

Each user's de-duplicated data is split at random into 80% train and 20% validation, `n_val = round(0.2·n_k)`,
with a fixed seed that is the same for every run (the split is part of the problem, not of the experiment). This
gives {{data|n_train_split:,}} train and {{data|n_val_split:,}} validation images.

* **Validation splits miss classes.** A user's val split has only {{data|val_classes_per_client_min}}–{{data|val_classes_per_client_max}}
  classes (median {{data|val_classes_per_client_median:.0f}}), and {{data|clients_with_val_class_missing_from_train}} of 100 users have a
  val image whose class does not occur in their own train split
  ({{data|frac_val_images_class_unseen_locally:.1%}} of all val images). Stratifying is impossible for the many classes that a user
  wrote only once. I think this is fine for FedAvg because the **aggregated** validation set (the union of all
  val splits) contains all {{data|pooled_val_classes}} classes (at least {{data|pooled_val_min_count}} images each) and its label
  distribution is close to the training one (TV distance {{data|tv_pooled_train_val:.3f}}). It does matter for the
  *local-only* baseline (Section 3.4): a user can never predict a class it has not seen. When I compute per-class
  accuracy, classes with no examples give "undefined" (None), not 0.
* **Small users.** The smallest user has {{data|per_client_min}} images (117 after removing its duplicate), so 94 train and 23 val. Its val accuracy is very noisy, which is another reason I only use aggregated (sample-weighted) metrics for decisions.
