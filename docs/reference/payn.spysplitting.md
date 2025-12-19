## Spy injection and PU generation (`payn.Splitting.SpySplitting`)

Transforms the standard fully labeled dataset (Positive/Negative) into a Positive-Unlabeled (PU) format suitable for the Spy technique. It simulates a scenario where only a subset of positives are known, and the rest are hidden within a pool of unlabeled data.



Two different PU partitioning strategies are implemented:

* **Controlled Ratio** (`split_data_with_controlled_PU_ratio`): Enforces a strict ratio between known positives and the unlabeled pool by partitioning the dataset and discarding excess negatives. This allows for controlled experimentation on the impact of class imbalance. This partitioning is the default within this work.
* **Original Ratio** (`split_data_with_original_PU_ratio`): Preserves all negative data and mixes in a calculated subset of positives to achieve a target "unlabeled positive concentration".
* **Spy Infiltration:** A user-defined fraction (`spy_rate`, typically 15-20%) of the known positive training set is randomly sampled (deterministically via `random_state`) and moved into the Unlabeled set.

These "Spies" have their labels changed to 0 (Negative, `s = 0`) within the model training context but retain their metadata role as unlabeled spy (`y = 1`). They serve as anchors: since the model should have classified them as positive, their predicted probability distribution helps identify other hidden positives and therefore the calculation of a new threshold.

::: payn.Splitting.spysplitting.SpySplitting
