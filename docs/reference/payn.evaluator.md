## Evaluation (`payn.Evaluation.Evaluator`)

This class provides specialized metrics to assess the quality of the reliable negative identification process. This is possible due to the use of fully labelled HTE datasets as a ground truth. Since the primary goal of the framework is to construct a balanced training set, standard classification accuracy is insufficient. This module implements negative specific metrics and confusion matrices.

* **Negative-Specific Metrics:** Isolates the subset of data that the model has labeled as reliable negatives and computes negative Precision and negative Recall.
    * **Negative Precision** measures the purity of the negative set (i.e., *How many of the identified negatives are actually negative?*). High negative precision is crucial to prevent the introduction of noise through latent positives.
    * **Negative Recall** measures the coverage (i.e., *What fraction of all true negatives did we successfully find?*).
* **Undecisive Analysis:** The module tracks the volume of undecisive data points—those discarded because their probabilities fell into the zone between the reliable negatives and the known positives.
* **Safety Checks:** The evaluator automatically flags discrepancies, such as "Missed Negatives" (true negatives that were lost during processing) or index mismatches between the input and output dataframes.

::: payn.Evaluation.Evaluator