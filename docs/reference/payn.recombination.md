## Data Recombination (`payn.Recombination.DataRecombination`)

This class constructs the final balanced datasets required for downstream tasks, for example yield prediction regression. It merges the verified positive examples with the reliable negative examples identified in the previous step, ensuring the correct assignment of target labels.

* **Yield Assignment:** Known positives retain their experimentally measured yield values (e.g., 20% to 100%) from the original HTE dataset. Augmented negatives are assigned a synthetic yield value (defaulting to `0.0%`) to represent reaction failure.
* **Baseline Comparison:** To validate the efficacy of the Spy-based filtering, the module also generates a naïve baseline dataset via `generate_unlabeled_as_negative_set`. In this baseline, all unlabeled data points are treated as negatives (assigned 0% yield), regardless of their actual likelihood of being latent positives. Comparing the regression performance on the "Augmented" vs. "Naïve" datasets directly quantifies the value added by the PU learning step. Since training on known positives usually outperformed this approach, we selected the “positives-only” as a comparison for our spy PU approach.
* **Integrity Validation:** Before returning the recombined dataset, the module triggers `validate_split_integrity`. This ensures that the concatenation process has not inadvertently dropped rows or introduced duplicates, preserving the total sample count across the workflow.

::: payn.Recombination.DataRecombination