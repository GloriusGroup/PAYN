# Augmentation Models

This module contains the core logic for the PU learning process: the Spy Model classifier and the decision engine for identifying reliable negatives.

## Spy Model (`payn.AugmentationModels.SpyModel.SpyModel`)

Wraps a `CatBoostClassifier`. Selected for its native handling of categorical features and robust performance on tabular chemical data without extensive preprocessing. Other model architectures are applicable here as well, but a class probability score must be calculable or estimable.

The spy model is trained on the `spy_infused_training_data` (from `payn.SpySplitting`) to distinguish between "known positives" (`s = 1`) and "unlabeled/spy Mixture" (`s = 0`).

* **Categorical Handling:** The model automatically detects categorical features (e.g., specific bit positions or metadata tags) appended to the end of the feature vector, optimizing the split strategy for mixed data types.
* **Parallelisation:** Automatically detects SLURM cluster environments (`SLURM_CPUS_PER_TASK`) to adjust thread counts (`thread_count`), ensuring optimal resource usage while defaulting to single-threaded execution locally for maximum safety.
* **Determinism:** Random seeds are propagated strictly from the global config to the CatBoost engine (`random_state`).
* **Logging:** `SpyModel` is tightly coupled with the `payn.Logging` system. It automatically logs hyperparameters, trained model artifacts, and evaluation metrics (on test sets) to MLflow run immediately after training.

::: payn.AugmentationModels.SpyModel.SpyModel

## Reliable Negative Identification (`payn.AugmentationModels.SpyModel.augmen_negative_identifier`)

This module is the decision-making engine of the PU learning workflow. It leverages the trained Spy Model to filter the unlabeled dataset, identifying a subset of reliable negatives that are statistically distinct from the positive class.

* **Dynamic Thresholding:** Instead of using a fixed probability threshold (e.g., 0.5), the module calculates a dynamic cutoff based on the probability distribution of the spies within the unlabeled datapoints (known positives injected into the unlabeled set). A user-defined `spy_tolerance` (default 5%) sets the threshold such that 95% of the spies are correctly recognized as positive by the model. This ensures that the identified negatives are unlikely to be latent positives. Unlabeled data points scoring below this threshold are classified as reliable negatives.
* **Classification:** The module segments the unlabeled data into three distinct categories:
    1. **Known Positives:** Original true positives and recovered spies.
    2. **Reliable Negatives:** Unlabeled data points with predicted probabilities below the calculated threshold. These form the clean negative set for downstream applications such as Regression model training.
    3. **Undecisives:** Unlabeled data points with probabilities above the threshold but not labeled as positive. These are discarded to prevent "noisy negatives".

::: payn.AugmentationModels.SpyModel.augmen_negative_identifier