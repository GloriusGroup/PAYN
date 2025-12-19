## Yield prediction Regression Model (`payn.RegModel.RegModel`)

Wraps a `CatBoostRegressor`. Selected for its native handling of categorical features and robust performance on tabular chemical data without extensive preprocessing. Other model architectures are applicable here as well.

* **Parallelisation:** Automatically detects SLURM cluster environments (`SLURM_CPUS_PER_TASK`) to adjust thread counts (`thread_count`), ensuring optimal resource usage while defaulting to single-threaded execution locally for maximum safety.
* **Determinism:** Random seeds are propagated strictly from the global config to the CatBoost engine (`random_state`).
* **Logging:** `RegModel` is tightly coupled with the `payn.Logging` system. It automatically logs hyperparameters, trained model artifacts, and evaluation metrics (on test sets) to MLflow run immediately after training.

::: payn.RegModel.RegModel