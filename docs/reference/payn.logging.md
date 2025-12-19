## Logging (`payn.Logging.Logger`)

Serves as the centralized logging of the pipeline, interfacing directly with MLflow and Optuna to ensure full experiment reproducibility and transparency. It abstracts the complexity of artifact serialization (DataFrames to CSV buffers) and hyperparameter tracking.

* **Parameter Logging:** The `log_model_hyperparameters` function differentiates between user-defined overrides and model defaults, logging both (defaults prefixed with `config_`) to clarify exactly which parameters drove the model's behavior.
* **Artifact Serialization:** Utilizes `StringIO` buffers to log pandas DataFrames directly to MLflow without creating intermediate temporary files on disk, reducing I/O overhead and filesystem clutter.
* **Reproducibility:** Logs the exact state of the Optuna study (trials, best parameters, durations) and the resulting model attributes (feature importances, best iteration), allowing for the reconstruction of the optimization trajectory.
* **Data Snapshots:** Captures specific slices of the data at critical checkpoints (e.g., `log_spysplit_data`, `log_augmen_negatives`) to verify the correctness of the PU split logic post-execution.


::: payn.Logging.Logger