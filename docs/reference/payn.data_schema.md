## Data Schema & Integrity Verification (`payn.DataSchema.DataSchema`)

Serves as a template for data structures within the pipeline. It dynamically creates the expected schema (column names for features, metadata, and labels) based on the configuration files provided by the user and decouples the code from specific column names in the dataset.

* **Dynamic Validation:** The `validate_dataframe` function enforces schema compliance at runtime, ensuring that required columns (derived from `config.yaml`) are present before computationally expensive operations begin.
* **Modes:** Distinguishes between training mode (requires ground truth labels) and inference mode (relaxed constraints).
* **Leakage Prevention:** The `verify_no_leakage` and `validate_split_integrity` utilities enforce strict index-based checks. They mathematically verify that training, validation, and test sets share no overlapping indices (data leakage) and that the union of split indices exactly matches the input dataset (data conservation).

::: payn.DataSchema.DataSchema