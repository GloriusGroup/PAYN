## Configuration Management

Centralized configuration management is employed to ensure that experimental conditions are explicitly defined and reproducible. PAYN utilizes a hierarchical configuration file (*YAML* or *JSON*) ensure all experimental conditions—from data paths to hyperparameter search spaces—are explicitly defined and version-controllable.

### Loading Configuration (`payn.ConfigLoader.ConfigLoader`)

The `ConfigLoader` module serves as the primary interface for state initialization.

* **File Parsing:** It handles the ingestion of static configuration files, supporting both *YAML* and *JSON* formats with automatic type inference.
* **Type Safety:** The loader parses the raw input into structured Python dictionaries, acting as the single source for experimental parameters.
* **Instantiation Factory:** Key classes (e.g., `Featurisation`, `Optimisation`) implement a `from_config` class method. This "Config-as-Code" pattern decouples the class logic from the configuration structure, allowing classes to be instantiated programmatically during testing while remaining easily properly configured by the global `config` during production runs.

::: payn.ConfigLoader.configloader.ConfigLoader

### ArgParser for CLI / Slurm (`payn.ConfigLoader.ConfigArgParser`)

To facilitate high-throughput computing (HTC) and integration with workload managers (e.g., Slurm), the `ConfigArgParser` module enables dynamic runtime modification of the configuration.

* **Dynamic Argument Generation:** The module recursively traverses the loaded configuration dictionary and automatically generates a corresponding command-line interface (CLI) argument for every parameter (e.g., nested keys like `spy_model.eval_metric` are mapped to flags like `--spy_model_eval_metric`).
* **Runtime Overrides:** This allows specific parameters to be modified for individual jobs within a batch array without altering the source configuration file, ensuring that the base experimental structure remains constant while variables (e.g., hyperparameters) can be altered.
* **Provenance:** All CLI overrides are logged explicitly at the start of the run to ensure the exact set of parameters used for a specific job can be reconstructed.

::: payn.ConfigLoader.configArgParser.ConfigArgParser
