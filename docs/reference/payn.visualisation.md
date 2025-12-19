## Visualisation (`payn.Visualisation.Visualisation`)

The `payn.Visualisation` module provides a comprehensive suite of plotting tools designed to inspect data distributions and interpret hyperparameter optimization results. It also includes a robust wrapper around Optuna’s matplotlib backend to generate a complete portfolio of optimization plots automatically.



* **Yield Distribution Analysis:** The `plot_yield_bins` function generates dual-layer histograms to visualize the spread of target variables (yield). It overlays a standard frequency distribution with a color-coded classification split (Positive vs. Negative) based on a user-defined threshold. This allows for rapid visual assessment of dataset imbalance and class separability.
* **Automated Artifact Generation:** Upon completion of an optimization study, the system auto-generates key diagnostic plots, including Optimization History (convergence tracking), Hyperparameter Importance (f-ANOVA), and Parallel Coordinate plots.
* **Pairwise Interaction Analysis:** To reveal complex dependencies between hyperparameters, the module automatically iterates through all parameter pairs to generate Contour and Slice plots.
* **MLflow Integration:** When enabled, all generated plots are automatically logged as artifacts to the associated MLflow run, creating a permanent visual record of the experiment’s search phase.

::: payn.Visualisation.visualisation.Visualisation
