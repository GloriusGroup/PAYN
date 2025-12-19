## Hyperparameter Optimization (`payn.Optimization.Optimization`)

The `payn.Optimization` module provides a unified interface for hyperparameter tuning, supporting both `CatBoostClassifier` and `CatBoostRegressor` architectures. It ensures consistent model evaluation by wrapping the training logic and enforcing reproducibility constraints across different optimization strategies.

* **Search Space:** The search space is dynamically constructed based on the user configuration (`config.yaml`). The module supports a wide range of CatBoost parameters, including `learning_rate` (log-uniform distribution), `depth` (integer), `iterations` (integer), and multiple additional structural parameters (`grow_policy`, `subsample`, `colsample_bylevel`, `min_data_in_leaf`, `one_hot_max_size`, `max_bin`, and `l2_leaf_reg`). By default, in this work `depth` and `learning_rate` were optimized with an early stopping within 1000 iterations.
* **Metric-Aware Directionality:** The module automatically maps the chosen evaluation metric (e.g., RMSE, Logloss, F1, MCC) to the appropriate optimization direction (minimize or maximize) using an internal `eval_direction_dict`. This ensures that the objective function correctly rewards or penalizes trial outcomes without manual intervention.
::: payn.Optimization.Optimization

### Bayesian Optimization (`payn.Optimization.BayesianOptimization`)

This strategy integrates the Optuna framework to perform efficient exploration of high-dimensional hyperparameter spaces.

* **Tree-structured Parzen Estimator (TPE):** The optimization utilizes a TPE sampler, which models the probability of hyperparameter values given past results. This allows for significantly more efficient traversal of the search space compared to random or grid search methods. In this study, Bayesian Optimization was configured with 50 iterations by default, demonstrating convergence for both SpyModel and Regression tasks.
* **Reproducibility:** The `TPESampler` is explicitly instantiated with a fixed global `random_state`. This guarantees that the sequence of hyperparameter suggestions is deterministic across experimental runs, eliminating variability caused by the stochastic nature of the sampling process.

::: payn.Optimization.BayesianOptimization

### Grid Optimization (`payn.Optimization.GridOptimization`)

This strategy implements a combinatorial search over a manually defined grid of hyperparameter values.

* **Combinatorial Search Space:** The module generates every possible combination of the provided parameter lists using Cartesian products (`itertools.product`). This ensures that the global optimum within the defined discrete space is found, provided the grid resolution is sufficient.
* **Deterministic Execution:** Unlike stochastic search methods, Grid Optimization is inherently deterministic.
* **Use Case:** While computationally more expensive than Bayesian methods for high-dimensional spaces, this strategy serves as a robust baseline for validating the stability of specific hyperparameters (e.g., `depth` or `learning_rate`) in isolation.

::: payn.Optimization.GridOptimization