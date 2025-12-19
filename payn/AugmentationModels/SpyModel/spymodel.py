from catboost import CatBoostClassifier, Pool
from typing import Dict, Optional, Any, List, Union
import pandas as pd
from payn.Logging.logging import Logger
from payn.Utility.callbacks import MLflowCatBoostCallback
import os


class SpyModel:
    """
       SpyModel encapsulates the CatBoostClassifier used in the Spy-based learning step.

    Attributes:
        config_key (str): The key in the config dict relevant to SpyModel.
        logger (Optional[Logger]): Logger instance for logging model training and evaluation.
        fold_index (int): Index of the current fold (for cross-validation purposes).
        random_state (int): Random seed.
        eval_metric (str): Evaluation metric to use.
        verbose (int): Verbosity level.
        model (Optional[CatBoostClassifier]): The trained CatBoost model.
        feature_column_name (Optional[str]): Column name containing feature vectors.
        training_target_column_name (Optional[str]): Target column name for training data.
        validation_target_column_name (Optional[str]): Target column name for validation data.
        metrics_list (Optional[List[str]]): List of additional metrics to evaluate.
        categorical_column_indices (List[int]): Indices of features identified as categorical.
    """

    config_key = "spy_model"

    def __init__(self, eval_metric: str, random_state: int, verbose: int, fold_index: int = 1, logger: Optional[Logger] = None,
                 feature_column_name: str = None, training_target_column_name: str = None, validation_target_column_name: str = None,
                 metrics_list: Optional[List[str]] = None, categorical_column_indices: Optional[List[int]] = None):
        """
        Initialize the SpyModel class.

        You can either pass a config dict via the alternative constructor `from_config` or pass parameters explicitly.

        Args:
            eval_metric (str): Metric for evaluation of model performance.
            random_state (int): Random seed.
            verbose (int): Verbosity level for CatBoost output.
            fold_index (int, optional): Index of the current fold. Defaults to 1.
            logger (Logger, optional): Logger instance for logging.
            feature_column_name (str, optional): Column name containing feature vectors.
            training_target_column_name (str, optional): Target column name for training data.
            validation_target_column_name (str, optional): Target column name for validation data.
            metrics_list (List[str], optional): List of metrics to evaluate.
            categorical_column_indices (List[int], optional): Indices of features that are categorical.
        """

        self.eval_metric = eval_metric
        self.random_state = random_state
        self.fold_index = fold_index
        self.verbose = verbose
        self.logger = logger
        self.model: Optional[CatBoostClassifier] = None

        # Optional parameters for training; if not provided, they can be set later.
        self.feature_column_name = feature_column_name
        self.training_target_column_name = training_target_column_name
        self.validation_target_column_name = validation_target_column_name
        self.metrics_list = metrics_list
        self.categorical_column_indices = categorical_column_indices or []



    @classmethod
    def from_config(cls, config: Dict[str, Any], logger: Optional[Logger] = None, fold_index: int = 1) -> "SpyModel":
        """
        Alternative constructor that creates a SpyModel instance from a config object.

        Args:
            config (dict): Configuration dictionary.
            logger (Logger, optional): Logger instance.
            fold_index (int): Current fold index.

        Returns:
            SpyModel: An instance of SpyModel with parameters extracted from the config.
        """
        return cls(
            logger=logger,
            fold_index=fold_index,
            random_state = config["general"]["random_seed"],
            eval_metric = config["spy_model"]["eval_metric"],
            verbose = config["general"]["verbose"],
            feature_column_name=config["featurisation"]["combined_features_column_name"],
            training_target_column_name=config["spy_model"]["training_target_column_name"],
            validation_target_column_name=config["spy_model"]["validation_target_column_name"],
            metrics_list = config["spy_model"]["all_metrics"]
        )

    def _prepare_pool(self, data: pd.DataFrame, label_column: Optional[str], feature_column: str) -> Pool:
        """
        Prepare a CatBoost Pool from the dataset.

        Args:
            data (pd.DataFrame): Dataset containing features and target labels.
            label_column (str, optional): Column name for target labels. If None, pool is created without labels.
            feature_column (str): Column name for features.

        Returns:
            Pool: A CatBoost Pool object.

        Raises:
            ValueError: If pool preparation fails.
        """
        try:
            # Expand the list of features into a DataFrame
            pool_data = pd.DataFrame(data[feature_column].to_list())

            # Dynamically infer and store categorical indices if not already set.
            # Warning: Assumes categorical features are appended at the END of the vector.
            if not hasattr(self, "categorical_column_indices") or not self.categorical_column_indices:
                row_sample = data[feature_column].iloc[0]
                cat_count = sum(isinstance(v, str) for v in reversed(row_sample))
                self.categorical_column_indices = list(range(len(row_sample) - cat_count, len(row_sample)))

            return Pool(
                data=pool_data,
                label=data[label_column] if label_column is not None else None,
                cat_features=self.categorical_column_indices
            )

        except Exception as e:
            raise ValueError(f"Error preparing CatBoost Pool: {e}")


    def train(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        test_data: Optional[pd.DataFrame] = None,
        feature_column: Optional[str] = None,
        training_label_column: Optional[str] = None,
        validation_label_column: Optional[str] = None,
        **kwargs: Any
    ) -> CatBoostClassifier:
        """
        Train the Spy model on the given datasets.

        Args:
            train_data (pd.DataFrame): Training dataset with features and target labels.
            val_data (pd.DataFrame): Validation dataset for monitoring training progress.
            test_data (Optional[pd.DataFrame]): Optional test dataset for evaluation (default: None).
            feature_column (Optional[str]): Column name for features.
            training_label_column (Optional[str]): Column name for target labels in training data.
            validation_label_column (Optional[str]): Column name for target labels in validation data.
            **kwargs: Additional hyperparameters (overriding defaults).

        Returns:
            CatBoostClassifier: Trained CatBoost model.
        """
        feature_column = feature_column or self.feature_column_name
        training_label_column = training_label_column or self.training_target_column_name
        validation_label_column = validation_label_column or self.validation_target_column_name

        if isinstance(test_data, pd.DataFrame):
            test_label_column = validation_label_column
            test_pool = self._prepare_pool(test_data, test_label_column, feature_column)


        train_pool = self._prepare_pool(train_data, training_label_column, feature_column)
        val_pool = self._prepare_pool(val_data, validation_label_column, feature_column)

        # Support for slurm multi-threading
        n_threads = int(os.getenv("SLURM_CPUS_PER_TASK", -1)) # 1

        # Combine default parameters with kwargs (kwargs take precedence)
        combined_params = {
            "random_state": self.random_state,
            "eval_metric": self.eval_metric,
            "verbose": self.verbose,
            "thread_count": n_threads,
            **kwargs,  # Override defaults with values from kwargs
        }

        # Define CatBoost model
        self.model = CatBoostClassifier(**combined_params)

        # Log user-provided and default hyperparameters
        if self.logger:
            self.logger.log_model_hyperparameters(self.model, **combined_params)

        # Create the MLflow callback
        # mlflow_callback = MLflowCatBoostCallback(eval_metric=self.eval_metric, logger=self.logger)

        # Train the model
        self.model.fit(train_pool, eval_set=val_pool, use_best_model=True) # , callbacks=[mlflow_callback]

        # Log the trained model and evaluation results
        if self.logger:
            self.logger.log_model(self.model, f"spy_model_fold_{self.fold_index}")
            # Log additional model attributes
            self.logger.log_model_attributes(self.model)
            if isinstance(test_data, pd.DataFrame):
                test_results = self.evaluate(test_pool)
                self.logger.log_evaluation_metrics(test_results)

        return self.model

    def evaluate(self, test_pool: Pool) -> Dict[str, Any]:
        """
        Evaluate the trained model on a test dataset.

        Args:
            test_pool (Pool): Catboost Pool containing test features and labels.

        Returns:
            Dict[str, Any]: Dictionary of evaluation metrics.

        Raises:
            ValueError: If the model has not been trained yet.
        """
        if not self.model:
            raise ValueError("Model has not been trained yet. Call `train` before evaluating.")

        eval_results = self.model.eval_metrics(
            data=test_pool,
            metrics=self.metrics_list
        )
        return eval_results

    def predict(self, data: pd.DataFrame, feature_column: Optional[str] = None) -> pd.Series:
        """
        Make predictions using the trained Spy model.

        Args:
            data (pd.DataFrame): Dataset containing features for prediction.
            feature_column (str, optional): Column name for features.

        Returns:
            pd.Series: Predicted labels or probabilities.
        """
        feature_column = feature_column or self.feature_column_name
        if not self.model:
            raise ValueError("Model has not been trained yet. Call `train` before making predictions.")

        data_pool = self._prepare_pool(data, label_column=None, feature_column=feature_column)
        return pd.Series(self.model.predict(data_pool))