import optuna
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from typing import Dict, Any, Optional, Union, List
import mlflow
import pandas as pd
from optuna.samplers import TPESampler

from payn.Logging.logging import Logger
from payn.RegModel.regmodel import RegModel

from payn.Visualisation.visualisation import Visualisation
from payn.Utility.callbacks import MLflowCatBoostCallback
from itertools import product
import os



class Optimization:
    """
    Base class for hyperparameter optimization strategies.

    Attributes:
        target_model (Any): Instance of the model wrapper (e.g., SpyModel).
        random_state (int): Random seed for reproducibility.
        logger (Optional[Logger]): Logger instance for tracking experiments.
        feature_column_name (Optional[str]): Name of the column containing feature vectors.
        training_target_column_name (Optional[str]): Name of the training target column.
        evaluation_target_column_name (Optional[str]): Name of the evaluation target column.
        optimization_type (Optional[str]): Type of optimization ('Bayesian' or 'Grid').
        optimisation_iterations (Optional[int]): Number of optimization iterations.
        search_space (Union[List[str], Dict[str, Any], None]): Search space configuration.
        catboost_max_depth (Optional[int]): Maximum depth constraint for CatBoost.
        catboost_max_iterations (Optional[int]): Maximum iterations constraint for CatBoost.
        catboost_min_learning_rate (Optional[float]): Minimum learning rate constraint.
        catboost_max_bin (Optional[int]): Maximum bin size constraint.
    """
    def __init__(self, target_model: Any, random_state: int, logger: Optional[Logger] = None,
                 feature_column_name: Optional[str] = None, training_target_column_name: Optional[str] = None, evaluation_target_column_name: Optional[str] = None,
                 optimization_type: Optional[str] = None, optimisation_iterations: Optional[int] = None, search_space: Union[List[str], Dict[str, Any], None] = None,
                 catboost_max_depth: Optional[int] = None, catboost_max_iterations: Optional[int] = None, catboost_min_learning_rate: Optional[float] = None,
                 catboost_max_bin: Optional[int] = None, **kwargs: Any) -> None:
        """
        Initialize the Optimization class.

        Args:
            target_model (Any): Instance of the model wrapper (e.g., SpyModel).
            random_state (int): Random seed for reproducibility.
            logger (Logger, optional): Instance of Logger class for logging purposes.
            feature_column_name (str, optional): Column name of target variable.
            training_target_column_name (str, optional): Column name of target variable for training data.
            evaluation_target_column_name (str, optional): Column name of target variable for evaluation data.
            optimization_type (str, optional): Type of optimization to perform (Bayesian or Grid).
            optimisation_iterations (int, optional): Number of iterations of optimization.
            search_space (List, optional): List of hyperparameters to optimize.
            catboost_max_depth (int, optional): Maximum depth of catboost trees.
            catboost_max_iterations (int, optional): Maximum number of iterations for catboost.
            catboost_min_learning_rate (float, optional): Minimum learning rate for catboost.
            catboost_max_bin (int, optional): Maximum bin size for catboost.
            **kwargs (Any): Additional keyword arguments.
        """
        self.target_model = target_model
        self.random_state = random_state
        self.logger = logger
        # Optional parameters for classification; if not provided, they can be set later.
        self.feature_column_name = feature_column_name
        self.training_target_column_name = training_target_column_name
        self.evaluation_target_column_name = evaluation_target_column_name
        self.optimization_type = optimization_type
        self.optimisation_iterations = optimisation_iterations
        self.search_space = search_space
        self.catboost_max_depth = catboost_max_depth
        self.catboost_max_iterations = catboost_max_iterations
        self.catboost_min_learning_rate = catboost_min_learning_rate
        self.catboost_max_bin = catboost_max_bin
        self.eval_direction_dict = {
            "MAE": "minimize",
            "MSE": "minimize",
            "RMSE": "minimize",
            "R2": "maximize",
            "F1": "maximize",
            "TotalF1": "maximize",
            "Accuracy": "maximize",
            "Precision": "maximize",
            "BalancedAccuracy": "maximize",
            "Logloss": "minimize",
            "AUC": "maximize",
            "Recall": "maximize",
            "PRAUC": "maximize",
            "MCC": "maximize"
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any], target_model: Any, logger: Optional[Logger] = None, **kwargs: Any) -> "Optimization":
        """
        Alternative constructor that extracts the required parameters from a config object.

        Args:
            config (Dict[str, Any]): Configuration dictionary.
            target_model (Any): The model wrapper instance.
            logger (Logger, optional): Logger instance.
            **kwargs (Any): Additional keyword arguments.

        Returns:
            Optimization: An initialized Optimization instance.
        """
        return cls(
            target_model = target_model,
            random_state = config["general"]["random_seed"],
            logger = logger,
            feature_column_name = config["featurisation"]["combined_features_column_name"],
            training_target_column_name = config[target_model.config_key]["training_target_column_name"],
            evaluation_target_column_name = config[target_model.config_key]["validation_target_column_name"],
            optimization_type = config["optimisation"]["type"],
            optimisation_iterations = config["optimisation"]["iterations"],
            search_space = config["optimisation"]["search_space"],
            catboost_max_depth = config["catboost"]["max_depth"],
            catboost_max_iterations = config["catboost"]["max_iterations"],
            catboost_min_learning_rate = config["catboost"]["min_learning_rate"],
            catboost_max_bin = config["catboost"]["max_bin"],
            **kwargs
        )

    def _prepare_pool(self, data: pd.DataFrame,
                      feature_column_name: Optional[str] = None,
                      training_target_column_name: Optional[str] = None,
                      evaluation_target_column_name: Optional[str] = None) -> Pool:
        """
        Prepare a CatBoost Pool from the data using the specified feature and target column names.

        Args:
            data (pd.DataFrame): Dataset containing features and target labels.
            feature_column_name (str, optional): Column name for features.
            training_target_column_name (str, optional): Column name for training target.
            evaluation_target_column_name (str, optional): Column name for evaluation target.

        Returns:
            Pool: A CatBoost Pool object.

        Raises:
            ValueError: If neither training nor evaluation target column name is provided.
        """
        feature_column_name = feature_column_name or self.feature_column_name

        if training_target_column_name:
            return Pool(
                data = pd.DataFrame(data[feature_column_name].to_list()),
                label = data[training_target_column_name]
            )
        elif evaluation_target_column_name:
            return Pool(
                data =  pd.DataFrame(data[feature_column_name].to_list()),
                label = data[evaluation_target_column_name]
            )
        else:
            raise ValueError(f"No valid column name for training or evaluation provided: {training_target_column_name}, {evaluation_target_column_name}")


    def optimize(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: Optional[pd.DataFrame] = None,
                 optimization_type: Optional[str] = None, **kwargs: Any,)-> Union[CatBoostClassifier, CatBoostRegressor]:
        """
        Optimize the model using the specified optimization technique.

        Args:
            train_data (pd.DataFrame): Training dataset.
            val_data (pd.DataFrame): Validation dataset.
            test_data (pd.DataFrame, optional): Test dataset.
            optimization_type (str, optional): Override for the optimization type.

        Returns:
            Union[CatBoostClassifier, CatBoostRegressor]: The optimized model.

        Raises:
            ValueError: If the optimization type is unsupported.
        """
        optimization_type = optimization_type or self.optimization_type
        if optimization_type == "Bayesian":
            # Pass all required parameters to the BayesianOptimization subclass.
            return BayesianOptimization(
                target_model=self.target_model,
                random_state=self.random_state,
                logger=self.logger,
                feature_column_name=self.feature_column_name,
                training_target_column_name=self.training_target_column_name,
                evaluation_target_column_name=self.evaluation_target_column_name,
                optimization_type=self.optimization_type,
                optimisation_iterations=self.optimisation_iterations,
                search_space=self.search_space,
                catboost_max_depth=self.catboost_max_depth,
                catboost_max_iterations=self.catboost_max_iterations,
                catboost_min_learning_rate=self.catboost_min_learning_rate,
                catboost_max_bin=self.catboost_max_bin
            ).optimize(train_data, val_data, test_data)
        elif optimization_type == "Grid":
            return GridOptimization(
                target_model=self.target_model,
                random_state=self.random_state,
                logger=self.logger,
                feature_column_name=self.feature_column_name,
                training_target_column_name=self.training_target_column_name,
                evaluation_target_column_name=self.evaluation_target_column_name,
                optimization_type=self.optimization_type,
                optimisation_iterations=self.optimisation_iterations,
                search_space=self.search_space,
                catboost_max_depth=self.catboost_max_depth,
                catboost_max_iterations=self.catboost_max_iterations,
                catboost_min_learning_rate=self.catboost_min_learning_rate,
                catboost_max_bin=self.catboost_max_bin
            ).optimize(train_data, val_data, test_data)
        else:
            raise ValueError(f"Unsupported optimization type: {optimization_type}")

class BayesianOptimization(Optimization):
    """
    Subclass for performing Bayesian Optimization using Optuna.
    """

    def _suggest_params(self, trial: optuna.Trial, search_space: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Suggest hyperparameters based on the configuration's search space.

        Args:
            trial (optuna.Trial): The trial object used for parameter suggestions.
            search_space (List[str], optional): Override for the search space keys.

        Returns:
            Dict[str, Any]: Dictionary of suggested hyperparameters.
        """
        search_space = search_space or self.search_space
        params = {}

        # Define the search space dynamically based on config
        if "learning_rate" in search_space:
            params["learning_rate"] = trial.suggest_float(name="learning_rate", low=self.catboost_min_learning_rate, high=1, log=True)
        if "depth" in search_space:
            params["depth"] = trial.suggest_int(name="depth", low=1, high=self.catboost_max_depth)
        if "subsample" in search_space:
            params["subsample"] = trial.suggest_float(name="subsample", low=0.05, high=1.0)
        if "colsample_bylevel" in search_space:
            params["colsample_bylevel"] = trial.suggest_float(name="colsample_bylevel", low=0.05, high=1.0)
        if "min_data_in_leaf" in search_space:
            params["min_data_in_leaf"] = trial.suggest_int(name="min_data_in_leaf", low=1, high=100)
        if "l2_leaf_reg" in search_space:
            params["l2_leaf_reg"] = trial.suggest_float(name="l2_leaf_reg",low=1e-5, high=10.0, log=True)
        if "grow_policy" in search_space:
            params["grow_policy"] = trial.suggest_categorical(name="grow_policy",choices=["SymmetricTree", "Depthwise", "Lossguide"])
        if "one_hot_max_size" in search_space:
            params["one_hot_max_size"] = trial.suggest_int(name="one_hot_max_size", low=2, high=10)
        if "max_bin" in search_space:
            params["max_bin"] = trial.suggest_int("max_bin", low=2, high=self.catboost_max_bin)
        if "iterations" in search_space:
            params["iterations"] = trial.suggest_int("iterations", low=1, high=self.catboost_max_iterations)
        return params

    def objective(self, trial: optuna.Trial, train_data: pd.DataFrame, val_data: pd.DataFrame, eval_direction: str,
                  feature_column_name: Optional[str] = None, training_target_column_name: Optional[str] = None, evaluation_target_column_name: Optional[str] = None) -> float:
        """
        Objective function to optimize CatBoost hyperparameters.

        Args:
            trial (optuna.Trial): Trial object for suggestions.
            train_data (pd.DataFrame): Training dataset.
            val_data (pd.DataFrame): Validation dataset.
            eval_direction (str): Either 'minimize' or 'maximize', depending on the metric.
            feature_column_name (str, optional): Override for feature column name.
            training_target_column_name (str, optional): Override for training target column name.
            evaluation_target_column_name (str, optional): Override for evaluation target column name.

        Returns:
            float: Validation score for current hyperparameters.
        """
        with mlflow.start_run(run_name=f"Trial_{trial.number}", nested=True):
            feature_column_name = feature_column_name or self.feature_column_name
            training_target_column_name = training_target_column_name or self.training_target_column_name
            evaluation_target_column_name = evaluation_target_column_name or self.evaluation_target_column_name

            # Determine evaluation direction and corresponding penalty value.
            penalty_value = float('-inf') if eval_direction == "maximize" else float('inf')

            # Prepare the CatBoost Pool for training and validation
            train_pool = self._prepare_pool(data=train_data, feature_column_name=feature_column_name, training_target_column_name=training_target_column_name)
            val_pool = self._prepare_pool(data=val_data, feature_column_name=feature_column_name, evaluation_target_column_name=evaluation_target_column_name)

            # Support for slurm multi-threading
            n_threads = int(os.getenv("SLURM_CPUS_PER_TASK", -1)) # 1

            # Base CatBoost parameters
            params = {
                "random_state": self.target_model.random_state,
                "eval_metric": self.target_model.eval_metric,
                "verbose": False,
                "thread_count": n_threads
            }

            params.update(self._suggest_params(trial))

            # Define model with the suggested parameters
            model_class = CatBoostRegressor if isinstance(self.target_model, RegModel) else CatBoostClassifier
            model = model_class(**params)

            # Log hyperparameters before training
            if self.logger:
                # self.logger.log_model_hyperparameters(CatBoostClassifier(**params), **params)
                self.logger.log_model_hyperparameters(model, **params)

            # MLflow callback for feedback about training progress
            # mlflow_callback = MLflowCatBoostCallback(eval_metric=self.target_model.eval_metric, logger=self.logger)

            try:
                model.fit(X=train_pool, eval_set=val_pool, use_best_model=False) # , callbacks=[mlflow_callback]
            except Exception as e:
                if self.logger:
                    self.logger.log_message(f"Trial {trial.number} failed during training: {e}")
                return penalty_value  # Return penalty on failure

            if self.logger:
                # Deactivated for Optimisation to reduce storrage capacity
                # self.logger.log_model(model, f"optimized_{self.target_model.config_key}_fold_{self.target_model.fold_index}")
                self.logger.log_model_attributes(model)

            try:
                score = model.evals_result_["validation"][self.target_model.eval_metric][-1]
            except Exception as e:
                if self.logger:
                    self.logger.log_message(f"Failed to extract evaluation metric for trial {trial.number}: {e}")
                score = penalty_value

        return score

    def optimize(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: Optional[pd.DataFrame] = None, iterations: Optional[int] = None) -> Union[CatBoostClassifier, CatBoostRegressor]:
        """
        Perform Bayesian optimization to find the best hyperparameters.

        Args:
            train_data (pd.DataFrame): Training dataset.
            val_data (pd.DataFrame): Validation dataset.
            test_data (pd.DataFrame, optional): Test dataset.
            iterations (int, optional): Override for number of trials.

        Returns:
            CatBoostClassifier or CatBoostRegressor: Trained model with best hyperparameters.
        """
        iterations = iterations or self.optimisation_iterations

        eval_direction = self.eval_direction_dict[self.target_model.eval_metric]
        sampler = TPESampler(seed=self.random_state)
        study = optuna.create_study(direction=eval_direction, sampler=sampler, study_name=f"Bayesian_Optimization_{self.target_model.config_key}_Fold_{self.target_model.fold_index}")

        study.optimize(
            lambda trial: self.objective(trial=trial, train_data=train_data, val_data=val_data, eval_direction=eval_direction),
            n_trials=iterations,
            show_progress_bar=False
        )

        if self.logger:
            self.logger.log_optuna_study(study)
            visualizer = Visualisation(data=train_data, logger=self.logger)
            self.logger.log_study_visualizations(study, visualizer)

        # Update the SpyModel with the best hyperparameters (including defaults if not optimized)
        best_params = study.best_params.copy()

        # Support for slurm multi-threading
        n_threads = int(os.getenv("SLURM_CPUS_PER_TASK", -1)) # 1

        fixed_params = {
            "random_state": self.target_model.random_state,
            "eval_metric": self.target_model.eval_metric,
            "verbose": self.target_model.verbose,
            "thread_count": n_threads
        }
        best_params.update({key: value for key, value in fixed_params.items() if key not in best_params})

        # Retrain the Spy model with the best parameters
        self.target_model.train(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            **best_params,
        )

        return self.target_model.model

class GridOptimization(Optimization):
    """
    Subclass for performing Grid Search optimization.
    """
    def optimize(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: Optional[pd.DataFrame],
                 search_space: Optional[Dict[str, List[Any]]] = None, eval_direction: Optional[str] = None,
                 iterations: Optional[int] = None, **kwargs: Any) -> Union[CatBoostClassifier, CatBoostRegressor]:
        """
        Perform Grid Search optimization to find the best hyperparameters.

        Args:
            train_data (pd.DataFrame): Training dataset.
            val_data (pd.DataFrame): Validation dataset.
            test_data (pd.DataFrame): Test dataset.
            search_space (Dict[str, List[Any]], optional): Override for the search space.
            eval_direction (str, optional): Override for evaluation direction.
            iterations (int, optional): Override for number of grid combinations to try (if applicable).

        Returns:
            CatBoostClassifier or CatBoostRegressor: The trained model with the best hyperparameters.
        """
        search_space = search_space or self.search_space
        iterations = iterations or self.optimisation_iterations

        eval_direction = self.eval_direction_dict[self.target_model.eval_metric]


        best_score = float('-inf') if eval_direction == "maximize" else float('inf')
        best_params = {}
        all_combinations = list(product(*[search_space[param] for param in search_space]))
        # Optionally limit iterations if needed.
        if iterations < len(all_combinations):
            all_combinations = all_combinations[:iterations]

        for comb in all_combinations:
            trial_params = dict(zip(search_space.keys(), comb))
            params = {
                "random_state": self.target_model.random_state,
                "eval_metric": self.target_model.eval_metric,
                "verbose": False
            }
            params.update(trial_params)
            model_class = CatBoostRegressor if isinstance(self.target_model, RegModel) else CatBoostClassifier
            model = model_class(**params)

            if self.logger:
                self.logger.log_model_hyperparameters(model, **params)

            # Prepare training and validation pools.
            train_pool = self._prepare_pool(data=train_data, feature_column_name=self.feature_column_name, training_target_column_name=self.training_target_column_name)
            val_pool = self._prepare_pool(data=val_data, feature_column_name=self.feature_column_name, evaluation_target_column_name=self.evaluation_target_column_name)

            try:
                model.fit(X=train_pool, eval_set=val_pool, use_best_model=False)
            except Exception as e:
                if self.logger:
                    self.logger.log_message(f"Grid search parameters {trial_params} failed: {e}")
                continue

            try:
                score = model.evals_result_["validation"][self.target_model.eval_metric][-1]
            except Exception as e:
                if self.logger:
                    self.logger.log_message(f"Failed to extract metric for grid search parameters {trial_params}: {e}")
                continue

            if self.logger:
                self.logger.log_message(f"Grid search {trial_params} achieved score {score}")

            # Update best parameters based on evaluation direction.
            if (eval_direction == "maximize" and score > best_score) or (eval_direction == "minimize" and score < best_score):
                best_score = score
                best_params = trial_params

        if self.logger:
            self.logger.log_message(f"Best grid search parameters: {best_params} with score {best_score}")

        fixed_params = {
            "random_state": self.target_model.random_state,
            "eval_metric": self.target_model.eval_metric,
            "verbose": self.target_model.verbose,
        }
        best_params.update({key: value for key, value in fixed_params.items() if key not in best_params})

        self.target_model.train(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            **best_params,
        )

        return self.target_model.model



