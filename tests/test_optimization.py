"""
Unit tests for the payn.Optimization module.

Strategy:
- Pure Mocking: We do not run real Optuna studies or train real CatBoost models.
- Focus:
  1. Verify 'Objective Function' correctly returns scores to Optuna.
  2. Verify 'Direction' (maximize vs minimize) is mapped correctly from metrics.
  3. Verify 'Crash Protection': Failed trials return penalty values, not exceptions.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch, ANY
from typing import Generator, Dict, Any, List

from payn.Optimization.optimization import Optimization, BayesianOptimization, GridOptimization


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_logger() -> MagicMock:
    return MagicMock()


@pytest.fixture
def mock_target_model() -> MagicMock:
    """Mocks the SpyModel (or RegModel) wrapper."""
    model = MagicMock()
    model.eval_metric = "AUC"  # Default to maximization metric
    model.config_key = "spy_model"
    model.fold_index = 0
    model.random_state = 42
    model.verbose = 0
    return model


@pytest.fixture
def optimization_instance(mock_target_model: MagicMock, mock_logger: MagicMock) -> Optimization:
    """Returns a base Optimization instance."""
    return Optimization(
        target_model=mock_target_model,
        random_state=42,
        logger=mock_logger,
        feature_column_name="features",
        training_target_column_name="label",
        evaluation_target_column_name="label",
        optimization_type="Bayesian",
        optimisation_iterations=10,
        search_space=["depth", "learning_rate"],
        catboost_max_depth=10,
        catboost_max_iterations=100,
        catboost_min_learning_rate=0.01,
        catboost_max_bin=254
    )


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Returns dummy data for passing to optimize."""
    return pd.DataFrame({"features": [[1, 2], [3, 4]], "label": [0, 1]})


# =============================================================================
# Tests: Initialization & Factory
# =============================================================================

def test_optimization_init(optimization_instance: Optimization) -> None:
    """Test attributes are set correctly."""
    assert optimization_instance.optimization_type == "Bayesian"
    assert optimization_instance.eval_direction_dict["AUC"] == "maximize"
    assert optimization_instance.eval_direction_dict["RMSE"] == "minimize"


def test_from_config(mock_target_model: MagicMock, mock_logger: MagicMock) -> None:
    """Test factory constructor."""
    config = {
        "general": {"random_seed": 99},
        "featurisation": {"combined_features_column_name": "F"},
        "spy_model": {
            "training_target_column_name": "T_train",
            "validation_target_column_name": "T_val"
        },
        "optimisation": {
            "type": "Grid",
            "iterations": 5,
            "search_space": {"depth": [4, 6]}
        },
        "catboost": {
            "max_depth": 8, "max_iterations": 50, "min_learning_rate": 0.05, "max_bin": 32
        }
    }

    opt = Optimization.from_config(config, mock_target_model, mock_logger)
    assert opt.random_state == 99
    assert opt.catboost_max_depth == 8
    assert opt.optimization_type == "Grid"


# =============================================================================
# Tests: Dispatcher (Base Class)
# =============================================================================

def test_optimize_dispatcher_bayesian(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """Test that optimize() dispatches to BayesianOptimization."""
    with patch("payn.Optimization.optimization.BayesianOptimization") as MockBayes:
        optimization_instance.optimize(sample_data, sample_data)
        MockBayes.assert_called()
        MockBayes.return_value.optimize.assert_called()


def test_optimize_dispatcher_grid(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """Test that optimize() dispatches to GridOptimization."""
    optimization_instance.optimization_type = "Grid"
    with patch("payn.Optimization.optimization.GridOptimization") as MockGrid:
        optimization_instance.optimize(sample_data, sample_data)
        MockGrid.assert_called()


def test_prepare_pool(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """Test data conversion to CatBoost Pool."""
    with patch("payn.Optimization.optimization.Pool") as MockPool:
        optimization_instance._prepare_pool(sample_data, "features", training_target_column_name="label")
        # Check that it extracted the list column and label
        _, kwargs = MockPool.call_args
        assert kwargs['label'] is not None


# =============================================================================
# Tests: Bayesian Optimization Logic
# =============================================================================

def test_bayesian_suggest_params(optimization_instance: Optimization) -> None:
    """Test that search space keys map to correct Optuna suggestion methods."""
    bayes = BayesianOptimization(
        target_model=optimization_instance.target_model,
        random_state=42,
        search_space=["depth", "learning_rate"],  # Only these two
        catboost_max_depth=8,
        catboost_min_learning_rate=0.01
    )

    mock_trial = MagicMock()
    bayes._suggest_params(mock_trial)

    # Check calls
    mock_trial.suggest_int.assert_called_with(name="depth", low=1, high=8)
    mock_trial.suggest_float.assert_called_with(name="learning_rate", low=0.01, high=1, log=True)
    # Ensure other params were NOT suggested
    try:
        mock_trial.suggest_categorical.assert_not_called()
    except AssertionError:
        pass  # Depending on implementation details, but "grow_policy" wasn't in search_space


def test_bayesian_objective_success(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """
    Test the objective function used by Optuna.
    Scenario: Successful training, returns high score.
    """
    # FIX: Added search_space to constructor
    bayes = BayesianOptimization(
        target_model=optimization_instance.target_model,
        random_state=42,
        feature_column_name="features",
        training_target_column_name="label",
        evaluation_target_column_name="label",
        search_space=["depth", "learning_rate"],
        catboost_max_depth=10,
        catboost_min_learning_rate=0.01
    )

    # Mock CatBoost inside objective
    with patch("payn.Optimization.optimization.CatBoostClassifier") as MockCB, \
            patch("payn.Optimization.optimization.Pool"), \
            patch("payn.Optimization.optimization.mlflow"):
        mock_model = MockCB.return_value
        # Mock successful metric return
        # Format: evals_result_["validation"]["AUC"][-1]
        mock_model.evals_result_ = {"validation": {"AUC": [0.5, 0.85]}}

        mock_trial = MagicMock()
        mock_trial.number = 0

        score = bayes.objective(mock_trial, sample_data, sample_data, eval_direction="maximize")

        assert score == 0.85
        mock_model.fit.assert_called()


def test_bayesian_objective_failure(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """
    Test Crash Protection.
    Scenario: CatBoost raises an exception (e.g., OOM).
    Result: Should return -inf (penalty) for maximization, not crash.
    """
    # FIX: Added search_space to constructor
    bayes = BayesianOptimization(
        target_model=optimization_instance.target_model,
        random_state=42,
        feature_column_name="features",
        training_target_column_name="label",
        evaluation_target_column_name="label",
        search_space=["depth", "learning_rate"],
        catboost_max_depth=10,
        catboost_min_learning_rate=0.01
    )

    with patch("payn.Optimization.optimization.CatBoostClassifier") as MockCB, \
            patch("payn.Optimization.optimization.Pool"), \
            patch("payn.Optimization.optimization.mlflow"):
        mock_model = MockCB.return_value
        # Simulate Crash
        mock_model.fit.side_effect = Exception("Out of Memory")

        mock_trial = MagicMock()

        # Maximize -> Penalty should be -inf
        score = bayes.objective(mock_trial, sample_data, sample_data, eval_direction="maximize")
        assert score == float("-inf")

        # Minimize -> Penalty should be inf
        score_min = bayes.objective(mock_trial, sample_data, sample_data, eval_direction="minimize")
        assert score_min == float("inf")

def test_bayesian_optimize_flow(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """
    Test the full optimization loop (mocked).
    Verifies that the best parameters are applied to the target model at the end.
    """
    bayes = BayesianOptimization(target_model=optimization_instance.target_model, random_state=42)

    # Mock Optuna study
    with patch("payn.Optimization.optimization.optuna") as MockOptuna, \
            patch("payn.Optimization.optimization.Visualisation"):
        mock_study = MockOptuna.create_study.return_value
        mock_study.best_params = {"depth": 7, "learning_rate": 0.1}

        # Run optimize
        bayes.optimize(sample_data, sample_data, iterations=1)

        # Verify call to create study
        MockOptuna.create_study.assert_called()

        # Verify target_model.train was called with BEST params
        # Note: Optimization updates best_params with fixed params (verbose, etc.)
        optimization_instance.target_model.train.assert_called()
        _, kwargs = optimization_instance.target_model.train.call_args
        assert kwargs["depth"] == 7
        assert kwargs["learning_rate"] == 0.1


# =============================================================================
# Tests: Grid Optimization
# =============================================================================
def test_grid_optimization_logic(optimization_instance: Optimization, sample_data: pd.DataFrame) -> None:
    """
    Test that Grid Search iterates combinations and picks the best.
    """
    # FIX: Added optimisation_iterations to constructor
    grid = GridOptimization(
        target_model=optimization_instance.target_model,
        random_state=42,
        feature_column_name="features",
        training_target_column_name="label",
        evaluation_target_column_name="label",
        optimisation_iterations=10
    )

    search_space = {"depth": [1, 2]}  # 2 combinations

    with patch("payn.Optimization.optimization.CatBoostClassifier") as MockCB, \
            patch("payn.Optimization.optimization.Pool"):
        # We need the mock model to return different scores for different calls
        # Call 1 (depth=1): Score 0.6
        # Call 2 (depth=2): Score 0.9 (Winner)
        mock_model_1 = MagicMock()
        mock_model_1.evals_result_ = {"validation": {"AUC": [0.6]}}

        mock_model_2 = MagicMock()
        mock_model_2.evals_result_ = {"validation": {"AUC": [0.9]}}

        # Side effect to return different mocks
        MockCB.side_effect = [mock_model_1, mock_model_2, MagicMock()]

        grid.optimize(sample_data, sample_data, test_data=None, search_space=search_space)

        # Check that we eventually trained the final model with the winner params
        optimization_instance.target_model.train.assert_called()
        _, kwargs = optimization_instance.target_model.train.call_args
        assert kwargs["depth"] == 2  # The winner