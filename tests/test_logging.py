"""
Unit tests for the payn.Logging module.

Strategy:
- Strictly mock 'mlflow' to prevent creating real runs/artifacts.
- Mock external complex objects (CatBoost models, Optuna studies).
- Verify that the Logger correctly transforms data (e.g., DataFrames to CSV strings)
  before passing it to MLflow.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch, ANY
from typing import Generator, Dict, Any

from payn.Logging.logging import Logger


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Returns a simple configuration dictionary."""
    return {
        "general": {"experiment_name": "TestExp"},
        "model": {"learning_rate": 0.1, "depth": 6}
    }


@pytest.fixture
def mock_mlflow() -> Generator[MagicMock, None, None]:
    """
    Patches the mlflow module within payn.Logging.logging.
    Yields the mock object to allow assertion checks.
    """
    with patch("payn.Logging.logging.mlflow") as mock:
        yield mock


@pytest.fixture
def logger(mock_config: Dict[str, Any]) -> Logger:
    """Returns a Logger instance initialized with mock config."""
    return Logger(mock_config)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Returns a simple DataFrame for artifact logging tests."""
    return pd.DataFrame({"colA": [1, 2], "colB": ["x", "y"]})


# =============================================================================
# Tests: Configuration & Basic Logging
# =============================================================================

def test_log_config_to_mlflow(logger: Logger, mock_mlflow: MagicMock) -> None:
    """Test that config parameters are flattened and logged."""
    logger.log_config_to_mlflow(print_config=False)

    # Check specific calls
    mock_mlflow.log_param.assert_any_call("general.experiment_name", "TestExp")
    mock_mlflow.log_param.assert_any_call("model.learning_rate", 0.1)


def test_log_dataframe_as_artifact(logger: Logger, mock_mlflow: MagicMock, sample_df: pd.DataFrame) -> None:
    """Test that DataFrames are converted to CSV strings and logged as text."""
    # We test the private method indirectly via public methods usually,
    # but here we can test it directly or via log_fold_data
    logger._log_dataframe_as_artifact(sample_df, "test.csv")

    # Verify log_text was called with a CSV-like string
    args, _ = mock_mlflow.log_text.call_args
    content, filename = args

    assert filename == "test.csv"
    assert "colA,colB" in content  # Header check
    assert "1,x" in content  # Data check


def test_log_message(logger: Logger, mock_mlflow: MagicMock) -> None:
    """Test simple message logging."""
    logger.log_message("Hello World")
    mock_mlflow.log_text.assert_called_with("Hello World", "log_message.txt")


# =============================================================================
# Tests: Data Splitting Logs
# =============================================================================

def test_log_fold_data(logger: Logger, mock_mlflow: MagicMock, sample_df: pd.DataFrame) -> None:
    """Test that train/val/test splits are logged with correct suffixes."""
    logger.log_fold_data(sample_df, sample_df, sample_df, fold_index=0)

    # Should call log_text 3 times (train, val, test)
    assert mock_mlflow.log_text.call_count == 3
    # Check one filename to ensure logic works
    call_args_list = mock_mlflow.log_text.call_args_list
    filenames = [args[1] for args, _ in call_args_list]
    assert "train_data_fold_0.csv" in filenames


def test_log_spysplit_data(logger: Logger, mock_mlflow: MagicMock, sample_df: pd.DataFrame) -> None:
    """Test logging of initial Spy/PU split."""
    logger.log_spysplit_data(sample_df, sample_df)

    call_args_list = mock_mlflow.log_text.call_args_list
    filenames = [args[1] for args, _ in call_args_list]
    assert "train_data_spysplit.csv" in filenames
    assert "unlabeled_data_spysplit.csv" in filenames


# =============================================================================
# Tests: Model Logging (Mocking CatBoost)
# =============================================================================

@pytest.fixture
def mock_catboost() -> MagicMock:
    """Creates a mock object mimicking a trained CatBoost model."""
    model = MagicMock()
    # Mock parameters
    model.get_params.return_value = {"iterations": 1000, "depth": 6}
    # Mock attributes
    model.best_iteration_ = 500
    model.best_score_ = {"learn": {"RMSE": 0.5}}
    model.feature_importances_ = np.array([10.5, 5.2])
    model.n_features_in_ = 2
    model.tree_count_ = 50
    model.classes_ = [0, 1]
    return model


def test_log_model_hyperparameters(logger: Logger, mock_mlflow: MagicMock, mock_catboost: MagicMock) -> None:
    """
    Test logging of model params.
    Verifies distinction between user-provided (kwargs) and default config params.
    """
    # Simulate user providing 'depth' manually
    logger.log_model_hyperparameters(mock_catboost, depth=6)

    # depth=6 should be logged directly
    mock_mlflow.log_params.assert_called_with({"depth": 6})

    # 'iterations' was NOT provided by user, so it should be logged as 'config_iterations'
    # We check if log_param was called for it
    mock_mlflow.log_param.assert_any_call("config_iterations", 1000)


def test_log_model_attributes(logger: Logger, mock_mlflow: MagicMock, mock_catboost: MagicMock) -> None:
    """Test logging of post-training attributes (best iter, importance)."""
    logger.log_model_attributes(mock_catboost)

    mock_mlflow.log_param.assert_any_call("best_iteration", 500)
    mock_mlflow.log_param.assert_any_call("tree_count", 50)

    # Check feature importance logging (should be logged as artifact/text)
    # This calls _log_dataframe_as_artifact internally
    args, _ = mock_mlflow.log_text.call_args
    content, filename = args
    assert filename == "feature_importances.csv"
    assert "10.5" in content


def test_log_model_save(logger: Logger, mock_mlflow: MagicMock, mock_catboost: MagicMock) -> None:
    """Test that model.save_model and mlflow.log_artifact are called."""
    logger.log_model(mock_catboost, "model.cbm")

    mock_catboost.save_model.assert_called_with("model.cbm")
    mock_mlflow.log_artifact.assert_called_with("model.cbm")


# =============================================================================
# Tests: Optuna Logging
# =============================================================================

@pytest.fixture
def mock_optuna_study() -> MagicMock:
    """Creates a mock Optuna study with trials."""
    study = MagicMock()
    study.best_params = {"x": 10}
    study.best_value = 0.95
    study.study_name = "TestStudy"
    study.directions = ["MAXIMIZE"]

    # Mock a trial
    trial = MagicMock()
    trial.number = 0
    trial.value = 0.95
    trial.params = {"x": 10}
    trial.duration = 1.0
    trial.state = "COMPLETE"
    trial.datetime_start = "2023-01-01"
    trial.datetime_complete = "2023-01-01"

    study.best_trial = trial
    study.trials = [trial]
    return study


def test_log_optuna_study(logger: Logger, mock_mlflow: MagicMock, mock_optuna_study: MagicMock) -> None:
    """Test logging of Optuna optimization results."""
    logger.log_optuna_study(mock_optuna_study)

    # Check best params/metrics
    mock_mlflow.log_params.assert_called_with({"x": 10})
    mock_mlflow.log_metric.assert_any_call("best_value", 0.95)

    # Check summary text log
    assert mock_mlflow.log_text.call_count >= 1


# =============================================================================
# Tests: Evaluation & Helper Methods
# =============================================================================

def test_log_evaluation_metrics(logger: Logger, mock_mlflow: MagicMock) -> None:
    """Test logging of simple evaluation dicts."""
    results = {"accuracy": [0.8, 0.9]}  # List of values, logs the last one
    logger.log_evaluation_metrics(results)

    mock_mlflow.log_metric.assert_called_with("test_accuracy", 0.9)


def test_log_threshold(logger: Logger, mock_mlflow: MagicMock) -> None:
    """Test logging of scalar threshold."""
    logger.log_threshold(0.55)
    mock_mlflow.log_param.assert_called_with("augmen_threshold", 0.55)


def test_log_augmen_negatives(logger: Logger, mock_mlflow: MagicMock, sample_df: pd.DataFrame) -> None:
    """Test logging of augmented negatives (DataFrame + Count)."""
    logger.log_augmen_negatives(sample_df, fold_index=1)

    # Check count metric
    mock_mlflow.log_metric.assert_called_with("augmen_real_negatives_count_fold_1", 2)
    # Check CSV artifact
    call_args_list = mock_mlflow.log_text.call_args_list
    filenames = [args[1] for args, _ in call_args_list]
    assert "augmen_real_negatives_fold_1.csv" in filenames