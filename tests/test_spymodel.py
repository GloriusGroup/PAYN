"""
Unit tests for the payn.AugmentationModels.SpyModel.spymodel module.

Focus:
1. Interface Logic: Verify interactions with CatBoost (mocked).
2. Data Transformation: Verify vector-to-pool conversion logic.
3. Configuration: Verify SLURM environment variable handling and param merging.
"""

import pytest
import pandas as pd
import numpy as np
import os
from unittest.mock import MagicMock, patch, ANY
from typing import Generator, Dict, Any, List

from payn.AugmentationModels.SpyModel.spymodel import SpyModel


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_logger() -> MagicMock:
    """Returns a mocked Logger instance."""
    return MagicMock()


@pytest.fixture
def mock_data() -> pd.DataFrame:
    """
    Returns a DataFrame with feature vectors and labels.
    Includes mixed types (int/float and string) to test categorical detection.
    """
    return pd.DataFrame({
        "features": [
            [1.0, 0.5, "cat_A"],
            [0.0, 0.9, "cat_B"]
        ],
        "label": [1, 0]
    })


@pytest.fixture
def spy_model(mock_logger: MagicMock) -> SpyModel:
    """Returns a SpyModel instance with default settings."""
    return SpyModel(
        eval_metric="AUC",
        random_state=42,
        verbose=0,
        logger=mock_logger,
        feature_column_name="features",
        training_target_column_name="label",
        validation_target_column_name="label",
        metrics_list=["Logloss", "AUC"]
    )


# =============================================================================
# Tests: Initialization & Configuration
# =============================================================================

def test_initialization(spy_model: SpyModel) -> None:
    """Test attributes are set correctly."""
    assert spy_model.eval_metric == "AUC"
    assert spy_model.feature_column_name == "features"


def test_from_config(mock_logger: MagicMock) -> None:
    """Test factory constructor from config dict."""
    config = {
        "general": {"random_seed": 123, "verbose": 10},
        "spy_model": {
            "eval_metric": "F1",
            "training_target_column_name": "train_y",
            "validation_target_column_name": "val_y",
            "all_metrics": ["F1", "Accuracy"]
        },
        "featurisation": {"combined_features_column_name": "feat_vec"}
    }

    model = SpyModel.from_config(config, logger=mock_logger)

    assert model.random_state == 123
    assert model.feature_column_name == "feat_vec"
    assert model.metrics_list == ["F1", "Accuracy"]


# =============================================================================
# Tests: Data Preparation (_prepare_pool)
# =============================================================================

def test_prepare_pool_categorical_logic(spy_model: SpyModel, mock_data: pd.DataFrame) -> None:
    """
    Test that _prepare_pool correctly identifies categorical columns.

    Logic verified:
    Input vector: [float, float, str] -> Last 1 is categorical.
    Indices should be [2].
    """
    # We mock Pool because we don't want to instantiate the real CatBoost object
    with patch("payn.AugmentationModels.SpyModel.spymodel.Pool") as MockPool:
        spy_model._prepare_pool(mock_data, "label", "features")

        # Verify indices calculation
        assert spy_model.categorical_column_indices == [2]

        # Verify Pool was called with the flattened dataframe
        args, kwargs = MockPool.call_args
        data_arg = kwargs['data']

        # Check that data_arg is a DataFrame with 3 columns (unpacked vector)
        assert isinstance(data_arg, pd.DataFrame)
        assert data_arg.shape == (2, 3)
        assert data_arg.iloc[0, 2] == "cat_A"


def test_prepare_pool_error_handling(spy_model: SpyModel) -> None:
    """Test that errors in pool preparation are caught and raised as ValueError."""
    bad_data = pd.DataFrame({"features": [1, 2]})  # Not a list, will fail expansion

    with pytest.raises(ValueError, match="Error preparing CatBoost Pool"):
        spy_model._prepare_pool(bad_data, "label", "features")


# =============================================================================
# Tests: Training Logic
# =============================================================================

def test_train_calls_fit(spy_model: SpyModel, mock_data: pd.DataFrame, mock_logger: MagicMock) -> None:
    """
    Test the main train loop.
    Verifies:
    1. Pool creation.
    2. CatBoostClassifier instantiation.
    3. fit() call.
    4. Logging calls.
    """
    # Patch both the Class (to verify init) and the Pool
    with patch("payn.AugmentationModels.SpyModel.spymodel.CatBoostClassifier") as MockCB, \
            patch("payn.AugmentationModels.SpyModel.spymodel.Pool") as MockPool:
        mock_instance = MockCB.return_value

        spy_model.train(
            train_data=mock_data,
            val_data=mock_data,
            test_data=None,
            iterations=100  # Custom kwarg
        )

        # 1. Verify Model Init parameters
        # Check if 'iterations' kwarg was passed
        _, kwargs = MockCB.call_args
        assert kwargs["iterations"] == 100
        assert kwargs["eval_metric"] == "AUC"

        # 2. Verify Fit Call
        mock_instance.fit.assert_called_once()

        # 3. Verify Logging
        mock_logger.log_model_hyperparameters.assert_called()
        mock_logger.log_model.assert_called()
        mock_logger.log_model_attributes.assert_called()


def test_slurm_environment_threads(spy_model: SpyModel, mock_data: pd.DataFrame) -> None:
    """Test that SLURM_CPUS_PER_TASK is picked up for thread_count."""
    with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "16"}), \
            patch("payn.AugmentationModels.SpyModel.spymodel.CatBoostClassifier") as MockCB, \
            patch("payn.AugmentationModels.SpyModel.spymodel.Pool"):
        spy_model.train(mock_data, mock_data)

        _, kwargs = MockCB.call_args
        assert kwargs["thread_count"] == 16


# =============================================================================
# Tests: Evaluation & Prediction
# =============================================================================

def test_evaluate_before_train_raises_error(spy_model: SpyModel) -> None:
    """Test safety check: evaluate calls require a trained model."""
    mock_pool = MagicMock()
    with pytest.raises(ValueError, match="Model has not been trained yet"):
        spy_model.evaluate(mock_pool)


def test_evaluate_success(spy_model: SpyModel) -> None:
    """Test successful evaluation delegates to model.eval_metrics."""
    spy_model.model = MagicMock()  # Manually inject mock model
    mock_pool = MagicMock()

    spy_model.evaluate(mock_pool)

    spy_model.model.eval_metrics.assert_called_with(
        data=mock_pool,
        metrics=spy_model.metrics_list
    )


def test_predict_success(spy_model: SpyModel, mock_data: pd.DataFrame) -> None:
    """Test prediction flattens data and calls predict."""
    spy_model.model = MagicMock()
    spy_model.model.predict.return_value = [0.1, 0.9]  # Mock return

    with patch("payn.AugmentationModels.SpyModel.spymodel.Pool") as MockPool:
        preds = spy_model.predict(mock_data)

        assert isinstance(preds, pd.Series)
        assert len(preds) == 2
        # Ensure Pool was created for the prediction data
        MockPool.assert_called()