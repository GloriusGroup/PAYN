"""
Unit tests for the payn.RegModel.regmodel module.

Focus:
1. Interface Logic: Verify interactions with CatBoostRegressor (mocked).
2. Data Transformation: Verify vector-to-pool conversion logic for regression.
3. Configuration: Verify SLURM environment variable handling and param merging.
"""

import pytest
import pandas as pd
import numpy as np
import os
from unittest.mock import MagicMock, patch, ANY
from typing import Generator, Dict, Any, List

from payn.RegModel.regmodel import RegModel


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_logger() -> MagicMock:
    """Returns a mocked Logger instance."""
    return MagicMock()


@pytest.fixture
def mock_reg_data() -> pd.DataFrame:
    """
    Returns a DataFrame with feature vectors and continuous targets (yield).
    """
    return pd.DataFrame({
        "features": [
            [1.0, 0.5, 0],
            [0.0, 0.9, 1]
        ],
        "yield": [10.5, 88.2]  # Continuous targets
    })


@pytest.fixture
def reg_model(mock_logger: MagicMock) -> RegModel:
    """Returns a RegModel instance with default settings."""
    return RegModel(
        eval_metric="RMSE",
        random_state=42,
        verbose=0,
        logger=mock_logger,
        feature_column_name="features",
        training_target_column_name="yield",
        validation_target_column_name="yield",
        metrics_list=["MAE", "R2"]
    )


# =============================================================================
# Tests: Initialization & Configuration
# =============================================================================

def test_initialization(reg_model: RegModel) -> None:
    """Test attributes are set correctly."""
    assert reg_model.eval_metric == "RMSE"
    assert reg_model.feature_column_name == "features"


def test_from_config(mock_logger: MagicMock) -> None:
    """Test factory constructor from config dict."""
    config = {
        "general": {"random_seed": 999, "verbose": 0},
        "reg_model": {
            "eval_metric": "MAE",
            "training_target_column_name": "train_yield",
            "validation_target_column_name": "val_yield",
            "all_metrics": ["MAE", "RMSE"]
        },
        "featurisation": {"combined_features_column_name": "fp_vec"}
    }

    model = RegModel.from_config(config, logger=mock_logger)

    assert model.random_state == 999
    assert model.feature_column_name == "fp_vec"
    assert model.metrics_list == ["MAE", "RMSE"]


# =============================================================================
# Tests: Data Preparation
# =============================================================================

def test_prepare_pool_structure(reg_model: RegModel, mock_reg_data: pd.DataFrame) -> None:
    """
    Test that _prepare_pool correctly flattens lists and assigns labels.
    """
    with patch("payn.RegModel.regmodel.Pool") as MockPool:
        reg_model._prepare_pool(mock_reg_data, "yield", "features")

        args, kwargs = MockPool.call_args

        # Check data is a DataFrame
        assert isinstance(kwargs['data'], pd.DataFrame)
        assert kwargs['data'].shape == (2, 3)

        # Check label is the yield column
        pd.testing.assert_series_equal(kwargs['label'], mock_reg_data["yield"])


def test_prepare_pool_prediction_mode(reg_model: RegModel, mock_reg_data: pd.DataFrame) -> None:
    """Test pool creation without labels (prediction mode)."""
    with patch("payn.RegModel.regmodel.Pool") as MockPool:
        reg_model._prepare_pool(mock_reg_data, label_column=None, feature_column="features")

        # Check Pool call has no 'label' argument or it is None
        _, kwargs = MockPool.call_args
        if 'label' in kwargs:
            assert kwargs['label'] is None


# =============================================================================
# Tests: Training Logic
# =============================================================================

def test_train_calls_fit(reg_model: RegModel, mock_reg_data: pd.DataFrame, mock_logger: MagicMock) -> None:
    """
    Test the main train loop.
    Verifies interactions with CatBoostRegressor.
    """
    with patch("payn.RegModel.regmodel.CatBoostRegressor") as MockCB, \
            patch("payn.RegModel.regmodel.Pool"):
        mock_instance = MockCB.return_value

        reg_model.train(
            train_data=mock_reg_data,
            val_data=mock_reg_data,
            test_data=None,
            iterations=50  # Custom kwarg
        )

        # 1. Verify Model Init parameters
        _, kwargs = MockCB.call_args
        assert kwargs["iterations"] == 50
        assert kwargs["eval_metric"] == "RMSE"

        # 2. Verify Fit Call
        mock_instance.fit.assert_called_once()

        # 3. Verify Logging
        mock_logger.log_model_hyperparameters.assert_called()
        mock_logger.log_model.assert_called()


def test_slurm_environment_threads(reg_model: RegModel, mock_reg_data: pd.DataFrame) -> None:
    """Test that SLURM_CPUS_PER_TASK is picked up for thread_count."""
    with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "16"}), \
            patch("payn.RegModel.regmodel.CatBoostRegressor") as MockCB, \
            patch("payn.RegModel.regmodel.Pool"):
        reg_model.train(mock_reg_data, mock_reg_data)

        _, kwargs = MockCB.call_args
        assert kwargs["thread_count"] == 16


# =============================================================================
# Tests: Evaluation & Prediction
# =============================================================================

def test_evaluate_success(reg_model: RegModel) -> None:
    """Test successful evaluation delegates to model.eval_metrics."""
    reg_model.model = MagicMock()  # Manually inject mock model
    mock_pool = MagicMock()

    reg_model.evaluate(mock_pool)

    reg_model.model.eval_metrics.assert_called_with(
        data=mock_pool,
        metrics=reg_model.metrics_list
    )


def test_predict_success(reg_model: RegModel, mock_reg_data: pd.DataFrame) -> None:
    """Test prediction flattens data and calls predict."""
    reg_model.model = MagicMock()
    reg_model.model.predict.return_value = [10.2, 88.0]

    with patch("payn.RegModel.regmodel.Pool"):
        preds = reg_model.predict(mock_reg_data)

        assert isinstance(preds, pd.Series)
        assert len(preds) == 2