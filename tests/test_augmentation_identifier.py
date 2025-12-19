"""
Unit tests for the payn.AugmentationModels.SpyModel.augmen_negative_identifier module.

Focus:
1. Scientific Validity: Verify the threshold calculation logic (Spy Tolerance).
2. Data Integrity: Ensure 'Reliable Negatives' are correctly filtered and labeled.
3. Interaction: Verify model prediction calls are handled correctly.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from typing import Generator, Dict, Any, List, Tuple

from payn.AugmentationModels.SpyModel.augmen_negative_identifier import AugmenNegativeIdentifier


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_logger() -> MagicMock:
    """Returns a mocked Logger."""
    return MagicMock()


@pytest.fixture
def mock_model() -> MagicMock:
    """Returns a mocked CatBoost model."""
    model = MagicMock()
    # Default behavior: return dummy predictions
    # predict(type='Class') returns [0, 1, 0...]
    # predict(type='Probability') returns [[0.9, 0.1], [0.2, 0.8]...]
    return model


@pytest.fixture
def identifier(mock_model: MagicMock, mock_logger: MagicMock) -> AugmenNegativeIdentifier:
    """Returns an initialized AugmenNegativeIdentifier."""
    return AugmenNegativeIdentifier(
        model=mock_model,
        spy_tolerance=0.05,  # 5% tolerance
        logger=mock_logger,
        feature_column_name="features",
        mod_data_point_role_column_name="role",
        probability_class_1_column_name="prob_1",
        mod_prediction_class_column_name="pred_class",
        augmented_bin_column_name="aug_bin",
        augmented_role_column_name="aug_role"
    )


# =============================================================================
# Tests: Probability Prediction
# =============================================================================

def test_predict_augmen_probabilities(identifier: AugmenNegativeIdentifier) -> None:
    """
    Test that predictions are correctly extracted from the model and added to the dataframe.
    """
    df = pd.DataFrame({"features": [[1, 2], [3, 4]]})

    # Mock model outputs
    # Class predictions: [0, 1]
    identifier.model.predict.side_effect = [
        [0, 1],  # First call: prediction_type='Class'
        np.array([[0.9, 0.1], [0.4, 0.6]])  # Second call: prediction_type='Probability' (N, 2)
    ]

    res = identifier.predict_augmen_probabilities(df)

    # Check columns exist
    assert "pred_class" in res.columns
    assert "prob_1" in res.columns

    # Check values
    assert res["pred_class"].tolist() == [0, 1]
    assert res["prob_1"].tolist() == [0.1, 0.6]  # extracted column 1


# =============================================================================
# Tests: Threshold Calculation (The Critical Scientific Check)
# =============================================================================

def test_find_augmen_threshold_exactness(identifier: AugmenNegativeIdentifier) -> None:
    """
    Test that the threshold is calculated exactly based on spy tolerance.

    Scenario:
    - 100 Spies.
    - Probabilities: 0.00, 0.01, ..., 0.99.
    - Tolerance: 0.05 (5%).
    - Logic: We want to catch the bottom 5%.
    - Sorted Spies: [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, ...]
    - Index = 100 * 0.05 = 5.
    - Threshold = value at index 5 = 0.05.
    - Result: Values < 0.05 (0.00-0.04) are 5 items. Correct.
    """
    identifier.spy_tolerance = 0.05

    # Create synthetic data
    # 100 spies with scores 0.00 to 0.99
    scores = [i / 100.0 for i in range(100)]
    df = pd.DataFrame({
        "role": ["unlabeled spy"] * 100,
        "prob_1": scores
    })

    thresh = identifier.find_augmen_threshold(df)

    assert thresh == 0.05


def test_find_augmen_threshold_cap(identifier: AugmenNegativeIdentifier) -> None:
    """
    Test that the threshold is capped at 0.5 even if spies are very confident.
    """
    # 10 Spies, all with high probability
    scores = [0.8, 0.9] * 5
    df = pd.DataFrame({
        "role": ["unlabeled spy"] * 10,
        "prob_1": scores
    })

    # Tolerance 10% -> would pick 0.8 usually
    identifier.spy_tolerance = 0.1

    thresh = identifier.find_augmen_threshold(df)

    # Should be capped at 0.5
    assert thresh == 0.5
    identifier.logger.log_message.assert_called_with("Threshold is higher than 0.5; setting to 0.5")


def test_find_augmen_threshold_no_spies(identifier: AugmenNegativeIdentifier) -> None:
    """Test error handling when no spies are present."""
    df = pd.DataFrame({"role": ["unlabeled negative"], "prob_1": [0.1]})

    with pytest.raises(ValueError, match="No spy data found"):
        identifier.find_augmen_threshold(df)


# =============================================================================
# Tests: Filtering & Labeling
# =============================================================================

def test_get_augmen_negatives_logic(identifier: AugmenNegativeIdentifier) -> None:
    """
    Test the full flow: Threshold -> Binary Label -> Role Assignment -> Filtering.

    Inputs:
    - Threshold: 0.5
    - Row A: prob=0.1 -> Reliable Negative
    - Row B: prob=0.9 -> Undecisive
    - Row C: prob=0.1, role="unlabeled spy" -> Known Positive (override!)
    - Row D: prob=0.1, role="true positive" -> Known Positive (override!)
    """
    df = pd.DataFrame({
        "prob_1": [0.1, 0.9, 0.1, 0.1],
        "role": ["unlabeled negative", "unlabeled negative", "unlabeled spy", "true positive"]
    })

    # 1. Run Logic
    neg, pos, undecisive = identifier.get_augmen_negatives_and_known_positives(
        spy_inf_data=df,
        threshold=0.5
    )

    # 2. Check Negatives (Row A only)
    assert len(neg) == 1
    assert neg.index[0] == 0
    assert neg.iloc[0]["aug_role"] == "reliable negative"

    # 3. Check Undecisives (Row B)
    assert len(undecisive) == 1
    assert undecisive.index[0] == 1
    assert undecisive.iloc[0]["aug_role"] == "undecisive"

    # 4. Check Known Positives (Row C and D)
    # Even though their prob is 0.1 (low), they are KNOWN positives/spies,
    # so they should NOT be labeled as reliable negatives.
    assert len(pos) == 2
    assert set(pos.index) == {2, 3}
    assert (pos["aug_role"] == "known positive").all()


# =============================================================================
# Tests: Config Factory
# =============================================================================

def test_from_config(mock_model: MagicMock, mock_logger: MagicMock) -> None:
    """Test factory initialization."""
    config = {
        "spy_splitting": {"spy_tolerance": 0.15},
        "featurisation": {"combined_features_column_name": "F"},
        "meta_columns": {
            "meta_mod_data_point_role": "R",
            "meta_mod_probability_1": "P",
            "meta_mod_prediction_class": "C",
            "meta_augmented_bin": "B",
            "meta_augmented_role": "AR"
        }
    }

    ident = AugmenNegativeIdentifier.from_config(config, mock_model, mock_logger)

    assert ident.spy_tolerance == 0.15
    assert ident.feature_column_name == "F"
    assert ident.mod_data_point_role_column_name == "R"