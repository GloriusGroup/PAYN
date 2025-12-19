"""
Unit tests for the payn.Evaluation.evaluator module.

Focus:
1. Mathematical Accuracy: Verify Precision/Recall calculations against manual values.
2. Logic Verification: Ensure Negative-Specific metrics target Class 0 correctly.
3. Integrity: Verify handling of missing indices and empty sets.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from typing import Dict, Any

from payn.Evaluation.evaluator import Evaluator


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_logger() -> MagicMock:
    return MagicMock()


@pytest.fixture
def evaluator(mock_logger: MagicMock) -> Evaluator:
    """Returns an Evaluator with standard meta column mapping."""
    meta_cols = {
        "meta_true_label_bin": "true_label",
        "meta_augmented_bin": "aug_label"
    }
    return Evaluator(meta_columns=meta_cols, logger=mock_logger, fold_index=1)


@pytest.fixture
def ground_truth_data() -> pd.DataFrame:
    """
    Ground Truth:
    Indices 0, 1: True Negatives (0)
    Indices 2, 3: True Positives (1)
    """
    return pd.DataFrame({
        "true_label": [0, 0, 1, 1]
    }, index=[0, 1, 2, 3])


# =============================================================================
# Tests: Standard Classification Metrics
# =============================================================================

def test_compute_classification_metrics(evaluator: Evaluator) -> None:
    """
    Test standard metrics (Accuracy, F1).
    Scenario:
    Truth: [0, 1]
    Pred:  [0, 0]
    Accuracy: 0.5
    Precision (pos_label=0): 1/2 = 0.5 (Pred 0s: [0,0], Correct: [0])
    Recall (pos_label=0): 1/1 = 1.0 (True 0s: [0], Captured: [0])
    """
    y_true = np.array([0, 1])
    y_pred = np.array([0, 0])

    metrics = evaluator.compute_classification_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0


# =============================================================================
# Tests: Negative Specific Metrics (Crucial for Spy Model)
# =============================================================================

def test_compute_negative_specific_metrics_logic(evaluator: Evaluator, ground_truth_data: pd.DataFrame) -> None:
    """
    Test calculation of Negative Precision/Recall.

    Scenario:
    - Truth: {0: Neg, 1: Neg, 2: Pos, 3: Pos}
    - Predicted Negatives (aug_label=0): {0, 2}
      - Index 0: True Neg (Correct)
      - Index 2: True Pos (Incorrect / Latent Positive leakage)

    Calculations:
    - Total Pred Negs: 2
    - True Negs in Pred (TN_neg): 1 (Index 0)
    - False Negs in Pred (FP_neg): 1 (Index 2 - actually positive)

    - Neg Precision = TN_neg / Total Pred Negs = 1 / 2 = 0.5
    - Neg Recall = TN_neg / Total True Negs (in ground truth) = 1 / 2 = 0.5
    """
    # The 'negatives_df' is the subset of data PREDICTED as negative
    negatives_df = pd.DataFrame({
        "true_label": [0, 1],  # Index 0 is true neg, Index 2 is true pos
        "aug_label": [0, 0]
    }, index=[0, 2])

    metrics = evaluator.compute_negative_specific_metrics(negatives_df, ground_truth_data)

    assert metrics["negative_precision"] == 0.5
    assert metrics["negative_recall"] == 0.5
    assert metrics["negative_TN"] == 1
    assert metrics["negative_FP"] == 1


def test_negative_specific_metrics_empty(evaluator: Evaluator, ground_truth_data: pd.DataFrame) -> None:
    """Test handling of empty negative set (no reliable negatives found)."""
    empty_df = pd.DataFrame(columns=["true_label", "aug_label"])

    metrics = evaluator.compute_negative_specific_metrics(empty_df, ground_truth_data)

    assert metrics["negative_precision"] == 0.0
    assert metrics["negative_recall"] == 0.0


# =============================================================================
# Tests: Missed Negatives
# =============================================================================

def test_compute_missed_negatives(evaluator: Evaluator, ground_truth_data: pd.DataFrame) -> None:
    """
    Test calculation of missed negatives.

    Scenario:
    - Truth: 2 Negatives (Index 0, 1).
    - Predicted Union:
        - Index 0: Predicted 0 (Captured)
        - Index 1: Predicted 1 (Missed / Undecisive)

    Result:
    - Captured: 1
    - Total: 2
    - Missed: 1
    - Ratio: 0.5
    """
    predicted_union = pd.DataFrame({
        "true_label": [0, 0],
        "aug_label": [0, 1]  # Index 0 captured, Index 1 missed
    }, index=[0, 1])

    res = evaluator.compute_missed_negatives(ground_truth_data, predicted_union)

    assert res["missed_negative_ratio"] == 0.5


# =============================================================================
# Tests: Missing Indices (Data Integrity)
# =============================================================================

def test_compute_missing_indices(evaluator: Evaluator, ground_truth_data: pd.DataFrame) -> None:
    """Test detection of dropped rows."""
    # Predict only index 0, 1. Drop 2, 3.
    predicted_union = ground_truth_data.loc[[0, 1]].copy()

    missing = evaluator.compute_missing_indices(ground_truth_data, predicted_union)

    assert len(missing) == 2
    assert 2 in missing
    assert 3 in missing


# =============================================================================
# Tests: Full Evaluate Orchestration
# =============================================================================

def test_evaluate_full_flow(evaluator: Evaluator, ground_truth_data: pd.DataFrame) -> None:
    """
    Test the main evaluate() method merging all subsets.

    Subsets:
    - Negatives: Index 0 (True 0)
    - Positives: Index 3 (True 1)
    - Undecisives: Index 1 (True 0), Index 2 (True 1)
    """
    aug_neg = pd.DataFrame({"true_label": [0], "aug_label": [0]}, index=[0])
    known_pos = pd.DataFrame({"true_label": [1], "aug_label": [1]}, index=[3])
    undecisives = pd.DataFrame({"true_label": [0, 1], "aug_label": [1, 1]}, index=[1, 2])
    # Note: Undecisives usually default to class 1 (not-negative) in binary map or specific code,
    # here we assume they count as 'not reliable negative' (so 1 for binary classification usually, or ignored).
    # The code uses 'meta_augmented_bin' for overall metrics.

    # Mock compute methods to verify they are called
    # But for integration, we let them run to check data flow

    results = evaluator.evaluate(
        true_data=ground_truth_data,
        augmen_negatives=aug_neg,
        known_positives=known_pos,
        undecisives=undecisives
    )

    assert "overall" in results
    assert "negative_specific" in results
    assert "undecisives" in results
    assert "missed_negatives" in results

    # Check Undecisive stats
    assert results["undecisives"]["count"] == 2
    assert results["undecisives"]["ratio"] == 0.5  # 2 out of 4 total


def test_evaluate_no_overlap_warning(evaluator: Evaluator, ground_truth_data: pd.DataFrame) -> None:
    """Test safe handling when indices don't match at all."""
    # Predictions have totally different indices
    aug_neg = pd.DataFrame({"true_label": [0], "aug_label": [0]}, index=[99])

    results = evaluator.evaluate(
        true_data=ground_truth_data,
        augmen_negatives=aug_neg,
        known_positives=pd.DataFrame(),
        undecisives=pd.DataFrame()
    )

    assert results["overall"] == {}  # Should be empty due to no overlap
    # Log warning should be called
    evaluator.logger.log_message.assert_called()