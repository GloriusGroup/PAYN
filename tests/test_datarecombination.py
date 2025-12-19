"""
Unit tests for the payn.Recombination.datarecombination module.

Focus:
1. Data Integrity: Ensure no rows are dropped during recombination.
2. Target Assignment: Verify Positives keep original yield, Negatives get 0.0.
3. Filtering Logic: Ensure Naïve baseline correctly identifies unlabeled pool.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from typing import Generator, Dict, Any

from payn.Recombination.datarecombination import DataRecombination


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_logger() -> MagicMock:
    """Returns a mocked Logger."""
    return MagicMock()


@pytest.fixture
def sample_datasets() -> Dict[str, pd.DataFrame]:
    """
    Returns a dictionary of datasets simulating a real workflow state.
    Indices are distinct to ensure clean concat.
    """
    # 1. Known Positives (Yields provided)
    known_pos = pd.DataFrame({
        "feature": [1, 2],
        "true_yield": [50.5, 80.0],
        "role": ["true positive", "true positive"]
    }, index=[0, 1])

    # 2. Augmented Negatives (Identified by Spy Model)
    aug_neg = pd.DataFrame({
        "feature": [3, 4],
        "true_yield": [0.0, 19.9],  # Should be overwritten or ignored
        "role": ["reliable negative", "reliable negative"]
    }, index=[2, 3])

    # 3. Full Spy Infused Data (Contains everything mixed)
    # Includes an "unlabeled spy" which should NOT be in the naive set
    spy_inf = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5, 6],
        "true_yield": [50.5, 80.0, 0, 5, 0, 10],
        "role": [
            "true positive", "true positive",  # 0, 1
            "unlabeled negative", "unlabeled negative",  # 2, 3 (became reliable negs)
            "unlabeled spy",  # 4 (Should be excluded from naive unlabeled)
            "unlabeled positive"  # 5 (Should be included in naive unlabeled)
        ]
    }, index=[0, 1, 2, 3, 4, 5])

    return {
        "pos": known_pos,
        "neg": aug_neg,
        "spy": spy_inf
    }


@pytest.fixture
def recombiner(sample_datasets: Dict[str, pd.DataFrame], mock_logger: MagicMock) -> DataRecombination:
    """Returns an initialized DataRecombination instance."""
    return DataRecombination(
        spy_inf_train_data=sample_datasets["spy"],
        augmented_negatives=sample_datasets["neg"],
        known_positives=sample_datasets["pos"],
        random_state=42,
        logger=mock_logger,
        known_yield_column="true_yield",
        augmented_target_column="target_yield",
        mod_data_point_role_column="role"
    )


# =============================================================================
# Tests: Augmented Negative Set Generation
# =============================================================================

def test_generate_augmented_negative_set_values(recombiner: DataRecombination) -> None:
    """
    Test that the target column is correctly constructed.
    Positives -> Keep Original Yield.
    Negatives -> Assigned 0.0.
    """
    result = recombiner.generate_augmented_negative_set(negative_yield_value=0.0)

    # 1. Check Dimensions (2 pos + 2 neg = 4)
    assert len(result) == 4

    # 2. Check Positives (Index 0, 1)
    pos_subset = result.loc[[0, 1]]
    assert (pos_subset["target_yield"] == [50.5, 80.0]).all()

    # 3. Check Negatives (Index 2, 3)
    neg_subset = result.loc[[2, 3]]
    assert (neg_subset["target_yield"] == 0.0).all()


def test_generate_augmented_negative_set_integrity_call(recombiner: DataRecombination) -> None:
    """Verify that validate_split_integrity is called."""
    with patch("payn.Recombination.datarecombination.validate_split_integrity") as mock_validator:
        recombiner.generate_augmented_negative_set(negative_yield_value=0.0)
        mock_validator.assert_called_once()


# =============================================================================
# Tests: Naïve Baseline Generation
# =============================================================================

def test_generate_unlabeled_as_negative_filtering(recombiner: DataRecombination) -> None:
    """
    Test the filtering logic for the Naïve Baseline.
    Logic:
    - Include "known positives" (Index 0, 1)
    - Include "unlabeled negative" (Index 2, 3)
    - Include "unlabeled positive" (Index 5)
    - EXCLUDE "unlabeled spy" (Index 4) -> This is critical. Spies are latent positives we don't want to call negative.
    """
    result = recombiner.generate_unlabeled_as_negative_set(negative_yield_value=0.0)

    # Expected indices: {0, 1} (Pos) + {2, 3} (Unlab Neg) + {5} (Unlab Pos)
    expected_indices = {0, 1, 2, 3, 5}
    actual_indices = set(result.index)

    assert actual_indices == expected_indices
    assert 4 not in actual_indices  # The Spy must be excluded


def test_generate_unlabeled_as_negative_values(recombiner: DataRecombination) -> None:
    """Test value assignment in Naïve set."""
    result = recombiner.generate_unlabeled_as_negative_set(negative_yield_value=-1.0)

    # Positives keep value
    assert result.loc[0, "target_yield"] == 50.5

    # Unlabeled get negative value
    assert result.loc[2, "target_yield"] == -1.0  # Unlabeled Negative
    assert result.loc[5, "target_yield"] == -1.0  # Unlabeled Positive


def test_missing_role_column_error(recombiner: DataRecombination) -> None:
    """Test error if the role column is missing in spy data."""
    recombiner.mod_data_point_role_column = "ghost_column"

    with pytest.raises(KeyError, match="Expected column 'ghost_column' not found"):
        recombiner.generate_unlabeled_as_negative_set()


# =============================================================================
# Tests: Configuration
# =============================================================================

def test_from_config(mock_logger: MagicMock, sample_datasets: Dict[str, pd.DataFrame]) -> None:
    """Test factory constructor."""
    config = {
        "general": {"random_seed": 99},
        "dataset": {"target_column": "Y"},
        "meta_columns": {
            "meta_augmented_target": "Y_aug",
            "meta_mod_data_point_role": "R"
        }
    }

    rec = DataRecombination.from_config(
        config,
        sample_datasets["spy"],
        sample_datasets["neg"],
        sample_datasets["pos"],
        mock_logger
    )

    assert rec.random_state == 99
    assert rec.known_yield_column == "Y"
    assert rec.augmented_target_column == "Y_aug"