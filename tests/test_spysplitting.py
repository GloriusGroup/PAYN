"""
Unit tests for the payn.Splitting.spysplitting module.

Focus:
1. Scientific Validity: Verify P/U ratios and spy rates are mathematically exact.
2. Determinism: Ensure spy selection is reproducible.
3. Integrity: Verify labels are flipped (1->0) correctly for spies.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from payn.Splitting.spysplitting import SpySplitting


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_pu_data() -> pd.DataFrame:
    """
    Returns a synthetic dataset with known Positives and Negatives.
    Size: 200 rows (100 Positives, 100 Negatives).
    """
    df = pd.DataFrame({
        "feature": range(200),
        "true_label": [1] * 100 + [0] * 100,
        "mol_id": [f"mol_{i}" for i in range(200)]
    })
    return df


@pytest.fixture
def spy_splitter(mock_pu_data: pd.DataFrame) -> SpySplitting:
    """Returns a SpySplitting instance with default settings."""
    return SpySplitting(
        data=mock_pu_data,
        true_label_column="true_label",
        modified_label_column_name="mod_label",
        modified_role_column_name="role",
        positive_label=1,
        spy_rate=0.2,  # 20% of Positives become Spies
        random_state=42
    )


# =============================================================================
# Tests: Initialization
# =============================================================================

def test_initialization_copies_labels(spy_splitter: SpySplitting) -> None:
    """Test that the modified label column is initialized as a copy of true labels."""
    assert "mod_label" in spy_splitter.data.columns
    pd.testing.assert_series_equal(
        spy_splitter.data["mod_label"],
        spy_splitter.data["true_label"],
        check_names=False
    )


# =============================================================================
# Tests: Split Data with ORIGINAL Ratio (Add P to U)
# =============================================================================

def test_split_original_ratio_integrity(spy_splitter: SpySplitting) -> None:
    """
    Test 'original' strategy: No data should be discarded.
    Logic: We move some Positives to Unlabeled.
    Result: Train(P_subset) + Unlabeled(N + P_subset).
    """
    # 20% positives in unlabeled
    spy_splitter.unlabeled_positives_ratio = 0.2

    res = spy_splitter.split_data_with_original_PU_ratio()
    train = res["train"]
    unlabeled = res["unlabeled"]

    # 1. Conservation of Mass: Total rows should still be 200
    assert len(train) + len(unlabeled) == 200

    # 2. Unlabeled Composition Check
    # We requested 20% ratio.
    # N=100. If P_in_U / (P_in_U + N) = 0.2  => P_in_U = 0.25 * N = 25.
    # So Unlabeled should be 125 rows (100 N + 25 P).
    assert len(unlabeled) == 125

    # Check that exactly 25 are true positives
    n_pos_in_u = unlabeled[unlabeled["true_label"] == 1].shape[0]
    assert n_pos_in_u == 25

    # 3. Labeling
    assert (train["role"] == "true positive").all()
    # Unlabeled set contains both types
    assert "unlabeled positive" in unlabeled["role"].values
    assert "unlabeled negative" in unlabeled["role"].values


def test_split_original_ratio_error(spy_splitter: SpySplitting) -> None:
    """Test error when requesting more hidden positives than exist."""
    # Impossible ratio: Need 1000 positives for 100 negatives to satisfy
    spy_splitter.unlabeled_positives_ratio = 0.99

    with pytest.raises(ValueError, match="trying to sample"):
        spy_splitter.split_data_with_original_PU_ratio()


# =============================================================================
# Tests: Split Data with CONTROLLED Ratio (Discard N)
# =============================================================================

def test_split_controlled_ratio_discard(spy_splitter: SpySplitting) -> None:
    """
    Test 'controlled' strategy: Discards Negatives to force ratio.
    """
    # Force ratio 0.5 (Equal P and Unlabeled size in the partition logic)
    spy_splitter.ratio_positives_to_unlabeled = 0.5

    res = spy_splitter.split_data_with_controlled_PU_ratio()
    train = res["train"]
    unlabeled = res["unlabeled"]

    # In this logic, 'train' contains ONLY positives.
    assert (train["true_label"] == 1).all()

    # Verify metadata roles
    assert (train["role"] == "true positive").all()
    # Unlabeled should contain mixed
    assert not unlabeled.empty


# =============================================================================
# Tests: Spy Infiltration (The Core Logic)
# =============================================================================

def test_spy_infiltration_logic(spy_splitter: SpySplitting) -> None:
    """
    Test the conversion of Positives -> Spies.

    CRITICAL SCIENTIFIC CHECKS:
    1. Spies are selected from True Positives.
    2. Spies' modified label is FLIPPED to 0.
    3. Spies' role is 'unlabeled spy'.
    """
    # Setup inputs manually to control sizes
    # Train: 100 Positives. Unlabeled: 50 Negatives.
    true_pos = pd.DataFrame({"true_label": [1] * 100, "mod_label": [1] * 100, "role": "true positive"},
                            index=range(100))
    unlabeled = pd.DataFrame({"true_label": [0] * 50, "mod_label": [0] * 50, "role": "unlabeled negative"},
                             index=range(100, 150))

    # Spy rate = 0.2 (20 spies)
    spy_splitter.spy_rate = 0.2

    result_df = spy_splitter.spy_infiltration(
        true_pos_train_data=true_pos,
        unlabeled_data=unlabeled
    )

    # 1. Size Check
    # Total input: 150. Result should be 150 (shuffled).
    assert len(result_df) == 150

    # 2. Spy Identification
    spies = result_df[result_df["role"] == "unlabeled spy"]

    # Should have exactly 20 spies (0.2 * 100)
    assert len(spies) == 20

    # 3. Label Flipping Verification (The "Spy" property)
    # Their 'true_label' is 1 (inherited from true_pos input mock if we included it,
    # but here we check 'mod_label' which IS used for training).
    # In the code, spies get: spies[self.modified_label_column_name] = 0
    assert (spies["mod_label"] == 0).all()


def test_spy_infiltration_determinism(spy_splitter: SpySplitting) -> None:
    """Test that the same spies are selected given the same random_state."""
    true_pos = pd.DataFrame({"true_label": [1] * 100, "mod_label": [1] * 100}, index=range(100))
    unlabeled = pd.DataFrame({"true_label": [0] * 50, "mod_label": [0] * 50}, index=range(100, 150))

    # Run 1
    spy_splitter.random_state = 42
    res1 = spy_splitter.spy_infiltration(true_pos.copy(), unlabeled.copy())
    spies1 = res1[res1["role"] == "unlabeled spy"].index

    # Run 2
    # Re-instantiate to ensure clean state or just reset random logic
    spy_splitter.random_state = 42
    res2 = spy_splitter.spy_infiltration(true_pos.copy(), unlabeled.copy())
    spies2 = res2[res2["role"] == "unlabeled spy"].index

    # Verify exact same indices were chosen as spies
    assert set(spies1) == set(spies2)


def test_spy_infiltration_schema_integration(spy_splitter: SpySplitting) -> None:
    """Verify that schema validation is called if schema is provided."""
    mock_schema = MagicMock()

    true_pos = pd.DataFrame({"true_label": [1] * 10}, index=range(10))
    unlabeled = pd.DataFrame({"true_label": [0] * 5}, index=range(10, 15))

    spy_splitter.spy_infiltration(true_pos, unlabeled, schema=mock_schema)

    # Should call validate_dataframe on the final output
    mock_schema.get_expected_columns.assert_called()  # Indirect check that schema was used