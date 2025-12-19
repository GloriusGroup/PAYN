"""
Unit tests for the payn.Splitting.splitting module.

Focus:
1. Determinism: Ensure splits are reproducible with fixed seeds.
2. Integrity: Ensure strict separation of Train/Val/Test (no leakage).
3. Logic: Verify Scaffold and Butina strategies respect grouping rules.
4. Mocking: Mock RDKit to test Butina logic without heavy dependencies.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from typing import Generator, List, Tuple

from payn.Splitting.splitting import DataSplitting


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_data() -> pd.DataFrame:
    """
    Returns a DataFrame with 100 rows for statistical splitting tests.
    Includes numerical indices and a 'scaffold' column.
    """
    df = pd.DataFrame({
        "feature_col": np.random.rand(100),
        # 10 groups of 10 molecules each
        "scaffold_group": np.repeat([f"S_{i}" for i in range(10)], 10),
        # Fingerprints for Butina: lists of 0/1
        "fingerprints": [[1, 0] if i % 2 == 0 else [0, 1] for i in range(100)]
    })
    return df


@pytest.fixture
def splitter(mock_data: pd.DataFrame) -> DataSplitting:
    """Returns a DataSplitting instance initialized with defaults."""
    return DataSplitting(
        data=mock_data,
        validation_size=0.1,  # 10%
        test_size=0.2,  # 20%
        random_state=42,
        meta_column_name="role"
    )


@pytest.fixture
def mock_schema() -> MagicMock:
    """Returns a mock DataSchema that accepts any dataframe."""
    schema = MagicMock()
    # Mock validate_dataframe to do nothing (pass)
    return schema


# =============================================================================
# Tests: Random Split
# =============================================================================

def test_random_split_sizes(splitter: DataSplitting) -> None:
    """Test that random split produces correct subset sizes."""
    # 100 total. Test=20 (20%). Remaining=80. Val=0.1*80=8. Train=72.
    train, val, test = splitter.train_val_random_test_split()

    assert len(test) == 20
    assert len(val) == 8
    assert len(train) == 72
    # Verify conservation of data
    assert len(train) + len(val) + len(test) == 100


def test_random_split_determinism(splitter: DataSplitting) -> None:
    """Test that the split is bit-wise identical given the same random_state."""
    t1, v1, te1 = splitter.train_val_random_test_split()

    # Re-initialize with same seed
    splitter_2 = DataSplitting(splitter.data, validation_size=0.1, test_size=0.2, random_state=42)
    t2, v2, te2 = splitter_2.train_val_random_test_split()

    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(v1, v2)
    pd.testing.assert_frame_equal(te1, te2)


def test_random_split_role_labeling(splitter: DataSplitting) -> None:
    """Test that the 'role' column is correctly assigned."""
    train, val, test = splitter.train_val_random_test_split()

    assert (train["role"] == "train").all()
    assert (val["role"] == "validation").all()
    assert (test["role"] == "test").all()


# =============================================================================
# Tests: K-Fold Split
# =============================================================================

def test_kfold_structure(splitter: DataSplitting) -> None:
    """Test K-Fold generation yields correct number of splits and sizes."""
    # 5 folds. Each fold: Test=20 (100/5). Train+Val=80.
    # Val is 0.1 of Train+Val -> 8 rows. Train -> 72 rows.
    folds = list(splitter.kfold_train_val_test_split(n_splits=5))

    assert len(folds) == 5

    for train, val, test in folds:
        assert len(test) == 20
        assert len(val) == 8
        assert len(train) == 72
        # Verify disjointness (Scientific Integrity)
        assert set(train.index).isdisjoint(test.index)
        assert set(val.index).isdisjoint(test.index)


def test_kfold_labels(splitter: DataSplitting) -> None:
    """Test that folds get unique labels (e.g., 'train_fold_0')."""
    gen = splitter.kfold_train_val_test_split(n_splits=2)
    train_0, _, _ = next(gen)

    # Should contain "train_fold_0"
    assert "train_fold_0" in train_0["role"].values


# =============================================================================
# Tests: Scaffold Split
# =============================================================================

def test_scaffold_split_logic(splitter: DataSplitting) -> None:
    """
    Test that Scaffold Split groups strictly by the scaffold column.
    Logic: If Scaffold 'S_0' is in Test, NO 'S_0' rows can be in Train/Val.
    """
    gen = splitter.kfold_train_val_scaffold_test_split(column_for_scaffolds="scaffold_group")

    # Check first fold
    train, val, test = next(gen)

    # Get the scaffold group present in test set (should be only one group for this fixture setup)
    test_scaffolds = test["scaffold_group"].unique()
    assert len(test_scaffolds) == 1
    target_scaffold = test_scaffolds[0]

    # CRITICAL: Verify this scaffold is completely absent from train/val
    assert target_scaffold not in train["scaffold_group"].values
    assert target_scaffold not in val["scaffold_group"].values


def test_scaffold_split_missing_col(splitter: DataSplitting) -> None:
    """Test error raising for missing scaffold column."""
    with pytest.raises(ValueError, match="Scaffold column 'ghost' not found"):
        # We must iterate the generator to trigger execution
        next(splitter.kfold_train_val_scaffold_test_split(column_for_scaffolds="ghost"))


# =============================================================================
# Tests: Butina Split (Mocked)
# =============================================================================

def test_butina_split_mocked(splitter: DataSplitting) -> None:
    """
    Test Butina splitting logic by mocking RDKit clustering.

    Scenario:
    - Data size: 100 rows.
    - Mock Clusters: [ClusterA(60 items), ClusterB(30 items), ClusterC(10 items)]
    - Target Test Size: 0.2 (20 items).
    - Logic:
        - Train_Val Target = 80 items.
        - ClusterA (60) -> Fits in Train/Val? Yes (60 <= 80). Add.
        - ClusterB (30) -> Fits? 60+30=90 > 80. No. Send to Test.
        - ClusterC (10) -> Fits? 60+10=70 <= 80. Add.
    - Result: Train/Val=70 (A+C), Test=30 (B).
    """
    # Create indices representing clusters
    cluster_a = list(range(0, 60))
    cluster_b = list(range(60, 90))
    cluster_c = list(range(90, 100))

    # Mock RDKit components
    # We patch the specific imports inside payn.Splitting.splitting
    with patch("payn.Splitting.splitting.DataStructs"), \
            patch("payn.Splitting.splitting.Butina") as MockButina:
        # Mock ClusterData to return our defined clusters
        # The code expects a tuple of tuples
        MockButina.ClusterData.return_value = (tuple(cluster_a), tuple(cluster_b), tuple(cluster_c))

        train, val, test = splitter.train_val_butina_test_split(
            fp_clustering_column="fingerprints",
            cutoff=0.4
        )

        # Verify Test Set (Should correspond to Cluster B)
        assert len(test) == 30
        assert set(test.index) == set(cluster_b)

        # Verify Train+Val (Should be A + C = 70)
        assert len(train) + len(val) == 70
        assert set(train.index).union(set(val.index)) == set(cluster_a).union(set(cluster_c))


def test_butina_split_empty_error(splitter: DataSplitting) -> None:
    """Test that an error is raised if splitting results in empty sets."""
    with patch("payn.Splitting.splitting.DataStructs"), \
            patch("payn.Splitting.splitting.Butina") as MockButina:
        # Return one giant cluster that consumes everything
        all_indices = tuple(range(100))
        MockButina.ClusterData.return_value = (all_indices,)

        # Force test_size small so logic puts cluster into Test (because it's too big for Train)
        # Leaving Train empty.
        splitter.test_size = 0.01

        # Expect the ValueError.
        # Note: We match a generic "empty" or the specific Sklearn message
        # because Sklearn raises it before the custom payn error is reached.
        with pytest.raises(ValueError, match="resulting train set will be empty"):
            splitter.train_val_butina_test_split(
                fp_clustering_column="fingerprints",
                cutoff=0.4
            )