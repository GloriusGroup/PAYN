"""
Unit tests for the payn.DataSchema module.

This module tests the data contract enforcement, including schema validation,
data leakage detection (index overlap), and split integrity (conservation of mass).
"""

import pytest
import pandas as pd
from typing import Dict, Any, List

from payn.DataSchema import (
    DataSchema,
    validate_dataframe,
    verify_no_leakage,
    validate_split_integrity
)

# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Returns a valid configuration dictionary for testing schema generation."""
    return {
        "featurisation": {
            "combined_features_column_name": "FP_combined"
        },
        "meta_columns": {
            "meta_true_label_bin": "true_bin",
            "meta_split_col": "split",
            "meta_id_col": "mol_id"
        }
    }


@pytest.fixture
def schema(mock_config: Dict[str, Any]) -> DataSchema:
    """Returns an initialized DataSchema instance."""
    return DataSchema(config=mock_config)


@pytest.fixture
def valid_df() -> pd.DataFrame:
    """Returns a DataFrame that perfectly matches the mock_config schema."""
    data = {
        "FP_combined": [[0, 1], [1, 0], [1, 1]],
        "true_bin": [0, 1, 0],
        "split": ["train", "test", "val"],
        "mol_id": ["m1", "m2", "m3"],
        "extra_col": [1.0, 2.0, 3.0]  # Extra columns should be allowed
    }
    return pd.DataFrame(data)


# =============================================================================
# Tests: DataSchema Class
# =============================================================================

def test_schema_initialization(mock_config: Dict[str, Any]) -> None:
    """Test that DataSchema correctly parses expected columns from config."""
    schema = DataSchema(mock_config)
    expected = schema.get_expected_columns()

    # Verify standard expected columns are present
    assert "FP_combined" in expected
    assert "mol_id" in expected
    assert "split" in expected
    # The true label is also a meta column in the config, so it should be there
    assert "true_bin" in expected


def test_schema_defaults(mock_config: Dict[str, Any]) -> None:
    """Test that DataSchema handles missing config keys using defaults."""
    # Remove specific key to trigger default 'FP_combined'
    mock_config["featurisation"] = {}
    schema = DataSchema(mock_config)

    assert "FP_combined" in schema.get_expected_columns()


# =============================================================================
# Tests: validate_dataframe
# =============================================================================

def test_validate_dataframe_success(valid_df: pd.DataFrame, schema: DataSchema) -> None:
    """Test that a compliant dataframe passes validation."""
    # Should not raise any exception
    validate_dataframe(valid_df, schema, mode="training")


def test_validate_dataframe_missing_columns(valid_df: pd.DataFrame, schema: DataSchema) -> None:
    """Test that validation fails when required columns are missing."""
    bad_df = valid_df.drop(columns=["mol_id"])

    with pytest.raises(ValueError, match="missing columns"):
        validate_dataframe(bad_df, schema, mode="training")


def test_validate_dataframe_inference_mode(valid_df: pd.DataFrame, schema: DataSchema) -> None:
    """
    Test validation in inference mode.

    Inference mode should NOT require the true label column.
    We must ensure the schema itself doesn't expect 'true_bin' by removing it
    from the config's meta_columns for this specific test.
    """
    # 1. Modify config to remove the label definition (simulating inference setup)
    inference_config = schema.config.copy()
    # We must deep copy or re-create nested dicts to avoid modifying the fixture
    inference_config["meta_columns"] = schema.config["meta_columns"].copy()

    # Remove the label from meta_columns so it isn't added to expected_columns by default
    if "meta_true_label_bin" in inference_config["meta_columns"]:
        del inference_config["meta_columns"]["meta_true_label_bin"]

    # 2. Re-initialize schema with this "label-free" config
    inference_schema = DataSchema(inference_config)

    # 3. Create a df missing the label
    inference_df = valid_df.drop(columns=["true_bin"])

    # 4. Should fail in training mode (because code adds label to requirements manually)
    with pytest.raises(ValueError, match="missing columns"):
        validate_dataframe(inference_df, inference_schema, mode="training")

    # 5. Should PASS in inference mode
    validate_dataframe(inference_df, inference_schema, mode="inference")


# =============================================================================
# Tests: verify_no_leakage
# =============================================================================

def test_verify_no_leakage_success() -> None:
    """Test that disjoint dataframes pass leakage checks."""
    train = pd.DataFrame({"split": ["train_fold_0"]}, index=[1])
    val = pd.DataFrame({"split": ["validation_fold_0"]}, index=[2])
    test = pd.DataFrame({"split": ["test_fold_0"]}, index=[3])

    # Should pass
    verify_no_leakage(train, val, test, fold_index=0, meta_column_name="split")


def test_verify_no_leakage_overlap_train_val() -> None:
    """Test that overlapping indices between train and val raise AssertionError."""
    train = pd.DataFrame({"split": ["train"]}, index=[1])
    val = pd.DataFrame({"split": ["val"]}, index=[1])  # Overlap index 1
    test = pd.DataFrame({"split": ["test"]}, index=[3])

    with pytest.raises(AssertionError, match="Overlap detected between train and validation"):
        verify_no_leakage(train, val, test, fold_index=0, meta_column_name="split")


def test_verify_no_leakage_bad_roles() -> None:
    """Test that unexpected role labels raise AssertionError."""
    train = pd.DataFrame({"split": ["garbage_label"]}, index=[1])
    val = pd.DataFrame({"split": ["validation_fold_0"]}, index=[2])
    test = pd.DataFrame({"split": ["test_fold_0"]}, index=[3])

    with pytest.raises(AssertionError, match="Unexpected role labels"):
        verify_no_leakage(train, val, test, fold_index=0, meta_column_name="split")


def test_verify_no_leakage_global_split() -> None:
    """Test leakage check for global split (fold_index = -1)."""
    train = pd.DataFrame({"split": ["train"]}, index=[1])
    val = pd.DataFrame({"split": ["validation"]}, index=[2])
    test = pd.DataFrame({"split": ["test"]}, index=[3])

    # Should pass with generic names
    verify_no_leakage(train, val, test, fold_index=-1, meta_column_name="split")


# =============================================================================
# Tests: validate_split_integrity
# =============================================================================

def test_validate_split_integrity_success() -> None:
    """Test exact conservation of indices."""
    df1 = pd.DataFrame({"a": [1]}, index=[1])
    df2 = pd.DataFrame({"a": [2]}, index=[2])

    inputs = [pd.concat([df1, df2])]
    outputs = [df1, df2]

    # Should pass
    validate_split_integrity(inputs, outputs)


def test_validate_split_integrity_row_count_mismatch() -> None:
    """Test failure when rows are lost."""
    df1 = pd.DataFrame({"a": [1]}, index=[1])
    df2 = pd.DataFrame({"a": [2]}, index=[2])

    inputs = [pd.concat([df1, df2])]
    outputs = [df1]  # df2 lost

    with pytest.raises(AssertionError, match="Row count mismatch"):
        validate_split_integrity(inputs, outputs)


def test_validate_split_integrity_index_overlap() -> None:
    """
    Test failure when output dataframes overlap (duplication of data).

    CRITICAL: We must ensure Input Rows == Output Rows so we pass the first check
    and trigger the second check (Overlap).
    """
    # Input: 2 distinct rows
    df_in = pd.DataFrame({"a": [1, 2]}, index=[0, 1])

    # Output: 2 rows, but they are duplicates of index 0
    # (Row count = 2, so it passes count check. But indices are {0} and {0}, so it fails overlap)
    df_duplicate = pd.DataFrame({"a": [1]}, index=[0])

    inputs = [df_in]
    outputs = [df_duplicate, df_duplicate]

    with pytest.raises(AssertionError, match="Overlap detected"):
        validate_split_integrity(inputs, outputs)


def test_validate_split_integrity_index_mismatch_same_count() -> None:
    """
    Test failure when row counts match, but indices differ.
    (e.g., reset_index was called inappropriately).
    """
    df_in = pd.DataFrame({"a": [1]}, index=[100])
    df_out = pd.DataFrame({"a": [1]}, index=[999])  # Different index

    with pytest.raises(AssertionError, match="Mismatch in indices"):
        validate_split_integrity([df_in], [df_out])