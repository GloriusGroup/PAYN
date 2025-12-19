from typing import Any, Dict, List, Set, Union
import pandas as pd


class DataSchema:
    """
        Centralized data contract for the PAYN pipeline.

        Builds an expected schema (column names) from the configuration to ensure
        consistency across data loading, training, and validation steps.

        Attributes:
            config (Dict[str, Any]): The full configuration dictionary.
            expected_columns (Set[str]): A set of column names expected to be present.
        """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the DataSchema.

        Args:
            config: The configuration dictionary containing 'featurisation'
                and 'meta_columns' sections.
        """

        self.config = config
        self.expected_columns: Set[str] = set()
        self.build_schema()

    def build_schema(self) -> None:
        """
        Build the expected schema using the configuration.

        Extracts keys from the 'featurisation' and 'meta_columns' sections of
        the config and populates `self.expected_columns`.
        """
        self.expected_columns = set()
        # Get the feature column (e.g., fingerprint column)
        featurisation_config = self.config.get("featurisation", {})
        fp_col = featurisation_config.get("combined_features_column_name", "FP_combined")
        self.expected_columns.add(fp_col)

        # Get meta columns from config
        meta_columns = self.config.get("meta_columns", {})
        for key, col_name in meta_columns.items():
            self.expected_columns.add(col_name)

    def get_expected_columns(self) -> List[str]:
        """
        Return the list of expected column names.
        Returns:
            A  list of string column names expected in the dataframe.
        """
        return list(self.expected_columns)


def validate_dataframe(df: pd.DataFrame, schema: DataSchema, mode: str = "training") -> None:
    """
    Validate that the given dataframe conforms to the schema.

    Args:
        df: The pandas DataFrame to validate.
        schema: The DataSchema instance built from the configuration.
        mode: The validation mode.
            "training": Requires presence of true labels.
            "inference": Does not require true labels.

    Raises:
        ValueError: If required columns are missing from the dataframe.
    """
    required = set(schema.get_expected_columns())
    if mode == "training":
        # Ensure the true label column is present (derived from config)
        true_label_col = schema.config.get("meta_columns", {}).get("meta_true_label_bin", "true_bin")
        required.add(true_label_col)

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataframe validation failed, missing columns for {mode} mode: {missing}")

def verify_no_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, fold_index: int,
                       meta_column_name: str) -> None:
    """
    Verify that there is no index overlap between train, validation, and test sets.

    Also validates that the role labels (e.g., 'train_fold_0') inside the
    dataframe match the expected split.

    Args:
        train: Training set dataframe.
        val: Validation set dataframe.
        test: Test set dataframe.
        fold_index: The integer index of the current fold (use -1 for global split).
        meta_column_name: The column name holding the split role (e.g., 'split').

    Raises:
        AssertionError: If indices overlap or if role labels are incorrect.
    """

    train_idx = set(train.index)
    val_idx = set(val.index)
    test_idx = set(test.index)
    if train_idx & val_idx:
        raise AssertionError(f"Overlap detected between train and validation sets in fold {fold_index}")
    if train_idx & test_idx:
        raise AssertionError(f"Overlap detected between train and test sets in fold {fold_index}")
    if val_idx & test_idx:
        raise AssertionError(f"Overlap detected between validation and test sets in fold {fold_index}")

    # Check that the meta role column contains only the expected values
    expected_roles = set()
    if fold_index >= 0:
        expected_roles.update(
            {f"train_fold_{fold_index}", f"validation_fold_{fold_index}", f"test_fold_{fold_index}"})
    else:
        expected_roles.update({"train", "validation", "test"})
    for df, set_name in zip([train, val, test], ["train", "validation", "test"]):
        unique_roles = set(df[meta_column_name].unique())
        if not unique_roles.issubset(expected_roles):
            raise AssertionError(f"Unexpected role labels in {set_name} set for fold {fold_index}: {unique_roles}")

def validate_split_integrity(input_dfs: list, output_dfs: list) -> None:
    """
    Validate data conservation during split operations.

    Ensures that the total rows are conserved and that output dataframes
    have mutually exclusive indices that sum up to the input indices.

    Args:
        input_dfs: List of source DataFrames.
        output_dfs: List of resulting DataFrames after splitting/transforming.

    Raises:
        AssertionError: If row counts mismatch, indices overlap, or indices are lost.
    """
    # Total row count check
    input_rows = sum(len(df) for df in input_dfs)
    output_rows = sum(len(df) for df in output_dfs)
    if input_rows != output_rows:
        raise AssertionError(f"Row count mismatch: total input rows ({input_rows}) != total output rows ({output_rows}).")

    # Build union of indices from input DataFrames
    all_input_indices = set()
    for df in input_dfs:
        all_input_indices.update(df.index)

    # Build union of indices from output DataFrames and check for overlaps
    all_output_indices = set()
    for i, df in enumerate(output_dfs):
        current_indices = set(df.index)
        # Check that current output indices do not overlap with the union of previous ones.
        if all_output_indices & current_indices:
            raise AssertionError(f"Overlap detected among output DataFrames (at DataFrame index {i}).")
        all_output_indices.update(current_indices)

    # Finally, check that the union of output indices exactly equals the union of input indices.
    if all_output_indices != all_input_indices:
        missing = all_input_indices - all_output_indices
        extra = all_output_indices - all_input_indices
        raise AssertionError(
            f"Mismatch in indices between inputs and outputs. "
            f"Missing indices: {missing}; Extra indices: {extra}"
        )
