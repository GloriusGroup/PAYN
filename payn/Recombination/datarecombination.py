import pandas as pd
import numpy as np
import payn.Logging.logging as Logger
from typing import Tuple, Optional, Dict, Any
from payn.DataSchema.dataschema import DataSchema, validate_split_integrity

class DataRecombination:
    """
    Recombines datasets by merging spy-infused training data with identified negatives.

    This class produces regression datasets by combining known positive examples with negatives.
    The known positives retain their true yield values (from a specified yield column), whereas the negatives
    are assigned a fixed negative yield value.

    Attributes:
        spy_inf_train_data (pd.DataFrame): Spy-infused training data.
        augmented_negatives (pd.DataFrame): DataFrame containing identified augmented negatives.
        known_positives (pd.DataFrame): DataFrame containing known positive examples.
        random_state (int): Random seed for reproducibility.
        logger (Logger, optional): Logger instance for logging artifacts and messages.
        known_yield_column (str, optional): Column name in known positives containing true yield values.
        augmented_target_column (str, optional): Column name where the regression target (yield) will be stored.
        mod_data_point_role_column (str, optional): Column name indicating the role of each data point.
    """

    def __init__(
        self,
        spy_inf_train_data: pd.DataFrame,
        augmented_negatives: pd.DataFrame,
        known_positives: pd.DataFrame,
        random_state: int = 42,
        logger: Optional[Logger] = None,
        known_yield_column: str = None,
        augmented_target_column: Optional[str] = None,
        mod_data_point_role_column: Optional[str] = None
    ) -> None:
        """
        Initialize the DataRecombination class.

        Args:
            spy_inf_train_data (pd.DataFrame): Spy-infused training data.
            augmented_negatives (pd.DataFrame): DataFrame containing augmented negatives.
            known_positives (pd.DataFrame): DataFrame containing known positive examples.
            random_state (int, optional): Random seed for reproducibility. Default is 42.
            logger (Logger, optional): Logger instance for logging.
            known_yield_column (str, optional): Column name in known positives for true yield values. Default is "Output".
            augmented_target_column (str, optional): Column name for the regression target. Default is "meta_augmented_target".
            mod_data_point_role_column (str, optional): Column name indicating each data point's role. Default is "meta_mod_data_point_role".
        """
        self.spy_inf_train_data = spy_inf_train_data
        self.augmented_negatives = augmented_negatives
        self.known_positives = known_positives
        self.random_state = random_state
        self.logger = logger
        # Optional parameters for classification; if not provided, they can be set later.
        self.known_yield_column = known_yield_column
        self.augmented_target_column = augmented_target_column
        self.mod_data_point_role_column = mod_data_point_role_column

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        spy_inf_train_data: pd.DataFrame,
        augmented_negatives: pd.DataFrame,
        known_positives: pd.DataFrame,
        logger: Optional[Logger] = None
    ) -> "DataRecombination":
        """
        Alternative constructor that extracts required parameters from a configuration dictionary.

        Args:
            config (Dict[str, Any]): Configuration dictionary.
            spy_inf_train_data (pd.DataFrame): Spy-infused training data.
            augmented_negatives (pd.DataFrame): DataFrame containing augmented negatives.
            known_positives (pd.DataFrame): DataFrame containing known positives.
            logger (Logger, optional): Logger instance.

        Returns:
            DataRecombination: A new instance configured from the provided config.
        """
        return cls(
            spy_inf_train_data=spy_inf_train_data,
            augmented_negatives=augmented_negatives,
            known_positives=known_positives,
            random_state=config["general"]["random_seed"],
            logger=logger,
            known_yield_column=config["dataset"]["target_column"],
            augmented_target_column=config["meta_columns"]["meta_augmented_target"],
            mod_data_point_role_column=config["meta_columns"]["meta_mod_data_point_role"]
        )


    def generate_augmented_negative_set(self, negative_yield_value: float, augmented_target_column_name: Optional[str] = None,
                                        true_regression_column_name: Optional[str] = None) -> pd.DataFrame:
        """
        Generate a regression dataset by combining known positives with augmented negatives.

        Known positives retain their true yield values (from known_yield_column),
        and augmented negatives are assigned the specified negative yield value.

        Args:
            negative_yield_value (float): Yield value to assign to augmented negatives.
            augmented_target_column_name (str, optional): Column name for the regression target.
            true_regression_column_name (str, optional): Column name in known positives for true yield values.

        Returns:
            pd.DataFrame: Combined dataset for training the regression model.
        """
        augmented_target_column_name = augmented_target_column_name or self.augmented_target_column
        true_regression_column_name = true_regression_column_name or self.known_yield_column

        known_pos = self.known_positives.copy()
        aug_neg = self.augmented_negatives.copy()

        # Map true yield to the target column for positives
        known_pos[augmented_target_column_name] = known_pos[true_regression_column_name]

        # Assign fixed negative yield value for negatives
        aug_neg[augmented_target_column_name] = negative_yield_value

        final_dataset = pd.concat([known_pos, aug_neg], ignore_index=False)
        if self.logger:
            self.logger._log_dataframe_as_artifact(final_dataset, "reg_augmented_negative_training_dataset.csv")

        validate_split_integrity([known_pos, aug_neg], [final_dataset])

        return final_dataset


    def generate_unlabeled_as_negative_set(self, negative_yield_value: float = 0.0,
                                           mod_data_point_role_column_name: Optional[str] = None,
                                           augmented_target_column_name: Optional[str] = None,
                                           true_regression_column_name: Optional[str] = None) -> pd.DataFrame:
        """
        Generate a regression dataset by treating unlabeled data as negatives.

        Known positives retain their true yield values, and unlabeled data (filtered based on mod_data_point_role_column)
        is assigned the specified negative yield value.

        Args:
            negative_yield_value (float, optional): Yield value to assign to unlabeled negatives. Defaults to 0.0.
            mod_data_point_role_column_name (str, optional): Override for the column name indicating data point role.
            augmented_target_column_name (str, optional): Override for the column name for regression target.
            true_regression_column_name (str, optional): Override for the column name for true regression values.

        Returns:
            pd.DataFrame: Combined dataset with noisy negatives for regression training.

        Raises:
            KeyError: If the expected role column is not found in spy_inf_train_data.
        """
        mod_data_point_role_column_name = mod_data_point_role_column_name or self.mod_data_point_role_column
        augmented_target_column_name = augmented_target_column_name or self.augmented_target_column
        true_regression_column_name = true_regression_column_name or self.known_yield_column


        known_pos = self.known_positives.copy()
        known_pos[augmented_target_column_name] = known_pos[true_regression_column_name]

        unlabeled_roles = ["unlabeled negative", "unlabeled positive"]
        unlabeled_dp = self.spy_inf_train_data.copy()
        if mod_data_point_role_column_name not in unlabeled_dp.columns:
            raise KeyError(f"Expected column '{mod_data_point_role_column_name}' not found in spy_inf_train_data.")
        unlabeled_dp = unlabeled_dp[unlabeled_dp[mod_data_point_role_column_name].isin(unlabeled_roles)].copy()

        # Assign fixed negative yield value for all unlabeled data (Naïve assumption)
        unlabeled_dp[augmented_target_column_name] = negative_yield_value

        final_dataset = pd.concat([known_pos, unlabeled_dp], ignore_index=False)
        if self.logger:
            self.logger._log_dataframe_as_artifact(final_dataset, "reg_unlabeled_as_negative_training_dataset.csv")

        validate_split_integrity([known_pos, unlabeled_dp], [final_dataset])

        return final_dataset


