import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from payn.Logging.logging import Logger
from typing import Tuple, Any, Optional, Dict, List



class AugmenNegativeIdentifier:
    """
    Identifies augmented (augmen_) reliable negatives using the Spy technique and an optimized threshold.

    Attributes:
        model (CatBoostClassifier): The trained Spy model.
        spy_tolerance (float): The acceptable proportion of spies within the reliable negatives.
        logger (Logger, optional): Logger instance for logging messages and artifacts.
        feature_column_name (str, optional): Default column name for input features.
        mod_data_point_role_column_name (str, optional): Default column name indicating each data point's role.
        probability_class_1_column_name (str, optional): Default column name for the predicted probability of class 1.
        mod_prediction_class_column_name (str, optional): Default column name for the predicted class.
        augmented_bin_column_name (str, optional): Default column name for the binary augmented label.
        augmented_role_column_name (str, optional): Default column name for the augmented role label.
    """

    def __init__(self, model: CatBoostClassifier, spy_tolerance: float = 0.05, logger: Optional[Logger] = None,
                 feature_column_name: Optional[str] = None,
                 mod_data_point_role_column_name: Optional[str] = None,
                 probability_class_1_column_name: Optional[str] = None,
                 mod_prediction_class_column_name: Optional[str] = None,
                 augmented_bin_column_name: Optional[str] = None,
                 augmented_role_column_name: Optional[str] = None) -> None:
        """
        Initialize the AugmenNegativeIdentifier.

        Args:
            model (CatBoostClassifier): Trained Spy model.
            spy_tolerance (float, optional): Tolerance for spy inclusion in negatives.
            logger (Logger, optional): Logger instance for tracking and logging.
            feature_column_name (str, optional): Column name for input features.
            mod_data_point_role_column_name (str, optional): Column name for data point role.
            probability_class_1_column_name (str, optional): Column name for probability predictions for class 1.
            mod_prediction_class_column_name (str, optional): Column name for predicted class.
            augmented_bin_column_name (str, optional): Column name for binary augmented labels.
            augmented_role_column_name (str, optional): Column name for augmented role labels.
        """
        self.model = model
        self.spy_tolerance = spy_tolerance
        self.logger = logger

        # Optional parameters for classification; if not provided, they can be set later.
        self.feature_column_name = feature_column_name
        self.mod_data_point_role_column_name = mod_data_point_role_column_name
        self.probability_class_1_column_name = probability_class_1_column_name
        self.mod_prediction_class_column_name = mod_prediction_class_column_name
        self.augmented_bin_column_name = augmented_bin_column_name
        self.augmented_role_column_name = augmented_role_column_name

    @classmethod
    def from_config(cls, config: Dict[str, Any], model: CatBoostClassifier,
                    logger: Optional[Logger] = None) -> "AugmenNegativeIdentifier":
        """
        Alternative constructor that extracts the required parameters from a config object.

        The configuration dictionary is expected to have keys "spy_splitting" and "meta_columns" with appropriate entries.

        Args:
            config (Dict[str, Any]): Configuration dictionary.
            model (CatBoostClassifier): Trained Spy model.
            logger (Logger, optional): Logger instance.

        Returns:
            AugmenNegativeIdentifier: A new instance configured from the provided config.
        """

        return cls(
            model=model,
            spy_tolerance=config["spy_splitting"]["spy_tolerance"],
            logger=logger,
            feature_column_name = config["featurisation"]["combined_features_column_name"],
            mod_data_point_role_column_name = config["meta_columns"]["meta_mod_data_point_role"],
            probability_class_1_column_name = config["meta_columns"]["meta_mod_probability_1"],
            mod_prediction_class_column_name = config["meta_columns"]["meta_mod_prediction_class"],
            augmented_bin_column_name = config["meta_columns"]["meta_augmented_bin"],
            augmented_role_column_name = config["meta_columns"]["meta_augmented_role"]
        )

    def predict_augmen_probabilities(
        self,
        spy_inf_data: pd.DataFrame,
        feature_column_name: Optional[str] = None,
        mod_prediction_class_column_name: Optional[str] = None,
        probability_class_1_column_name: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Predict probabilities and labels for spy-infused training data.

        The method adds two columns to a copy of the input DataFrame:
        one for predicted classes and one for the predicted probabilities for class 1.

        Args:
            spy_inf_data (pd.DataFrame): Spy-infused training data.
            feature_column_name (str): Name of the column containing input features.
            mod_prediction_class_column_name (Optional[str]): Override for predicted class column name.
            probability_class_1_column_name (Optional[str]): Override for probability column name.

        Returns:
            pd.DataFrame: A new DataFrame with predicted class and probability columns appended.

        Raises:
            KeyError: If the feature column is not found in the data.
            Exception: Propagates any exceptions raised during prediction.
        """
        mod_pred_col = mod_prediction_class_column_name or self.mod_prediction_class_column_name
        prob_class1_col = probability_class_1_column_name or self.probability_class_1_column_name
        feature_column_name = feature_column_name or self.feature_column_name
        if feature_column_name not in spy_inf_data.columns:
            raise KeyError(f"Feature column '{feature_column_name}' not found in data.")

        result_df = spy_inf_data.copy()
        features = result_df[feature_column_name].tolist()

        try:
            pred_class = self.model.predict(features, prediction_type='Class')
            # CatBoost .predict(prediction_type='Probability') returns shape (N, 2), we want class 1
            pred_prob = self.model.predict(features, prediction_type='Probability')[:, 1]
        except Exception as e:
            if self.logger:
                self.logger.log_message(f"Error during prediction: {e}")
            raise e

        result_df[mod_pred_col] = pred_class
        result_df[prob_class1_col] = pred_prob
        return result_df

    def find_augmen_threshold(
        self,
        spy_inf_data: pd.DataFrame,
        mod_data_point_role_column_name: Optional[str] = None,
        probability_class_1_column_name: Optional[str] = None
    ) -> float:
        """
        Find the optimal threshold for classifying augmented negatives.

        The threshold is determined by sorting the predicted probabilities for examples with
        a data point role of "unlabeled spy" and selecting the value at an index defined by the spy tolerance.
        If the computed threshold exceeds 0.5, it is set to 0.5.

        Args:
            spy_inf_data (pd.DataFrame): Data with predicted probabilities.
            mod_data_point_role_column_name (str, optional): Override for the data point role column name.
            probability_class_1_column_name (str, optional): Override for the probability column name.

        Returns:
            float: The determined threshold.

        Raises:
            KeyError: If the role column is not found in the data.
            ValueError: If no spy data is found.
        """
        role_col = mod_data_point_role_column_name or self.mod_data_point_role_column_name
        prob_class1_col = probability_class_1_column_name or self.probability_class_1_column_name

        if role_col not in spy_inf_data.columns:
            raise KeyError(f"Expected column '{role_col}' not found in data.")

        spy_data = spy_inf_data[spy_inf_data[role_col] == "unlabeled spy"]
        probability_values = spy_data[prob_class1_col].values

        if len(probability_values) == 0:
            raise ValueError("No spy data found to calculate threshold.")

        num_spies_to_catch = int(len(spy_data) * (self.spy_tolerance))
        sorted_probabilities = sorted(probability_values)
        threshold = sorted_probabilities[num_spies_to_catch]

        if threshold > 0.5:
            threshold = 0.5
            if self.logger:
                self.logger.log_message("Threshold is higher than 0.5; setting to 0.5")
        if self.logger:
            self.logger.log_threshold(threshold)
        return threshold

    def filter_augmented_negatives_and_known_positives(
        self,
        spy_inf_data: pd.DataFrame,
        augmented_role_column_name: Optional[str] = None,
        mod_data_point_role_column_name: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Filter the augmented negatives from spy-infused data by excluding known positives.
        Also, return the set of "undecisive" datapoints.

        Known positives are defined as rows where the data point role (from mod_data_point_role_column_name)
        is "unlabeled spy" or "true positive". For these rows, the augmented role is forcibly set to "known positive".
        The method returns three DataFrames:
          - filtered_augmented_negatives: rows with augmented role "reliable negative"
          - known_positives: rows with role in ["unlabeled spy", "true positive"]
          - undecisives: rows with augmented role "undecisive"

        Args:
            spy_inf_data (pd.DataFrame): Spy-infused DataFrame containing meta columns.
            augmented_role_column_name (str, optional): Override for the augmented role column name.
            mod_data_point_role_column_name (str, optional): Override for the data point role column name.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (filtered_negatives, known_positives, undecisives).

        Raises:
            KeyError: If expected columns are missing.
        """
        role_col = mod_data_point_role_column_name or self.mod_data_point_role_column_name
        aug_role_col = augmented_role_column_name or self.augmented_role_column_name

        for col in [role_col, aug_role_col]:
            if col not in spy_inf_data.columns:
                raise KeyError(f"Expected column '{col}' not found in data.")

        known_positive_roles = ["unlabeled spy", "true positive"]
        updated_df = spy_inf_data.copy()

        updated_df[aug_role_col] = np.where(
            updated_df[role_col].isin(known_positive_roles),
            "known positive",
            updated_df[aug_role_col]
        )
        known_positives = updated_df[updated_df[role_col].isin(known_positive_roles)].copy()
        filtered_negatives = updated_df[updated_df[aug_role_col] == "reliable negative"].copy()
        undecisives = updated_df[updated_df[aug_role_col] == "undecisive"].copy() # Only needed for Evaluation

        if self.logger:
            self.logger._log_dataframe_as_artifact(updated_df, "spy_inf_data.csv")
            self.logger._log_dataframe_as_artifact(known_positives, "true_positives_and_unlabeled_spy.csv")
            self.logger._log_dataframe_as_artifact(filtered_negatives, "augmented_negatives.csv")
            self.logger._log_dataframe_as_artifact(undecisives, "undecisive_datapoints.csv")

        return filtered_negatives, known_positives, undecisives

    def get_augmen_negatives_and_known_positives(
        self,
        spy_inf_data: pd.DataFrame,
        threshold: float,
        augmented_bin_column_name: Optional[str] = None,
        augmented_role_column_name: Optional[str] = None,
        probability_class_1_column_name: Optional[str] = None,
        mod_data_point_role_column_name: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
    Extract augmented reliable negatives, known positives, and undecisive datapoints based on a threshold.

    The method creates a new binary column (augmented_bin_column_name) for augmented labels based on whether
    the predicted probability (from probability_class_1_column_name) exceeds the threshold. It then assigns an augmented
    role ("reliable negative" if binary label is 0; otherwise "undecisive") and calls the filtering function to separate
    known positives from reliable negatives and to collect undecisive datapoints.

    Args:
        spy_inf_data (pd.DataFrame): Spy-infused training data with probability predictions.
        threshold (float): Threshold for binary classification.
        augmented_bin_column_name (str, optional): Override for the binary augmented column name.
        augmented_role_column_name (str, optional): Override for the augmented role column name.
        probability_class_1_column_name (str, optional): Override for the probability column name.
        mod_data_point_role_column_name (str, optional): Override for the data point role column name.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (augmen_reliable_negatives, known_positives, undecisives).
    """
        aug_bin_col = augmented_bin_column_name or self.augmented_bin_column_name
        aug_role_col = augmented_role_column_name or self.augmented_role_column_name
        prob_class1_col = probability_class_1_column_name or self.probability_class_1_column_name
        mod_data_role_col = mod_data_point_role_column_name or self.mod_data_point_role_column_name

        df = spy_inf_data.copy()
        df[aug_bin_col] = df[prob_class1_col].apply(lambda x: 1 if x > threshold else 0)
        df[aug_role_col] = df[aug_bin_col].apply(lambda x: "reliable negative" if x == 0 else "undecisive")

        return self.filter_augmented_negatives_and_known_positives(
            spy_inf_data=df,
            augmented_role_column_name=aug_role_col,
            mod_data_point_role_column_name=mod_data_role_col
        )