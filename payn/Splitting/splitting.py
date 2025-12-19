import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from typing import Generator, Tuple, Dict, Optional, List, Any, Union
from payn.Logging.logging import Logger
from payn.DataSchema.dataschema import validate_dataframe, DataSchema, verify_no_leakage, validate_split_integrity

# Butina Splitting
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina


class DataSplitting:
    """
    Class for performing data splitting operations.

    Supports multiple splitting strategies including:
    - K-Fold Cross-Validation
    - Random Train/Validation/Test Split
    - Scaffold-based (Leave-One-Group-Out) Split
    - Butina Clustering Split (Chemical Similarity)

    Attributes:
        data (pd.DataFrame): The full dataset to be split.
        validation_size (Optional[float]): Fraction of the training data to use for validation.
        test_size (Optional[float]): Fraction of the data to use for testing.
        random_state (int): Seed for reproducibility.
        logger (Optional[Logger]): Logger instance for tracking split stats.
        application_mode (str): Usage mode ('training' or 'inference').
        n_splits (Optional[int]): Default number of folds for K-Fold.
        meta_column_name (str): Column name used to store split labels (e.g., 'role').
    """

    def __init__(self, data: pd.DataFrame, validation_size: float = None, test_size: float = None, random_state: int = 42,
                 logger: Logger = None, application_mode: str="training", n_splits: int = None, meta_column_name: str = "role") -> None:
        """
        Initialize the DataSplitting class.

        Args:
            data (pd.DataFrame): Dataframe to be split.
            validation_size (float): Default proportion of validation data within training data.
            test_size (float): Default proportion of data reserved for testing.
            random_state (int): Random state for reproducibility.
            logger (Logger): Instance of Logger class for logging purposes.
            application_mode (str): Context of usage ('training', 'inference').
            n_splits (int): Default number of folds for cross-validation.
            meta_column_name (str): Name of the column to store split roles.
        """
        self.data = data.copy()
        self.validation_size = validation_size
        self.test_size = test_size
        self.random_state = random_state
        self.logger = logger
        self.application_mode = application_mode
        # Optional parameters for kfold splitting and train-test-val split
        self.n_splits = n_splits
        self.meta_column_name = meta_column_name

    @classmethod
    def from_config(cls, config: dict, data: pd.DataFrame, logger: Optional[Logger] = None) -> "DataSplitting":
        """
        Initialize the DataSplitting class from a config object.

        Args:
            config (dict): Configuration dictionary containing splitting parameters.
            data (pd.DataFrame): Data to be split.
            logger (Logger, optional): Instance of Logger class for logging purposes.

        Returns:
            DataSplitting: Instance of the DataSplitting class.
        """
        return cls(
            data=data,
            validation_size= config["splitting"]["validation_size"],
            test_size=config["splitting"]["test_size"],
            random_state=config["general"]["random_seed"],
            application_mode = config["general"]["usage_mode"],
            logger=logger,
            n_splits=config["splitting"]["cross_validation_folds"],
            meta_column_name=config["meta_columns"]["meta_data_point_role"]
        )


    def kfold_train_val_test_split(self, n_splits: int = None, meta_column_name: str = None,
                                   application_mode: str = None,  schema: DataSchema = None) -> Generator[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
        """
        Perform K-Fold train-validation-test splits for cross-validation.
        Splits the data into N folds. In each iteration, one fold is the test set,
        and the remaining data is split into training and validation sets based
        on `self.validation_size`.

        Args:
            n_splits (int, 5): Number of folds for cross-validation.
            meta_column_name (str, optional): Name of the column used to label the role of each datapoint.
            application_mode (str, optional): Validate Dataframe against schema for training, validation and test.
            schema (DataSchema, optional): Schema to validate correct splitting into training, validation and test set.

        Yields:
            Generator[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
            A tuple (train_data, val_data, test_data) for each fold.
        """
        n_splits = n_splits or self.n_splits
        meta_column_name = meta_column_name or self.meta_column_name
        application_mode = application_mode or self.application_mode


        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        splits = []

        for fold_index, (train_val_idx, test_idx) in enumerate(kf.split(self.data)):
            # Create copies for each split to ensure immutability.
            train_val_data = self.data.iloc[train_val_idx].copy()
            test_data = self.data.iloc[test_idx].copy()

            # Further split train_val_data into train and validation sets.
            train_data, val_data = train_test_split(
                train_val_data,
                test_size=self.validation_size,
                random_state=self.random_state
            )
            # Label the datapoint role for traceability.
            test_data[meta_column_name] = f"test_fold_{fold_index}"
            train_data[meta_column_name] = f"train_fold_{fold_index}"
            val_data[meta_column_name] = f"validation_fold_{fold_index}"

            # Embedded schema validation if a schema is provided
            if schema:
                for df, name in zip([train_data, val_data, test_data], ["train", "validation", "test"]):
                    validate_dataframe(df, schema, mode=application_mode)
                    self.logger and self.logger.log_message(
                        f"Fold {fold_index}: {name} split validated against schema.")

            # Perform leakage checks (ensuring index sets are disjoint)
                verify_no_leakage(train=train_data, val=val_data, test=test_data, fold_index=fold_index, meta_column_name=meta_column_name)
                validate_split_integrity(input_dfs=[self.data], output_dfs=[train_data, val_data, test_data])

            splits.append((train_data, val_data, test_data))

            # Optionally log the datasets.
            if self.logger:
                self.logger.log_fold_data(train_data, val_data, test_data, fold_index)

            yield train_data, val_data, test_data


    def kfold_train_val_scaffold_test_split(self, column_for_scaffolds: str, val_size: float = None, meta_column_name: str = None,
                                             schema: DataSchema = None) -> Generator[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
        """
        Perform Leave-One-Group-Out cross-validation based on a scaffold column.

        Iterates through each unique value (scaffold) in `column_for_scaffolds`.
        In each fold, all rows with that scaffold become the test set.

        Args:
            val_size (float): Optional override for the validation set fraction.
            meta_column_name (str): Optional override for the metadata column name.
            column_for_scaffolds (str): The column defining the groups/scaffolds.
            schema (DataSchema): DataSchema object to validate the splits against.

        Yields:
            A tuple (train_data, val_data, test_data) for each scaffold fold.

        Raises:
            ValueError: If the scaffold column is missing.
        """
        val_size = val_size or self.validation_size
        meta_column_name = meta_column_name or self.meta_column_name

        if column_for_scaffolds not in self.data.columns:
            raise ValueError(f"Scaffold column '{column_for_scaffolds}' not found in data.")

        scaffolds = self.data[column_for_scaffolds].unique()
        n_splits = len(scaffolds)

        for fold_index, scaffold_group in enumerate(scaffolds):
            self.logger and self.logger.log_message(
                f"Processing scaffold fold {fold_index + 1}/{n_splits} (Group: {scaffold_group})")

            # Identify indices for the current test set (all rows with this scaffold)
            test_idx = self.data.index[self.data[column_for_scaffolds] == scaffold_group]
            # All other indices form the training and validation pool
            train_val_idx = self.data.index.difference(test_idx)

            # Create DataFrames and perform random train/val split (from SOP)
            train_val_data = self.data.iloc[train_val_idx].copy()
            test_data = self.data.iloc[test_idx].copy()

            train_data, val_data = train_test_split(
                train_val_data, test_size=val_size, random_state=self.random_state
            )

            # Labeling, Validation, and Logging (from SOP)
            test_data[meta_column_name] = f"test_fold_{fold_index}"
            train_data[meta_column_name] = f"train_fold_{fold_index}"
            val_data[meta_column_name] = f"validation_fold_{fold_index}"

            if schema:
                for df, name in zip([train_data, val_data, test_data], ["train", "validation", "test"]):
                    validate_dataframe(df, schema, mode="training")
                    self.logger and self.logger.log_message(f"Single split: {name} set validated against schema.")

                verify_no_leakage(train_data, val_data, test_data, fold_index=fold_index, meta_column_name=meta_column_name)
                validate_split_integrity(input_dfs=[self.data], output_dfs=[train_data, val_data, test_data])

            # Optionally log the splits.
            if self.logger:
                self.logger.log_fold_data(train_data, val_data, test_data, fold_index=fold_index)

            yield train_data, val_data, test_data


    def train_val_random_test_split(self, test_size: float = None, val_size: float = None,
                                    meta_column_name: str = None, schema: DataSchema = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Generates a single, validated train-validation-test split randomly.
        Args:
            test_size (float, optional): Proportion of the dataset to be allocated to the test split.
            val_size (float, optional): Proportion of the training set (after removing the test split) to be used as validation.
            meta_column_name (str, optional): Name of the column used to label datapoint roles.
            schema (DataSchema, optional): Schema to validate correct splitting into training, validation and test set.

        Returns:
        A tuple containing the (train_data, val_data, test_data) DataFrames.
        """
        meta_column_name = meta_column_name or self.meta_column_name
        val_size = val_size or self.validation_size
        test_size = test_size or self.test_size

        # Perform the splits, creating safe copies
        train_val_data, test_data = train_test_split(
            self.data,
            test_size=test_size,
            random_state=self.random_state
        )
        train_val_data = train_val_data.copy()
        test_data = test_data.copy()

        # The validation size is a fraction of the remaining train_val set.
        train_data, val_data = train_test_split(
            train_val_data,
            test_size=val_size,
            random_state=self.random_state
        )
        train_data = train_data.copy()
        val_data = val_data.copy()

        train_data[meta_column_name] = "train"
        val_data[meta_column_name] = "validation"
        test_data[meta_column_name] = "test"

        if schema:
            for df, name in zip([train_data, val_data, test_data], ["train", "validation", "test"]):
                validate_dataframe(df, schema, mode="training")
                self.logger and self.logger.log_message(f"Single split: {name} set validated against schema.")

            verify_no_leakage(train_data, val_data, test_data, fold_index=-1, meta_column_name=meta_column_name)
            validate_split_integrity(input_dfs=[self.data], output_dfs=[train_data, val_data, test_data])

        # Optionally log the splits.
        if self.logger:
            self.logger.log_fold_data(train_data, val_data, test_data, fold_index=-1)

        return train_data, val_data, test_data



    def train_val_butina_test_split(self, fp_clustering_column: str, cutoff: float, test_size: float = None, val_size: float = None, meta_column_name: str = None,
                                    schema: DataSchema = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generates a single train-val-test split using Butina clustering on pre-computed fingerprints.

            This method partitions the dataset into a training/validation set and a
            chemically distinct test set based on the similarity of existing feature vectors.
            It ensures that entire molecular scaffolds are kept within the same set.

            Reference:
            Based on the deepchem implementation of Butina splitting.

            Args:
                schema (DataSchema): An optional DataSchema object to validate the splits against.
                test_size (float): Optional override for the test set fraction.
                val_size (float): Optional override for the validation set fraction.
                meta_column_name (str): Optional override for the metadata column name.
                fp_clustering_column (str): Column name containing pre-computed fingerprints for clustering.
                cutoff (float): Butina clustering cutoff.

            Returns:
                A tuple containing the (train_data, val_data, test_data) DataFrames.

            Raises:
                ValueError: If the fingerprint column is missing or split results in empty sets.
        """

        test_size = test_size or self.test_size
        val_size = val_size or self.validation_size
        meta_column_name = meta_column_name or self.meta_column_name

        if fp_clustering_column not in self.data.columns:
            raise ValueError(f"Fingerprint column '{fp_clustering_column}' not found for Butina splitting.")

        # Convert pre-computed fingerprints into RDKit BitVect objects necessary for the Tanimoto similarity calculation.
        fps_as_lists = self.data[fp_clustering_column].tolist()
        bit_vects = []
        for fp_list in fps_as_lists:
            bit_vector = DataStructs.ExplicitBitVect(len(fp_list))
            on_bits = [i for i, bit in enumerate(fp_list) if bit == 1]
            bit_vector.SetBitsFromList(on_bits)
            bit_vects.append(bit_vector)

        # Perform Butina clustering
        dists = []
        num_fps = len(bit_vects)
        for i in range(1, num_fps):
            sims = DataStructs.BulkTanimotoSimilarity(bit_vects[i], bit_vects[:i])
            dists.extend([1 - x for x in sims])

        clusters = Butina.ClusterData(data=dists, nPts=num_fps, distThresh=cutoff, isDistData=True)
        clusters = sorted(clusters, key=len, reverse=True)

        intended_train_val_size = int(len(self.data) * (1-self.test_size))
        # Assign clusters to train/val and test sets
        train_val_indices, test_indices = [], []

        for cluster in clusters:
            if len(train_val_indices) + len(cluster) <= intended_train_val_size:
                train_val_indices.extend(cluster)
            else:
                test_indices.extend(cluster)

        train_val_data = self.data.iloc[train_val_indices].copy()
        test_data = self.data.iloc[test_indices].copy()

        # Step 5: Perform standard random split for train and validation sets
        train_data, val_data = train_test_split(
            train_val_data, test_size=val_size, random_state=self.random_state
        )
        train_data = train_data.copy()
        val_data = val_data.copy()

        train_data[meta_column_name] = "train"
        val_data[meta_column_name] = "validation"
        test_data[meta_column_name] = "test"

        if train_data.empty or val_data.empty or test_data.empty:
            raise ValueError(
                "A data split resulted in one or more empty DataFrames. "
                "This can happen with scaffold splits on small or highly clustered datasets. "
                "Please check your dataset, test_size, and Butina cutoff."
            )

        if schema:
            for df, name in zip([train_data, val_data, test_data], ["train", "validation", "test"]):
                validate_dataframe(df, schema, mode="training")
                self.logger and self.logger.log_message(f"Single split: {name} set validated against schema.")

            verify_no_leakage(train_data, val_data, test_data, fold_index=-1, meta_column_name=meta_column_name)
            validate_split_integrity(input_dfs=[self.data], output_dfs=[train_data, val_data, test_data])

        # Optionally log the splits.
        if self.logger:
            self.logger.log_fold_data(train_data, val_data, test_data, fold_index=-1)

        return train_data, val_data, test_data


