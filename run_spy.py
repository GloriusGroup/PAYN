"""
PAYN Orchestrator: Positive-Unlabeled Learning for Organic Chemistry.

This script executes the complete PAYN workflow:
1. Featurization of chemical data.
2. K-Fold Cross Validation.
3. "Spy" infiltration to identify reliable negatives from unlabeled data.
4. Regression modeling on the augmented dataset.
5. Benchmarking against True Labels and Positives-Only baselines.

Results are tracked via MLflow.
"""
import time
import mlflow
import os

from payn.ConfigLoader.configloader import ConfigLoader
from payn.DataSchema.dataschema import DataSchema, validate_dataframe
from payn.Evaluation.evaluator import Evaluator
from payn.Featurisation.featurisation import Featurisation
from payn.Logging.logging import Logger
from payn.Recombination.datarecombination import DataRecombination
from payn.Splitting.splitting import DataSplitting
from payn.Splitting.spysplitting import SpySplitting

from payn.AugmentationModels.SpyModel import SpyModel
from payn.RegModel.regmodel import RegModel
from payn.AugmentationModels.SpyModel.augmen_negative_identifier import AugmenNegativeIdentifier
from payn.Optimization.optimization import BayesianOptimization
from payn.ConfigLoader.configArgParser import ConfigArgParser


import subprocess

### Naming Convention ###
# true_ -> unmodified data, known positive/negative data from ground truth
# spy_inf_ -> Spy_positive data infused into (training) data
# augmen_ -> augmented / predicted data from the spy model with spy_inf_ data

def main():
    """
        Main execution function for the PAYN workflow.

        Parses configuration, initializes MLflow, and iterates through K-Fold CV
        to train Spy models and downstream regression models.
    """

    config_loader = ConfigLoader("config.yaml")
    config = config_loader.get_all()

    n_threads = int(os.getenv("SLURM_CPUS_PER_TASK", -1))
    print(f"Number of threads: {n_threads}")

    # Initialize MLflow experiment and logger
    mlflow.set_experiment(f"{config['general']['user']}_Exp_{config['general']['experiment_id']}")
    mlflow.start_run(run_name=f"Dev_PAYN_{time.strftime('%d%m%Y-%H%M')}")

    # Log configuration parameters
    logger = Logger(config)
    logger.log_config_to_mlflow()

    # Create a DataSchema
    schema = DataSchema(config)

# --- Step 1: Featurize Data ---
    featuriser = Featurisation.from_config(config)
    featurised_df = featuriser.classify_binary(schema=schema)

# --- Step 2: Split Data (Outer Loop) ---
    data_splitter = DataSplitting.from_config(config, data=featurised_df, logger=logger)
    kfold_splits =data_splitter.kfold_train_val_test_split(schema=schema)

# --- Step 3: Iterate over each fold ---
    for fold, (true_train_data, true_val_data, true_test_data) in enumerate(kfold_splits):
        print(f"Processing fold {fold}")

        # --- Step 4: Spy Splitting (Inner Loop) ---
        spy_splitter = SpySplitting.from_config(config=config, data=true_train_data, logger=logger, positive_label=1)
        spy_data_splits = spy_splitter.split_data_with_controlled_PU_ratio(schema=schema)
        spy_inf_train_data = spy_splitter.spy_infiltration(true_pos_train_data=spy_data_splits["train"], unlabeled_data=spy_data_splits["unlabeled"],schema=schema)

        # --- Step 5: Spy Model Training ---
        spy_inf_model = SpyModel.from_config(config, logger=logger, fold_index=fold)

        # Bayesian Optimization for Spy Model
        with mlflow.start_run(run_name=f"Optimization_Spy_Model_Fold_{fold}", nested=True):
            optimization_spy_inf_model = BayesianOptimization.from_config(target_model=spy_inf_model, logger=logger, config=config)
            trained_spy_inf_model = optimization_spy_inf_model.optimize(train_data=spy_inf_train_data, val_data=true_val_data, test_data=true_test_data)

        # --- Step 6: Identify Reliable Negatives ---
        with mlflow.start_run(run_name=f"Augmented_Negatives_Fold_{fold}", nested=True):
            augmen_identifier = AugmenNegativeIdentifier.from_config(config, trained_spy_inf_model, logger=logger)
            spy_inf_train_data_predicitions = augmen_identifier.predict_augmen_probabilities(spy_inf_train_data)
            augmen_negatives_threshold = augmen_identifier.find_augmen_threshold(spy_inf_train_data_predicitions)

            # Extract reliable negatives and known positives.
            augmen_negatives, known_positives, undecisives = augmen_identifier.get_augmen_negatives_and_known_positives(spy_inf_train_data_predicitions,threshold=augmen_negatives_threshold)


        with mlflow.start_run(run_name=f"Evaluation_Fold_{fold }", nested=True):
            evaluator = Evaluator.from_config(config=config, logger=logger, fold_index=fold, training_mode=True)
            eval_results = evaluator.evaluate(true_data=true_train_data,
                                              augmen_negatives=augmen_negatives,
                                              known_positives=known_positives,
                                              undecisives=undecisives)
            logger.log_message(f"Fold {fold } Evaluation Results: {eval_results}")

        # --- Step 7: Generation of Regression Dataset ---
        data_recombiner = DataRecombination.from_config(config, spy_inf_train_data=spy_inf_train_data, augmented_negatives=augmen_negatives, known_positives=known_positives, logger=logger)

        augmented_negative_training_dataset = data_recombiner.generate_augmented_negative_set(negative_yield_value=0)

        # --- Step 8: Regression Model Training ---

        # 8a. Main Model: Augmented Negative Regression
        with mlflow.start_run(run_name=f"Optimization_Augmented_Negative_Regression_Model_Fold_{fold }", nested=True):
            augmented_negative_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold )
            optimization_augmented_negative_regression_model = BayesianOptimization.from_config(target_model=augmented_negative_regression_model, config=config, logger=logger)
            trained_augmented_negative_regression_model = optimization_augmented_negative_regression_model.optimize(train_data=augmented_negative_training_dataset, val_data=true_val_data, test_data=true_test_data)
            print("Finished evaluation of Augmented Negative Regression Model")

        # 8b. Benchmark: Unmodified (True) Data
        # Note: Manually instantiated to target 'true_role' and 'combined_features' directly
        with mlflow.start_run(run_name=f"Optimization_True_Regression_Model_Fold_{fold}", nested=True):
            true_regression_model = RegModel(eval_metric=config["reg_model"]["eval_metric"], random_state=config["general"]["random_seed"], verbose=config["general"]["verbose"], fold_index=f"{fold}",
                                             logger=logger, feature_column_name=config["featurisation"]["combined_features_column_name"], training_target_column_name=config["dataset"]["target_column"],
                                             validation_target_column_name=config["dataset"]["target_column"], metrics_list=config["reg_model"]["all_metrics"])
            optimization_true_regression_model = BayesianOptimization(target_model=true_regression_model, logger=logger, random_state=config["general"]["random_seed"], feature_column_name=config["featurisation"]["combined_features_column_name"],
                                                                      training_target_column_name=config["dataset"]["target_column"], evaluation_target_column_name=config["dataset"]["target_column"],
                                                                      optimization_type=config["optimisation"]["type"], optimisation_iterations=config["optimisation"]["iterations"], search_space=config["optimisation"]["search_space"],
                                                                      catboost_max_depth=config["catboost"]["max_depth"], catboost_max_iterations=config["catboost"]["max_iterations"], catboost_min_learning_rate=config["catboost"]["min_learning_rate"])
            trained_true_regression_model = optimization_true_regression_model.optimize(train_data=true_train_data, val_data=true_val_data, test_data=true_test_data)
            print("Finished evaluation of True Regression Model")

        # 8c. Benchmark: Positives Only
        with mlflow.start_run(run_name=f"Optimization_Known_Positives_Regression_Model_Fold_{fold}", nested=True):
            known_positives_regression_model =  RegModel(eval_metric=config["reg_model"]["eval_metric"], random_state=config["general"]["random_seed"],
                     verbose=config["general"]["verbose"], fold_index=f"{fold}",
                     logger=logger, feature_column_name=config["featurisation"]["combined_features_column_name"],
                     training_target_column_name=config["dataset"]["target_column"],
                     validation_target_column_name=config["dataset"]["target_column"],
                     metrics_list=config["reg_model"]["all_metrics"])

            optimization_known_positives_regression_model = BayesianOptimization(target_model=known_positives_regression_model, logger=logger, random_state=config["general"]["random_seed"], feature_column_name=config["featurisation"]["combined_features_column_name"],
                                                                      training_target_column_name=config["dataset"]["target_column"], evaluation_target_column_name=config["dataset"]["target_column"],
                                                                      optimization_type=config["optimisation"]["type"], optimisation_iterations=config["optimisation"]["iterations"], search_space=config["optimisation"]["search_space"],
                                                                      catboost_max_depth=config["catboost"]["max_depth"], catboost_max_iterations=config["catboost"]["max_iterations"], catboost_min_learning_rate=config["catboost"]["min_learning_rate"])
            trained_known_positives_regression_model = optimization_known_positives_regression_model.optimize(train_data=known_positives, val_data=true_val_data, test_data=true_test_data)
            print("Finished evaluation of Positives-only Regression Model")


            print(f"Fold {fold} finished")


    # End the MLflow run
    mlflow.end_run()
    print("PAYN Run Completed!")


if __name__ == '__main__':
    main()

