"""
Do usual calssification and identification of reliable negatives, but then alter recall or precision of reliable negatives
"""
import random
import pandas as pd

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

from sklearn import metrics
import subprocess

### Naming Convention ###
# true_ -> unmodified data, known positive/negative data from ground truth
# spy_inf_ -> Spy_positive data infused into (training) data
# augmen_ -> augmented / predicted data from the spy model with spy_inf_ data

def main():
    # DOCKER SPECIFIC
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://default_mlflow_server:5000"))
    #  mlflow.set_tracking_uri("file:///C:/Users/Jan/PycharmProjects/PAYN/mlruns")
    git_version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/app/PAYN").strip().decode("utf-8")
    # git_version = "local-dev"

    n_threads = int(os.getenv("SLURM_CPUS_PER_TASK", -1))
    print(f"Number of threads: {n_threads}")

    # Parse command-line arguments to override config.
    # Use the Docker-specific path
    arg_parser = ConfigArgParser("/app/PAYN/config.yaml")
    # arg_parser = ConfigArgParser("C:/Users/Jan/PycharmProjects/PAYN/config.yaml")

    # Load configuration
    args = arg_parser.parse_args()
    config = arg_parser.override_config(args)

    # Initialize MLflow experiment and logger
    mlflow.set_experiment(f"{config['general']['user']}_Exp_{config['general']['experiment_id']}")
    mlflow.start_run(run_name=f"Dev_PAYN_{time.strftime('%d%m%Y-%H%M')}")
    mlflow.log_params({
        "git_version": git_version,
        "slurm_job_id": os.getenv("SLURM_JOB_ID", "local_run"),
        "slurm_node": os.getenv("SLURMD_NODENAME", "local"),
        "overridden_params": {k: v for k, v in vars(args).items() if v is not None}
    })


    # Log configuration parameters
    logger = Logger(config)
    logger.log_config_to_mlflow()

    # Create a DataSchema instance from the config
    schema = DataSchema(config)

# Step 1: Featurize data
    featuriser = Featurisation.from_config(config)
    featurised_df = featuriser.classify_binary(schema=schema)



# Step 2: Split data
    data_splitter = DataSplitting.from_config(config, data=featurised_df, logger=logger)
    kfold_splits =data_splitter.kfold_train_val_test_split(schema=schema)


# Step 3: Iterate over each fold
    for fold, (true_train_data, true_val_data, true_test_data) in enumerate(kfold_splits):
        print(f"Processing fold {fold}")
# Step 4: Spy Splitting within each fold’s training data
        spy_splitter = SpySplitting.from_config(config=config, data=true_train_data, logger=logger, positive_label=1)
        spy_data_splits = spy_splitter.split_data_with_controlled_PU_ratio(schema=schema)
        spy_inf_train_data = spy_splitter.spy_infiltration(true_pos_train_data=spy_data_splits["train"], unlabeled_data=spy_data_splits["unlabeled"],schema=schema)

# Step 5: Spy Model Training
        spy_inf_model = SpyModel.from_config(config, logger=logger, fold_index=fold)

        # Initialize Bayesian Optimization
        with mlflow.start_run(run_name=f"Optimization_Spy_Model_Fold_{fold}", nested=True):
            optimization_spy_inf_model = BayesianOptimization.from_config(target_model=spy_inf_model, logger=logger, config=config)
            trained_spy_inf_model = optimization_spy_inf_model.optimize(train_data=spy_inf_train_data, val_data=true_val_data, test_data=true_test_data)

# Step 6: Identify reliable negatives in spy_inf_train_data
        with mlflow.start_run(run_name=f"Augmented_Negatives_Fold_{fold}", nested=True):
            augmen_identifier = AugmenNegativeIdentifier.from_config(config, trained_spy_inf_model, logger=logger)
            spy_inf_train_data_predicitions = augmen_identifier.predict_augmen_probabilities(spy_inf_train_data)
            augmen_negatives_threshold = augmen_identifier.find_augmen_threshold(spy_inf_train_data_predicitions)

            # Extract reliable negatives and known positives.
            augmen_negatives, known_positives, undecisives = augmen_identifier.get_augmen_negatives_and_known_positives(spy_inf_train_data_predicitions,threshold=augmen_negatives_threshold)

        ###################################
        #Changes done here
        ###################################
        # --- Configuration ---
        seed = config["general"]["random_seed"]
        true_col = config["meta_columns"]["meta_true_label_bin"]
        predicted_col = config["meta_columns"]["meta_augmented_bin"]
        random.seed(seed)

        metric = config["spy_model"]["metric_manipulation"]
        target_value = config["spy_model"]["target_value"]

        # --- Setup ---

        # Counts
        tn_current = augmen_negatives[augmen_negatives[true_col] == 0].shape[0]  # True Negatives (Correct RNs)
        fn_current = augmen_negatives[augmen_negatives[true_col] == 1].shape[0]  # False Negatives (Incorrect RNs)
        total_rn = augmen_negatives.shape[0]

        # Total actual negatives in existence (to calc recall)
        total_negatives_global = tn_current + undecisives[undecisives[true_col] == 0].shape[0]

        # Current Metrics
        current_precision = tn_current / total_rn if total_rn > 0 else 0
        current_recall = tn_current / total_negatives_global if total_negatives_global > 0 else 0

        print(f"Baseline -> Precision: {current_precision:.4f}, Recall: {current_recall:.4f}")
        print(f"Target   -> {metric}: {target_value:.4f} for {metric}")

        if target_value <= 0 or target_value > 1.0:
            raise ValueError("Target Value must be > 0 and <= 1.0")

        # --- Manipulation ---
        if metric == 'Precision':
            # Goal: Increase Precision, Keep Recall Constant
            # Strategy: Drop False Positives (Rows that are RN=0 but True=1)

            target_precision = target_value

            #calculate how many false negatives have to be dropped or added to reach required precision
            target_total_size = int(tn_current / target_value)
            target_fn_count = target_total_size - tn_current

            fn_diff = target_fn_count - fn_current #Calculate Difference (How many FNs to add or remove?)

            if fn_diff < 0:
                # We have too much noise. DROP False Positives.
                n_drop = abs(fn_diff)
                available_fn = augmen_negatives[augmen_negatives[true_col] == 1]

                if n_drop > len(available_fn):
                    print(f"Warning: Cannot reach target {target_value}. Dropping all available FNs.")
                    n_drop = len(available_fn)

                dropped_fn = available_fn.sample(n=n_drop, random_state=seed)
                augmen_negatives = augmen_negatives.drop(dropped_fn.index)
                print(f"Action: Dropped {n_drop} False negatives to increase Precision")

            elif fn_diff > 0:
                # We have too little noise. ADD False Positives from undecisives.
                n_add = abs(fn_diff)
                available_fn = undecisives[undecisives[true_col] == 1]

                if n_add > len(available_fn):
                    print(f"Warning: Cannot reach target {target_value}. Adding all available FNs from undecisives.")
                    n_add = len(available_fn)

                added_fn = available_fn.sample(n=n_add, random_state=seed)
                augmen_negatives = pd.concat([augmen_negatives, added_fn]).sample(frac=1, random_state=seed)
                print(f"Action: Added {n_add} False negatives from Undecisives to decrease Precision.")

            else:
                print("Action: No changes needed (Target matches Current).")

                # Verify
            new_tn = augmen_negatives[augmen_negatives[true_col] == 0].shape[0]
            new_total = augmen_negatives.shape[0]
            new_p = new_tn / new_total if new_total > 0 else 0
            print(f"Target Precision: {target_precision:.4f} | Actual New Precision: {new_p:.4f}")


        elif metric == 'Recall':
            # Goal: Increase Recall, Keep Precision Constant
            # Strategy: Add TN from undecisives, and add proportional FN from undecisives

            target_recall = target_value


            # 1. Calculate how many True Negatives (TP) we need to add to hit target Recall
            # target_R = (TP_current + TP_add) / Total_Negatives_Global
            # TP_add = (target_R * Total_Negatives_Global) - TP_current
            target_tn_count = int(target_value * total_negatives_global)
            tn_diff = target_tn_count - tn_current

            # 2. Calculate how many False Negatives (Positives) (FN) we need to add to maintain Precision
            # Noise_Factor = (1 - P) / P
            if current_precision > 0 and current_precision < 1.0:
                ratio = (1 - current_precision) / current_precision
                fn_diff = int(tn_diff * ratio)
            else:
                # If precision is 1.0, we add/drop 0 noise.
                # If precision is 0.0, we cannot maintain it while changing recall effectively without div/0.
                fn_diff = 0

            # 3. Execute
            if tn_diff > 0:
                # Target > Current -> Add Samples
                n_add_tn = abs(tn_diff)
                n_add_fn = abs(fn_diff)

                avail_tn = undecisives[undecisives[true_col] == 0]
                avail_fn = undecisives[undecisives[true_col] == 1]

                if n_add_tn > len(avail_tn) or n_add_fn > len(avail_fn):
                    print("Warning: Not enough data in undecisives to reach target Recall while maintaining Precision.")
                    # Logic to cap the addition can be added here if strict safety is needed
                    n_add_tn = min(n_add_tn, len(avail_tn))
                    n_add_fn = min(n_add_fn, len(avail_fn))

                new_tns = avail_tn.sample(n=n_add_tn, random_state=seed)
                new_fns = avail_fn.sample(n=n_add_fn, random_state=seed)

                augmen_negatives = pd.concat([augmen_negatives, new_tns, new_fns]).sample(frac=1, random_state=seed)
                print(f"Action: Added {n_add_tn} TNs and {n_add_fn} FNs to increase Recall.")

            elif tn_diff < 0:
                # Target < Current -> Drop Samples
                n_drop_tn = abs(tn_diff)
                n_drop_fn = abs(fn_diff)

                avail_tn = augmen_negatives[augmen_negatives[true_col] == 0]
                avail_fn = augmen_negatives[augmen_negatives[true_col] == 1]

                if n_drop_tn > len(avail_tn) or n_drop_fn > len(avail_fn):
                    # This generally shouldn't happen unless target is 0 or math is off
                    n_drop_tn = min(n_drop_tn, len(avail_tn))
                    n_drop_fn = min(n_drop_fn, len(avail_fn))

                dropped_tns = avail_tn.sample(n=n_drop_tn, random_state=seed)
                dropped_fns = avail_fn.sample(n=n_drop_fn, random_state=seed)

                augmen_negatives = augmen_negatives.drop(dropped_tns.index).drop(dropped_fns.index)
                print(f"Action: Dropped {n_drop_tn} TNs and {n_drop_fn} FNs to decrease Recall.")

            else:
                print("Action: No changes needed.")

            # Verify
            final_tn = augmen_negatives[augmen_negatives[true_col] == 0].shape[0]
            final_total = augmen_negatives.shape[0]

            new_p = final_tn / final_total if final_total > 0 else 0
            new_r = final_tn / total_negatives_global

            print(f"Previous Precision: {current_precision:.4f} | Actual New Precision: {new_p:.4f}")
            print(f"Target Recall: {target_recall:.4f} | New Recall: {new_r:.4f}")




        # with mlflow.start_run(run_name=f"Evaluation_Fold_{fold }", nested=True):
        #     evaluator = Evaluator.from_config(config=config, logger=logger, fold_index=fold, training_mode=True)
        #     eval_results = evaluator.evaluate(true_data=true_train_data,
        #                                       augmen_negatives=augmen_negatives,
        #                                       known_positives=known_positives,
        #                                       undecisives=undecisives)
        #     logger.log_message(f"Fold {fold } Evaluation Results: {eval_results}")

# Step 7: Generation of Regression Dataset
        # Create the DataRecombination instance from the config.
        data_recombiner = DataRecombination.from_config(config, spy_inf_train_data=spy_inf_train_data, augmented_negatives=augmen_negatives, known_positives=known_positives, logger=logger)

        augmented_negative_training_dataset = data_recombiner.generate_augmented_negative_set(negative_yield_value=0)
        # unlabeled_negative_training_dataset = data_recombiner.generate_unlabeled_as_negative_set(negative_yield_value=0)
        # TODO: Test other yield values for augmented negatives, based on certainty of the spy model?

# Step 8: Regression Model Training

        with mlflow.start_run(run_name=f"Optimization_Augmented_Negative_Regression_Model_Fold_{fold }", nested=True):
            augmented_negative_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold )
            optimization_augmented_negative_regression_model = BayesianOptimization.from_config(target_model=augmented_negative_regression_model, config=config, logger=logger)
            trained_augmented_negative_regression_model = optimization_augmented_negative_regression_model.optimize(train_data=augmented_negative_training_dataset, val_data=true_val_data, test_data=true_test_data)
            print("Finished evaluation of Augmented Negative Regression Model")


            print(f"Fold {fold} finished")

    # Step 7: Evaluation

    # # Step 8: Visualisation
    # # Visualisation of the data with classification bins
    # viz = Visualisation(data=featurised_df)
    # # viz.plot_yield_bins(yield_column="Output", positive_threshold=20,  title="Yield Bins Visualization")
    # viz.plot_yield_bins(yield_column="Output", positive_threshold=config["dataset"]["yield_classification_threshold"]*100, bin_size=10,  title="Yield Bins Visualization")


    # End the MLflow run
    mlflow.end_run()
    print("Yuchee!")




if __name__ == '__main__':
    main()

