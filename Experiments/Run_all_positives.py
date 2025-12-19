"""
Extreme case for ratio_pos_unlabeled to infinity

All Positives in Train_set become known positives, negatives are discarded.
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
    # DOCKER SPECIFIC
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://default_mlflow_server:5000"))
    # mlflow.set_tracking_uri("file:///C:/Users/Jan/PycharmProjects/PAYN/mlruns")

    git_version = 'unkown' # subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/app/PAYN").strip().decode("utf-8")
    # git_version = "local-dev"

    # Parse command-line arguments to override config.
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
        print(f"Processing fold {fold + 1}/{config['splitting']['cross_validation_folds']}")


        known_positives = true_train_data[true_train_data[config['meta_columns']['meta_true_label_bin']] == 1]


# Step 8: Regression Model Training

        # positives only regression run
        print('positives only regression run')
        known_positives['augm_yield'] = known_positives[config['dataset']['target_column']]
        with mlflow.start_run(run_name=f"Optimization_Known_Positives_Regression_Model_Fold_{fold + 1}", nested=True):
            known_positives_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_known_positives_regression_model = BayesianOptimization.from_config(target_model=known_positives_regression_model, config=config, logger=logger)
            trained_known_positives_regression_model = optimization_known_positives_regression_model.optimize(train_data=known_positives, val_data=true_val_data, test_data=true_test_data)






            print(f"Fold {fold + 1} finished")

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
