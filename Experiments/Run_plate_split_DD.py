"""
Split Doyle Dreher Data into plates
1 Plate with training
1 Plate with test or so
"""
import time
import mlflow
import os
from rdkit import Chem
import pandas as pd
from typing import List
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


def canonicalize(smiles_list):
    return {Chem.MolToSmiles(Chem.MolFromSmiles(sm)) for sm in smiles_list}

def plate_sort(df):
    # Define canonical SMILES sets for quick lookup
    plate_1_additives = canonicalize([
        'Cc1ccon1','CCOC(=O)c1cc(C)on1','CCOC(=O)c1onc(C)c1',
        'o1cc(cn1)c2ccccc2','o1ccc(n1)c2ccccc2','o1nccc1c2ccccc2'
    ])
    plate_2_additives = canonicalize([
        'Cc1onc(C)c1','Cc1oncc1','CCOC(=O)c1ccon1','CCOC(=O)c1cnoc1C',
        'CCOC(=O)c1conc1','COC(=O)c1oncc1','o1cc2ccccc2n1','o1ncc2ccccc12'
    ])
    plate_3_additives = canonicalize([
        'C(N(Cc1ccccc1)c2ccon2)c3ccccc3','C(N(Cc1ccccc1)c2oncc2)c3ccccc3',
        'Cc1cc(on1)c2ccccc2','Cc1onc(c1)n2cccc2','CCOC(=O)c1onc(OC)c1',
        'COC(=O)c1cc(on1)c2occc2','COC(=O)c1cc(on1)c2sccc2','Fc1cccc(F)c1c2oncc2'
    ])

    # Canonicalize the Additive column once
    df = df.copy()
    df['Additive_canon'] = df['Additive'].apply(lambda sm: Chem.MolToSmiles(Chem.MolFromSmiles(sm)))

    # Filter DataFrames
    df_plate_1 = df[df['Additive_canon'].isin(plate_1_additives)].drop(columns=['Additive_canon'])
    df_plate_2 = df[df['Additive_canon'].isin(plate_2_additives)].drop(columns=['Additive_canon'])
    df_plate_3 = df[df['Additive_canon'].isin(plate_3_additives)].drop(columns=['Additive_canon'])

    return df_plate_1, df_plate_2, df_plate_3

def plate_split(df_list : List[pd.DataFrame], validation_size : float,random : int = 42):
    for idx in range(len(df_list)):
        test = df_list[idx]
        train_val = df_list[:idx] + df_list[idx+1:]
        train_val = pd.concat(train_val, axis=0, ignore_index=True)
        val = train_val.sample(frac=validation_size, random_state=random)
        train = train_val.drop(val.index)
        yield train, val, test

### Naming Convention ###
# true_ -> unmodified data, known positive/negative data from ground truth
# spy_inf_ -> Spy_positive data infused into (training) data
# augmen_ -> augmented / predicted data from the spy model with spy_inf_ data

def main():
    # DOCKER SPECIFIC
    # mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://default_mlflow_server:5000"))
    mlflow.set_tracking_uri("file:///C:/Users/Jan/PycharmProjects/PAYN/mlruns")

    # git_version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/app/PAYN").strip().decode("utf-8")
    git_version = "local-dev"

    # Parse command-line arguments to override config.
    # arg_parser = ConfigArgParser("/app/PAYN/config.yaml")
    arg_parser = ConfigArgParser("C:/Users/Jan/PycharmProjects/PAYN/config.yaml")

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



# Step 2: Split data -> this is changed
    df_plate_1, df_plate_2, df_plate_3 = plate_sort(featurised_df)

    plate_splits = plate_split([df_plate_1, df_plate_2, df_plate_3], 0.1)


# Step 3: Iterate over each fold
    for fold, (true_train_data, true_val_data, true_test_data) in enumerate(plate_splits):
        print(f"Processing fold {fold + 1}/{config['splitting']['cross_validation_folds']}")

# Step 4: Spy Splitting within each fold’s training data
        spy_splitter = SpySplitting.from_config(config=config, data=true_train_data, logger=logger, positive_label=1)
        spy_data_splits = spy_splitter.split_data(schema=schema)
        spy_inf_train_data = spy_splitter.spy_infiltration(true_pos_train_data=spy_data_splits["train"],unlabeled_data=spy_data_splits["unlabeled"], schema=schema)

        # Step 5: Spy Model Training
        spy_inf_model = SpyModel.from_config(config, logger=logger, fold_index=fold + 1)


        # Initialize Bayesian Optimization
        with mlflow.start_run(run_name=f"Optimization_Spy_Model_Fold_{fold + 1}", nested=True):
            optimization_spy_inf_model = BayesianOptimization.from_config(target_model=spy_inf_model, logger=logger, config=config)
            trained_spy_inf_model = optimization_spy_inf_model.optimize(train_data=spy_inf_train_data, val_data=true_val_data, test_data=true_test_data)

# Step 6: Identify reliable negatives in spy_inf_train_data
        with mlflow.start_run(run_name=f"Augmented_Negatives_Fold_{fold + 1}", nested=True):
            augmen_identifier = AugmenNegativeIdentifier.from_config(config, trained_spy_inf_model, logger=logger)
            spy_inf_train_data_predicitions = augmen_identifier.predict_augmen_probabilities(spy_inf_train_data)
            augmen_negatives_threshold = augmen_identifier.find_augmen_threshold(spy_inf_train_data_predicitions)

            # Extract reliable negatives and known positives.
            augmen_negatives, known_positives, undecisives = augmen_identifier.get_augmen_negatives_and_known_positives(spy_inf_train_data_predicitions,threshold=augmen_negatives_threshold)


        with mlflow.start_run(run_name=f"Evaluation_Fold_{fold + 1}", nested=True):
            evaluator = Evaluator.from_config(config=config, logger=logger, fold_index=fold + 1, training_mode=True)
            eval_results = evaluator.evaluate(true_data=true_train_data,
                                              augmen_negatives=augmen_negatives,
                                              known_positives=known_positives,
                                              undecisives=undecisives)
            logger.log_message(f"Fold {fold + 1} Evaluation Results: {eval_results}")

# Step 7: Generation of Regression Dataset
        # Create the DataRecombination instance from the config.
        data_recombiner = DataRecombination.from_config(config, spy_inf_train_data=spy_inf_train_data, augmented_negatives=augmen_negatives, known_positives=known_positives, logger=logger)

        augmented_negative_training_dataset = data_recombiner.generate_augmented_negative_set(negative_yield_value=config["dataset"]["yield_classification_threshold"] / 2)
        unlabeled_negative_training_dataset = data_recombiner.generate_unlabeled_as_negative_set(negative_yield_value=config["dataset"]["yield_classification_threshold"] / 2)
        # TODO: Test other yield values for augmented negatives, based on certainty of the spy model?

# Step 8: Regression Model Training

        with mlflow.start_run(run_name=f"Optimization_Augmented_Negative_Regression_Model_Fold_{fold + 1}", nested=True):
            augmented_negative_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_augmented_negative_regression_model = BayesianOptimization.from_config(target_model=augmented_negative_regression_model, config=config, logger=logger)
            trained_augmented_negative_regression_model = optimization_augmented_negative_regression_model.optimize(train_data=augmented_negative_training_dataset, val_data=true_val_data, test_data=true_test_data)


        with mlflow.start_run(run_name=f"Optimization_Unlabeled_Negative_Regression_Model_Fold_{fold + 1}", nested=True):
            unlabeled_negative_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_unlabeled_negative_regression_model = BayesianOptimization.from_config(target_model=unlabeled_negative_regression_model, config=config, logger=logger)
            trained_unlabeled_negative_regression_model = optimization_unlabeled_negative_regression_model.optimize( train_data=unlabeled_negative_training_dataset, val_data=true_val_data, test_data=true_test_data)

        # Comparison to unmodified data
        with mlflow.start_run(run_name=f"Optimization_True_Regression_Model_Fold_{fold + 1}", nested=True):
            true_regression_model = RegModel(eval_metric=config["reg_model"]["eval_metric"],random_state=config["general"]["random_seed"],
                                             verbose=config["general"]["verbose"], fold_index=f"{fold + 1}",logger=logger,
                                             feature_column_name=config["featurisation"]["combined_features_column_name"],training_target_column_name=config["dataset"]["target_column"],
                                             validation_target_column_name=config["dataset"]["target_column"],metrics_list=config["reg_model"]["all_metrics"])

            optimization_true_regression_model = BayesianOptimization(target_model=true_regression_model,logger=logger,random_state=config["general"]["random_seed"],feature_column_name=config["featurisation"]["combined_features_column_name"],
                                                                      training_target_column_name=config["dataset"]["target_column"],evaluation_target_column_name=config["dataset"]["target_column"],
                                                                      optimization_type=config["optimisation"]["type"], optimisation_iterations=config["optimisation"]["iterations"],search_space=config["optimisation"]["search_space"],catboost_max_depth=config["catboost"]["max_depth"],
                                                                      catboost_max_iterations=config["catboost"]["max_iterations"],catboost_min_learning_rate=config["catboost"]["min_learning_rate"])

            trained_true_regression_model = optimization_true_regression_model.optimize(train_data=true_train_data,
                                                                                        val_data=true_val_data,
                                                                                        test_data=true_test_data)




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

