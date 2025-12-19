"""
The unlabeled set is supposed to have the same distribution as the natural HTE-dataset aka the chemical space

Solution:
-> Just split the dataset in unlabeled/labeled first and then discard negatives from labeled set
Issue:
-> Loosing Datapoints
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

# Step 4: Spy Splitting within each fold’s training data -> This part is altered!
        spy_splitter = SpySplitting.from_config(config=config, data=true_train_data, logger=logger, positive_label=1)
        ###################################

        # Separate known positives and negatives
        pos_ges_ratio = true_train_data[true_train_data[config['meta_columns']['meta_true_label_bin']] == 1].shape[0] / true_train_data.shape[0]

        if config['spy_splitting']['ratio_pos_unlabeled']:
            pos_unlabeled_ratio = config['spy_splitting']['ratio_pos_unlabeled']
        elif config['spy_splitting']['num_labeled_pos']:
            pos_unlabeled_ratio = config['spy_splitting']['num_labeled_pos'] / (true_train_data.shape[0] - config['spy_splitting']['num_labeled_pos'])
        else:
            raise ValueError('No value defined  for pos_ size')

        split_ratio = pos_unlabeled_ratio / (pos_ges_ratio + pos_unlabeled_ratio)

        labeled_train_data = true_train_data.sample(frac=split_ratio, random_state=config['general']['random_seed'])
        unlabeled_train_data = true_train_data.drop(labeled_train_data.index)
        unlabeled_train_data.loc[
            unlabeled_train_data[config['meta_columns']['meta_true_label_bin']] == 0,
            config['meta_columns']['meta_mod_data_point_role']] = 'unlabeled negative'
        unlabeled_train_data.loc[
            unlabeled_train_data[config['meta_columns']['meta_true_label_bin']] == 1,
            config['meta_columns']['meta_mod_data_point_role']] = 'unlabeled positive'

        labeled_negative_train_data = labeled_train_data[labeled_train_data[config['meta_columns']['meta_true_label_bin']] == 0]
        pos_train_data = labeled_train_data.drop(labeled_negative_train_data.index)
        pos_train_data[config['meta_columns']['meta_mod_data_point_role']] = 'true positive'
        pos_train_data[config['meta_columns']['meta_mod_label_bin']] = 1

        ##################################

        # spy_data_splits = spy_splitter.split_data(schema=schema)
        spy_inf_train_data = spy_splitter.spy_infiltration(true_pos_train_data=pos_train_data, unlabeled_data=unlabeled_train_data)

        ##revert label to make unlabeled the positive class
        classification_threshold = config['dataset']['yield_classification_threshold'] * config['dataset']['yield_limit']

        spy_inf_train_data.loc[spy_inf_train_data[config['meta_columns']['meta_mod_label_bin']] == 0,config['meta_columns']['meta_mod_label_bin']] = 1
        spy_inf_train_data.loc[spy_inf_train_data[config['meta_columns']['meta_mod_data_point_role']] == 'true positive',config['meta_columns']['meta_mod_label_bin']] = 0

        # also val and test .(
        true_val_data.loc[true_val_data[config['dataset']['target_column']] <= classification_threshold, config['meta_columns']['meta_true_label_bin']] = 1
        true_val_data.loc[true_val_data[config['dataset']['target_column']] > classification_threshold, config['meta_columns']['meta_true_label_bin']] = 0

        true_test_data.loc[true_test_data[config['dataset']['target_column']] <= classification_threshold, config['meta_columns']['meta_true_label_bin']] = 1
        true_test_data.loc[true_test_data[config['dataset']['target_column']] > classification_threshold, config['meta_columns']['meta_true_label_bin']] = 0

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

            #set threshold
            spies = spy_inf_train_data_predicitions.loc[spy_inf_train_data_predicitions['spy_inf_role'] == 'unlabeled spy']
            threshold_spy = int(len(spies)- (len(spies) * config['spy_splitting']['spy_tolerance']))
            probabilities = sorted(spies['spy_inf_prob_1'])
            augmen_negatives_threshold = probabilities[threshold_spy]

            #find reliable negatives

            df = spy_inf_train_data_predicitions.copy()
            aug_bin_col = config['meta_columns']['meta_augmented_bin']
            prob_class1_col = config['meta_columns']['meta_mod_probability_1']
            aug_role_col = config['meta_columns']['meta_augmented_role']
            ####!!!!!!! change it all to make it correct
            df[aug_bin_col] = df[prob_class1_col].apply(lambda x: 0 if x >= augmen_negatives_threshold else 1)
            df[aug_role_col] = df[aug_bin_col].apply(lambda x: "reliable negative" if x == 0 else "undecisive")

            assigned_df = df.copy()
            known_pos_roles = ['true positive','unlabeled spy']

            known_positives = assigned_df.loc[assigned_df[config['meta_columns']['meta_mod_data_point_role']].isin(known_pos_roles)]
            assigned_df.drop(known_positives.index, axis=0, inplace=True)
            undecisives = assigned_df.loc[assigned_df[aug_role_col] == 'undecisive']
            augmen_negatives = assigned_df.loc[assigned_df[aug_role_col] == 'reliable negative']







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

        augmented_negative_training_dataset = data_recombiner.generate_augmented_negative_set(negative_yield_value=0.0)
        unlabeled_negative_training_dataset = data_recombiner.generate_unlabeled_as_negative_set(negative_yield_value=0.0)
        # TODO: Test other yield values for augmented negatives, based on certainty of the spy model?



# Step 8: Regression Model Training

        #PU Learning run
        print('PU augmentation run')
        with mlflow.start_run(run_name=f"Optimization_Augmented_Negative_Regression_Model_Fold_{fold + 1}", nested=True):
            augmented_negative_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_augmented_negative_regression_model = BayesianOptimization.from_config(target_model=augmented_negative_regression_model, config=config, logger=logger)
            trained_augmented_negative_regression_model = optimization_augmented_negative_regression_model.optimize(train_data=augmented_negative_training_dataset, val_data=true_val_data, test_data=true_test_data)

        # naive augmentation run
        print('naive augmentation run')
        with mlflow.start_run(run_name=f"Optimization_Unlabeled_Negative_Regression_Model_Fold_{fold + 1}", nested=True):
            unlabeled_negative_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_unlabeled_negative_regression_model = BayesianOptimization.from_config(target_model=unlabeled_negative_regression_model, config=config, logger=logger)
            trained_unlabeled_negative_regression_model = optimization_unlabeled_negative_regression_model.optimize( train_data=unlabeled_negative_training_dataset, val_data=true_val_data, test_data=true_test_data)

        # positives only regression run
        print('positives only regression run')
        known_positives['augm_yield'] = known_positives[config['dataset']['target_column']]
        with mlflow.start_run(run_name=f"Optimization_Known_Positives_Regression_Model_Fold_{fold + 1}", nested=True):
            known_positives_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_known_positives_regression_model = BayesianOptimization.from_config(target_model=known_positives_regression_model, config=config, logger=logger)
            trained_known_positives_regression_model = optimization_known_positives_regression_model.optimize(train_data=known_positives, val_data=true_val_data, test_data=true_test_data)

        # positives only regression run, positives only eval
        print('positives only regression run,  positives only eval')
        pos_val_data = true_val_data[true_val_data['true_bin'] ==1]
        pos_test_data = true_test_data[true_test_data['true_bin'] ==1]
        with mlflow.start_run(run_name=f"Optimization_Known_Positives_Pos_only_eval_Regression_Model_Fold_{fold + 1}", nested=True):
            known_positives_eval_regression_model = RegModel.from_config(config=config, logger=logger, fold_index=fold + 1)
            optimization_known_positives_eval_regression_model = BayesianOptimization.from_config(target_model=known_positives_eval_regression_model, config=config, logger=logger)
            trained_known_positives_eval_regression_model = optimization_known_positives_eval_regression_model.optimize(train_data=known_positives, val_data=pos_val_data, test_data=pos_test_data)



        # Comparison to unmodified data
        print('true run')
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