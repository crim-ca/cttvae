import os
import mlflow
import re
import logging
from eval import *

_log = logging.getLogger(__name__)


MLFLOW_SERVER_URL = "http://syngen.uwsgi.crim.ca/"
MLFLOW_TRACKING_USERNAME = "syngen"
MLFLOW_TRACKING_PASSWORD = "calcium"

mlflow.set_tracking_uri(MLFLOW_SERVER_URL)
mlflow.set_registry_uri(MLFLOW_SERVER_URL)

# Set authentication via environment variables
os.environ["MLFLOW_TRACKING_USERNAME"] = "syngen"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "calcium"

# Initialize MLflow Client
client = mlflow.MlflowClient()

print(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")


def get_next_version_number(experiment_name):
    """
    Retrieve the highest version number from past runs and increment it.
    """
    try:
        experiment = client.get_experiment_by_name(experiment_name)
        
        # version_1 if no experiment exists
        if experiment is None:
            return 1

        experiment_id = experiment.experiment_id
        runs = client.search_runs(experiment_id, order_by=["start_time DESC"])
        
        max_version = 0

        for run in runs:
            match = re.search(r"version_(\d+)", run.info.run_name)
            if match:
                version_num = int(match.group(1))
                max_version = max(max_version, version_num)

        return max_version + 1

    except Exception as e:
        print(f"Error retrieving version number: {e}")
        return 1  # Fallback to version_1


# ------------------ DATA GENERATION EXPERIMENT ------------------ #

def log_training_experiment(cfg:Config, datagen_method):
    """
    Logs for data generation experiments.
    """
    experiment_name = f"{cfg.datagen_method.name}_{cfg.dataset.name}_seed{cfg.seed}_train"

    # Get the next available version number
    next_version = get_next_version_number(experiment_name)
    run_name = f"version_{next_version}"

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        # Log parameters
        mlflow.log_params({
            "dataset_name": cfg.dataset.name,
            "generation_method": cfg.datagen_method.name,
            "seed": cfg.seed,
            "loss": 0.0,
            **cfg.datagen_method.params  # Log all parameters/hyperparameters
        })

        # Save & log the model if applicable
        if hasattr(datagen_method, "save"):
            model_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name)
            os.makedirs(model_dir, exist_ok=True)
            datagen_method.save(model_dir)
            mlflow.log_artifacts(model_dir, cfg.datagen_method.name)
            _log.info(f"'{cfg.datagen_method.name}' saved to :{cfg.paths.datagen_methods_dir}")


# ------------------ EVALUATION EXPERIMENT ------------------ #

def log_dataframe(df, temp_dir, file_name):
    """
    Logs a Pandas DataFrame to MLflow as an artifact.
    """
    os.makedirs(temp_dir, exist_ok=True)

    file_path = os.path.join(temp_dir, file_name)
    df.to_csv(file_path, index=False)

    mlflow.log_artifact(file_path, file_name)
    

def log_eval_experiment(cfg:Config, real_data, synthetic_data, test_data):
    """
    Evaluates the generated dataset and logs evaluation metrics under `eval`.
    """
    experiment_name = f"{cfg.datagen_method.name}_{cfg.dataset.name}_seed{cfg.seed}_eval"
    next_version = get_next_version_number(experiment_name)
    run_name = f"experiment_{cfg.sampling.method}_version_{next_version}"

    # Ensure experiment exists
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id

    mle_results = evaluate_mle(real_data, synthetic_data, test_data, cfg)
    _log.info(f"MLE scores calculated")

    avg_wd, avg_jsd, avg_wd_jsd = compute_density_error_WD_JSD(real_data, synthetic_data)
    _log.info(f"'WD average (numerical columns)': {avg_wd}, 'JSD average (categorical columns)': {avg_jsd}, 'Average both': {avg_wd_jsd}")

    avg_kst, avg_tvd, avg_kst_tvd = compute_density_error_KST_TVD(real_data, synthetic_data)
    _log.info(f"'KST average (numerical columns)': {avg_kst}, 'TVD average (categorical columns)': {avg_tvd}, 'Average both': {avg_kst_tvd}")

    corr_results, matrix_path, ft_distr_path = evaluate_correlation(real_data, synthetic_data, cfg)
    _log.info(f"Correlation Evaluation: {corr_results}")

    metrics = {
            'Average_Balanced_Accuracy_Real_All_Models': mle_results['Average Balanced Accuracy (Real)'].mean(),
            'Average_Balanced_Accuracy_Synthetic_All_Models': mle_results['Average Balanced Accuracy (Synthetic)'].mean(),
            'Average_Balanced_Accuracy_Diff_All_Models': mle_results['Average Balanced Accuracy Diff'].mean(),

            'Average_F1_Score_Class_0_Real_All_Models': mle_results['Average F1 Score (Class 0, Real)'].mean(),
            'Average_F1_Score_Class_0_Synthetic_All_Models': mle_results['Average F1 Score (Class 0, Synthetic)'].mean(),
            'Average_F1_Score_Diff_Class 0_All_Models': mle_results['Average F1 Score Diff (Class 0)'].mean(),

            'Average_F1_Score_Class_1_Real_All_Models': mle_results['Average F1 Score (Class 1, Real)'].mean(),
            'Average_F1_Score_Class_1_Synthetic_All_Models': mle_results['Average F1 Score (Class 1, Synthetic)'].mean(),
            'Average_F1_Score_Diff_Class 1_All_Models': mle_results['Average F1 Score Diff (Class 1)'].mean(),

            'Average_F1_Score_Real_All_Models': mle_results['Average F1 Score (Real)'].mean(),
            'Average_F1_Score_Synthetic_All_Models': mle_results['Average F1 Score (Synthetic)'].mean(),
            'Average_F1_Score_Diff_All_Models': mle_results['Average F1 Score Diff'].mean(),

            'Average_AUC_ROC_Real_All_Models': mle_results['Average AUC-ROC (Real)'].mean(),
            'Average_AUC_ROC_Synthetic_All_Models': mle_results['Average AUC-ROC (Synthetic)'].mean(),
            'Average_AUC_ROC_Diff_All_Models': mle_results['Average AUC-ROC Diff'].mean(),

            "Average_WD": avg_wd,
            "Average_JSD": avg_jsd,
            "Average_WD/JSD": avg_wd_jsd,
            "Average_KST": avg_kst,
            "Average_TVD": avg_tvd,
            "Average_KST/TVD": avg_kst_tvd,
            "Pearson_Pairwise_Correlation_Score": corr_results,
            # "Alpha-Precision": 0.0,
            # "Beta-Recall": 0.0,
        }

    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name):

        # log original train dataset
        train_dir = f"{cfg.paths.processed_data_dir}"
        train_filename = f"{cfg.dataset.splits.train.path}"
        mlflow.log_artifact(train_dir, train_filename)
        _log.info(f"Original train data saved to: {train_dir}{train_filename}")

        # log original test dataset
        test_dir = f"{cfg.paths.processed_data_dir}"
        test_filename = f"{cfg.dataset.splits.train.path}"
        mlflow.log_artifact(test_dir, test_filename)
        _log.info(f"Original test data saved to: {test_dir}{test_filename}")

        # log plots
        mlflow.log_artifact(matrix_path)
        _log.info(f"Absolute differences between correlation matrices of real and synthetic datasets saved to: {matrix_path}")
        mlflow.log_artifact(ft_distr_path)
        _log.info(f"Feature distribution plots saved to: {ft_distr_path}")

        # log synthetic dataset
        temp_synth_dir = f"{cfg.paths.synth_data_dir}{cfg.datagen_method.name}/"
        synth_filename = f"{cfg.dataset.synthetic_path}"
        log_dataframe(synthetic_data, temp_synth_dir, synth_filename)
        _log.info(f"Synthetic data produced by '{cfg.datagen_method.name}' saved to: {temp_synth_dir}{synth_filename}")

        # log classification report dataframe
        temp_mle_dir = f"{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/"
        mle_filename = "mle_score.csv"
        log_dataframe(mle_results, temp_mle_dir, mle_filename)
        _log.info(f"Machine Learning Efficacy results on synthetic data produced by '{cfg.datagen_method.name}' saved to: {temp_mle_dir}{mle_filename}")

        mlflow.log_metrics(metrics)
        _log.info("All evaluation metrics are logged to the MLflow server.")
