import os
import mlflow
import pickle
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, ks_2samp
from sklearn.metrics import mean_squared_error

# ------------------ DATA GENERATION EXPERIMENT ------------------ #

def log_datagen_experiment(cfg, synth_data_path, datagen_method):
    """
    Logs data generation experiments to MLflow under `train`.
    """
    experiment_name = f"{cfg.datagen_method.name}_{cfg.dataset.name}_seed{cfg.seed}_train"
    run_name = f"version_{cfg.run_version}"

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        # Log parameters
        mlflow.log_params({
            "dataset_name": cfg.dataset.name,
            "generation_method": cfg.datagen_method.name,
            "seed": cfg.seed,
            **cfg.datagen_method.params  # Log all hyperparameters
        })

        # Log synthetic dataset
        mlflow.log_artifact(synth_data_path, "synthetic_dataset")

        # Save & log the model if applicable
        if hasattr(datagen_method, "save"):
            model_dir = os.path.join(cfg.paths.output_dir, "datagen_method")
            os.makedirs(model_dir, exist_ok=True)
            datagen_method.save(model_dir)
            mlflow.log_artifacts(model_dir, "datagen_method")

        print("Data generation logged to MLflow (train).")


# ------------------ EVALUATION EXPERIMENT ------------------ #

def log_eval_experiment(cfg, synth_data_path):
    """
    Evaluates the generated dataset and logs evaluation metrics under `eval`.
    """
    experiment_name = f"{cfg.datagen_method.name}_{cfg.dataset.name}_seed{cfg.seed}_eval"
    run_name = f"version_{cfg.run_version}"

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        # Load original and synthetic data
        orig_data = pd.read_csv(os.path.join(cfg.paths.data_dir, f"train_{cfg.dataset.name}.csv"))
        synth_data = pd.read_csv(synth_data_path)

        orig_features = orig_data.drop(columns=[cfg.dataset.target_column])
        synth_features = synth_data.drop(columns=[cfg.dataset.target_column])

        # Compute Evaluation Metrics
        jsd_score = np.mean(np.abs(orig_features.mean() - synth_features.mean()))
        wd_score = wasserstein_distance(orig_features.values.flatten(), synth_features.values.flatten())
        ks_score = np.mean([ks_2samp(orig_features[col], synth_features[col]).statistic for col in orig_features])
        tvd_score = np.mean(np.abs(orig_features.mean() - synth_features.mean()) / np.abs(orig_features.mean() + 1e-10))

        metrics = {
            "MLE_score": mean_squared_error(orig_features, synth_features),
            "JSD_score": jsd_score,
            "WD_score": wd_score,
            "KST_score": ks_score,
            "TVD_score": tvd_score
        }

        mlflow.log_metrics(metrics)

        # Plot feature distributions
        plt.figure(figsize=(10, 5))
        sns.kdeplot(orig_features.values.flatten(), label="Original", fill=True)
        sns.kdeplot(synth_features.values.flatten(), label="Synthetic", fill=True)
        plt.legend()
        plt.title("Feature Distribution Comparison")

        plot_path = os.path.join(cfg.paths.output_dir, "feature_comparison.png")
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)

        # Log synthetic dataset again under `eval`
        mlflow.log_artifact(synth_data_path, "synthetic_dataset")

        print("Evaluation logged to MLflow (eval).")
