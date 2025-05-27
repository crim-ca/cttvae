import hydra
import optuna
import os
from omegaconf import DictConfig as Config
import pandas as pd
import logging
from .my_mlflow import log_training_experiment
from sklearn.model_selection import train_test_split
from src.syngen.scripts.datagen_methods import *


_log = logging.getLogger(__name__)


def instantiate_datagen_method(name, params):
    # Instantiate corresponding generator method
    if name == "random_oversampling":
        return RandomOverSampling(**params)
    elif name == "smote":
        return Smote(**params)
    elif name == "ctgan":
        return CTGANGenerator(**params)
    elif name == "tvae":
        return TVAEGenerator(**params)
    elif name == "copulagan":
        return CopulaGANGenerator(**params)
    elif name == "tabmt":
        return TabMTGenerator(**params)
    elif name == "ttvae":
        return TTVAEGenerator(**params)
    elif name == "ttvae_csag":
        return TTVAECSAGGenerator(**params)
    elif name == "ttvae_tbs":
        return TTVAETBSGenerator(**params)
    elif name == "cttvae":
        return CTTVAEGenerator(**params)
    else:
        raise ValueError(f"Unknown generator method: {name}")
    

def optuna_objective_for_generator(trial, cfg: Config, train_data: pd.DataFrame, method_name: str):
    params = {}

    if method_name in ["ctgan", "copulagan"]:
        params["epochs"] = trial.suggest_categorical("epochs", 10, 50, 100, 300)
        params["batch_size"] = trial.suggest_categorical("batch_size", [64, 128, 256, 500])
        params["pac"] = trial.suggest_categorical("pac", [1, 2, 5, 10])
    elif method_name in ["tvae"]:
        params["epochs"] = trial.suggest_categorical("epochs", 10, 50, 100, 300)
        params["batch_size"] = trial.suggest_categorical("batch_size", [64, 128, 256, 500])
    elif method_name in ["ttvae", "ttvae_csag", "ttvae_tbs"]:
        params["epochs"] = trial.suggest_categorical("epochs", 10, 50, 100, 300)
        params["batch_size"] = trial.suggest_categorical("batch_size", [32, 64, 128])
        params["latent_dim"] = trial.suggest_categorical("latent_dim", [16, 32, 64])
        params["embedding_dim"] = trial.suggest_categorical("embedding_dim", [64, 128, 256])
        params["nhead"] = trial.suggest_categorical("nhead", [4, 6, 8])
        params["dim_feedforward"] = trial.suggest_categorical("dim_feedforward", [512, 1024, 2048])
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.3)
    elif method_name in ["cttvae", "cttvae_csag", "cttvae_tbs"]:
        params["epochs"] = trial.suggest_categorical("epochs", 10, 50, 100, 300)
        params["batch_size"] = trial.suggest_categorical("batch_size", [32, 64, 128])
        params["latent_dim"] = trial.suggest_categorical("latent_dim", [16, 32, 64])
        params["embedding_dim"] = trial.suggest_categorical("embedding_dim", [64, 128, 256])
        params["nhead"] = trial.suggest_categorical("nhead", [4, 6, 8])
        params["dim_feedforward"] = trial.suggest_categorical("dim_feedforward", [512, 1024, 2048])
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.3)
        params["triplet_margin"] = trial.suggest_float("triplet_margin", 0.1, 0.2, 0.5, 1.0)
    elif method_name == "tabmt":
        params["epochs"] = trial.suggest_categorical("epochs", 10, 50, 100, 300)
        params["batch_size"] = trial.suggest_categorical("batch_size", [32, 64, 128])
        params["d_model"] = trial.suggest_categorical("d_model", [64, 128, 256])
        params["nhead"] = trial.suggest_categorical("nhead", [4, 6, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 1, 4, 6)
    else:
        raise ValueError(f"Optuna tuning not supported for: {method_name}")

    gen = instantiate_datagen_method(name=method_name, params=params)
    gen.fit(cfg, train_data)

    # Evaluate generation quality (or just proxy on training speed for now)
    return gen.model.training_time if hasattr(gen, "model") and hasattr(gen.model, "training_time") else 0.0


# @hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def run_training(cfg:Config) -> None:

    training_run_id = None
    # _log.info(OmegaConf.to_yaml(cfg))

    # datasets = load_data(name=cfg.dataset.name, data_dir=cfg.paths.data_dir)

    real_data = pd.read_csv(f"{cfg.paths.clean_data_dir}{cfg.dataset.name}.csv")
    train_data, test_data = train_test_split(real_data, test_size=0.2, stratify=real_data[cfg.dataset.target_column], random_state=42)
    train_data.to_csv(os.path.join(cfg.paths.processed_data_dir, cfg.dataset.splits.train.path), index=False)
    test_data.to_csv(os.path.join(cfg.paths.processed_data_dir, cfg.dataset.splits.test.path), index=False)

    optuna_supported = ["ctgan", "tvae", "copulagan", "tabmt", "ttvae", "ttvae_csag", "ttvae_tbs", "cttvae"]

    if cfg.datagen_method.name in optuna_supported and cfg.optimize:
        _log.info(f"Running Optuna optimization for '{cfg.datagen_method.name}'...")
        study = optuna.create_study(direction="minimize")  # or "maximize" depending on your metric
        study.optimize(lambda trial: optuna_objective_for_generator(trial, cfg, train_data, cfg.datagen_method.name), n_trials=cfg.n_trials)
        best_params = study.best_trial.params
        _log.info(f"Best hyperparameters: {best_params}")
    else:
        best_params = cfg.datagen_method.params

    # datagen_method  = instantiate_datagen_method(name=cfg.datagen_method.name, params=cfg.datagen_method.params)
    datagen_method = instantiate_datagen_method(name=cfg.datagen_method.name, params=best_params)
    _log.info(f"Generator method '{cfg.datagen_method.name}' instantiated.")

    # Train model (if applicable)
    if hasattr(datagen_method, "fit"):
        _log.info(f"Training '{cfg.datagen_method.name}' model...")
        datagen_method.fit(cfg, train_data)
        _log.info(f"'{cfg.datagen_method.name}' model trained.")

        # Create model save directory
        if hasattr(cfg.datagen_method, "sampling_strategy"):
            sampling_strategy = cfg.datagen_method.sampling_strategy
        else:
            sampling_strategy = cfg.datagen_method.params.sampling_strategy
        model_save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name, sampling_strategy)
        os.makedirs(model_save_dir, exist_ok=True)

        if (cfg.mlflow):
            # Log training experiment
            training_run_id = log_training_experiment(cfg, datagen_method)
            _log.info(f"{cfg.datagen_method.name} training metrics saved to MLflow server.")


    # Generate synthetic data
    _log.info(f"Generating synthetic data using '{cfg.datagen_method.name}' method...")
    synthetic_data = datagen_method.generate(cfg, train_data)
    _log.info(f"'{cfg.datagen_method.name}' synthetic data generated.")

    return training_run_id


if __name__ == "__main__":
    run_training()
