import hydra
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


# @hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def run_training(cfg:Config) -> None:

    training_run_id = None
    # _log.info(OmegaConf.to_yaml(cfg))

    # datasets = load_data(name=cfg.dataset.name, data_dir=cfg.paths.data_dir)

    real_data = pd.read_csv(f"{cfg.paths.clean_data_dir}{cfg.dataset.name}.csv")
    train_data, test_data = train_test_split(real_data, test_size=0.2, stratify=real_data[cfg.dataset.target_column], random_state=42)
    train_data.to_csv(os.path.join(cfg.paths.processed_data_dir, cfg.dataset.splits.train.path), index=False)
    test_data.to_csv(os.path.join(cfg.paths.processed_data_dir, cfg.dataset.splits.test.path), index=False)

    datagen_method  = instantiate_datagen_method(name=cfg.datagen_method.name, params=cfg.datagen_method.params)
    _log.info(f"Generator method '{cfg.datagen_method.name}' instantiated.")

    # Train model (if applicable)
    if hasattr(datagen_method, "fit"):
        _log.info(f"Training '{cfg.datagen_method.name}' model...")
        datagen_method.fit(cfg, train_data)
        _log.info(f"'{cfg.datagen_method.name}' model trained.")

        # Create model save directory
        model_save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name, cfg.datagen_method.params.sampling_strategy)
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
