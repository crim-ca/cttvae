import hydra
import sys
import os
from pathlib import Path
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
import pandas as pd
import logging
from .my_mlflow import log_training_experiment
# sys.path.insert(1, '/home/devicmi/projets/syngen/syngen01/src/')
from src.syngen.baselines.datagen_methods import *


_log = logging.getLogger(__name__)


# def load_data(name, data_dir:str, splits_to_load=['train', 'test']):

#     split_dfs = dict()
    
#     for split in splits_to_load:
#         path = data_dir + split + "_" + name + '.csv'
#         if not path:
#             raise ValueError(f"Path for split '{split}' is not specified.")
        
#         split_df = pd.read_csv(path)
#         split_dfs[split] = split_df

#     return split_dfs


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
    # elif name == "tabddpm":
    #     return TabDDPMGenerator()
    # elif name == "tabdiff":
    #     return TabDiffGenerator(**params)
    else:
        raise ValueError(f"Unknown generator method: {name}")


@hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def run_training(cfg:Config) -> None:
    # _log.info(OmegaConf.to_yaml(cfg))

    # datasets = load_data(name=cfg.dataset.name, data_dir=cfg.paths.data_dir)

    real_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")

    datagen_method  = instantiate_datagen_method(name=cfg.datagen_method.name, params=cfg.datagen_method.params)
    _log.info(f"Generator method '{cfg.datagen_method.name}' instantiated.")

    # Train model (if applicable)
    if hasattr(datagen_method, "fit"):
        _log.info(f"Training '{cfg.datagen_method.name}' model...")
        datagen_method.fit(real_data)
        _log.info(f"'{cfg.datagen_method.name}' model trained.")

        # Create model save directory
        model_save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name)
        os.makedirs(model_save_dir, exist_ok=True)

        if (cfg.mlflow):
            # Log training experiment
            log_training_experiment(cfg, datagen_method)
            _log.info(f"{cfg.datagen_method.name} training metrics saved to MLflow server.")


    # Generate synthetic data
    _log.info(f"Generating synthetic data using '{cfg.datagen_method.name}' method...")
    synthetic_data = datagen_method.generate(cfg, real_data)
    _log.info(f"'{cfg.datagen_method.name}' synthetic data generated.")

    # save synthetic data
    out_dir = os.path.join(cfg.paths.synth_data_dir, cfg.datagen_method.name)
    os.makedirs(out_dir, exist_ok=True)

    out_file = os.path.join(out_dir, cfg.dataset.synthetic_path)
    synthetic_data.to_csv(out_file, index=False)
    _log.info(f"Synthetic data saved to {out_file}")


    # temp_dir = f"{cfg.paths.synth_data_dir}{cfg.datagen_method.name}/{cfg.dataset.synthetic_path}"
    # os.makedirs(temp_dir, exist_ok=True)
    # synthetic_data.to_csv(temp_dir, index=False)
    

if __name__ == "__main__":
    run_training()
