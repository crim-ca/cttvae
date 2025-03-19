import hydra
import mlflow
import sys
import os
from pathlib import Path
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
import pandas as pd
import logging
from collections import Counter
# sys.path.append(str(Path(__file__).parent.parent.parent))
sys.path.insert(1, '/home/devicmi/projets/syngen/syngen01/src/')
from syngen.models.datagen_methods import *
from my_mlflow import *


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
    else:
        raise ValueError(f"Unknown generator method: {name}")


@hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def datagen(cfg:Config) -> None:
    # _log.info(OmegaConf.to_yaml(cfg))

    # datasets = load_data(name=cfg.dataset.name, data_dir=cfg.paths.data_dir)

    real_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    test_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.test.path}")

    X_train = real_data.drop(columns=[cfg.dataset.target_column])
    y_train = real_data[cfg.dataset.target_column]

    datagen_method  = instantiate_datagen_method(name=cfg.datagen_method.name,
                                         params=cfg.datagen_method.params)

    # Train model (if applicable)
    if hasattr(datagen_method, "train"):
        # TODO: add training method

        # Log training experiment
        log_training_experiment(cfg, datagen_method)
        _log.info(f"Training metrics saved to MLflow server.")

    # Generate synthetic data
    _log.info(Counter(y_train))
    X_resampled, y_resampled = datagen_method.generate(X_train, y_train)
    _log.info(Counter(y_resampled))

    synthetic_data = pd.concat([X_resampled, y_resampled], axis=1)

    # Log evaluation experiment
    log_eval_experiment(cfg, real_data, synthetic_data, test_data)
    _log.info(f"Eval metrics saved to MLflow server.")


if __name__ == "__main__":
    datagen()