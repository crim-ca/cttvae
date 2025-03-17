import hydra
import mlflow
print(hasattr(mlflow, 'start_run'))  # Should print `True`
print(f"MLflow is being imported from: {mlflow.__file__}")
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


def load_data(name, data_dir:str, splits_to_load=['train', 'test']):

    split_dfs = dict()
    
    for split in splits_to_load:
        path = data_dir + split + "_" + name + '.csv'
        if not path:
            raise ValueError(f"Path for split '{split}' is not specified.")
        
        split_df = pd.read_csv(path)
        split_dfs[split] = split_df

    return split_dfs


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
    _log.info(OmegaConf.to_yaml(cfg))

    datasets = load_data(name=cfg.dataset.name, data_dir=cfg.paths.data_dir, splits_to_load=['train'])

    train_loader = datasets['train']
    X_train = train_loader.drop(columns=[cfg.dataset.target_column])
    y_train = train_loader[cfg.dataset.target_column]

    datagen_method  = instantiate_datagen_method(name=cfg.datagen_method.name,
                                         params=cfg.datagen_method.params)

    print(Counter(y_train))
    X_resampled, y_resampled = datagen_method.generate(X_train, y_train)
    print(Counter(y_resampled))
    # Log or process the resampled data
    _log.info(f"Resampled X: {X_resampled}")
    _log.info(f"Resampled y: {y_resampled}")

    resampled_df = pd.concat([X_resampled, y_resampled], axis=1)
    synth_data_path = cfg.paths.synth_data_dir + "synthetic_" + cfg.dataset.name + ".csv"
    resampled_df.to_csv(synth_data_path, index=False)

    model_file_path = ""
    config_path = ""

    # Call MLflow logging function
    log_datagen_experiment(cfg, synth_data_path, datagen_method)

    _log.info(f"Synthetic data produced by '{cfg.datagen_method.name}' saved to: {synth_data_path}")

    # Log Evaluation Experiment (eval)
    log_eval_experiment(cfg, synth_data_path)

    # Log the synthetic/augmented dataset and model to MLflow
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params({
            "dataset_name": cfg.dataset.name,
            "generation_method": cfg.datagen_method.name,
            "target_column": cfg.dataset.target_column,
            "output_synth_data_dir": synth_data_path

            # Hyperparameter Tuning Parameters
            # "learning_rate": 1e-4,
            # "batch_size": 32,
            # "epochs": 10,
        })

        # Log the synthetic/augmented dataset as an artifact
        mlflow.log_artifact(synth_data_path, "synthetic_dataset")
        # mlflow.log_artifact(config_path, "configs")

        # Log the generation method (model) if it has a save method
        if hasattr(datagen_method, "save"):
            model_path = os.path.join(cfg.paths.output_dir, "datagen_method")
            datagen_method.save(model_path)
            mlflow.log_artifacts(model_path, "datagen_method")

        mlflow.log_metrics({
            # Evaluation Metrics
            "data_quality_score": 0.0,
            "distribution_similarity": 0.0,
            "MLE_score": 0.0,

            # Generation Model Performance Metrics
            "loss": 0.0,
        })

        _log.info("Data and model logged to MLflow.")

    # Evaluate  


if __name__ == "__main__":
    datagen()