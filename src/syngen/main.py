import logging
import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
from .scripts.datagen import run_training
from .scripts.eval import run_evaluation
from .scripts.preprocess_data import preprocess_data
import mlflow
import os


_log = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path='conf', config_name="datagen")
def run_main(cfg:Config) -> None:
    training_run_id = None

    if (cfg.run_preprocessing):
        preprocess_data(cfg)

    if (cfg.run_training):
        training_run_id, gen_time = run_training(cfg)
        _log.info(f"Training run ID: {training_run_id}")

    if (cfg.run_eval):
        for strategy in ["all", "minority"]:
            _log.info(f"Running evaluation for strategy '{strategy}'...")

            # Temporarily override sampling_strategy in the config
            cfg.datagen_method.params.sampling_strategy = strategy

            # Pass correct generation time
            strategy_gen_time = gen_time[strategy] if isinstance(gen_time, dict) else None

            run_evaluation(cfg, training_run_id=training_run_id, gen_time=strategy_gen_time)


if __name__ == "__main__":
    credentials_path = "src/syngen/local/credentials.yml"
    if os.path.exists(credentials_path):
        credentials = OmegaConf.load(credentials_path)
        MLFLOW_SERVER_URL = credentials.mlflow.server_url
        MLFLOW_TRACKING_USERNAME = credentials.mlflow.user
        MLFLOW_TRACKING_PASSWORD = credentials.mlflow.password
    else:
        raise FileNotFoundError(f"Credentials file not found: {credentials_path}")


    mlflow.set_tracking_uri(MLFLOW_SERVER_URL)
    mlflow.set_registry_uri(MLFLOW_SERVER_URL)
    client = mlflow.MlflowClient()
    client.delete_experiment(experiment_id="166") 
    # run_main()
