import logging
import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
from .scripts.datagen import run_training
from .scripts.eval import run_evaluation
from .scripts.preprocess_data import preprocess_data


log = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path='conf', config_name="datagen")
def run_main(cfg:Config) -> None:
    training_run_id = None

    if (cfg.run_preprocessing):
        preprocess_data(cfg)

    if (cfg.run_training):
        training_run_id = run_training(cfg)
        log.info(f"Training run ID: {training_run_id}")

    if (cfg.run_eval):
        run_evaluation(cfg, training_run_id=training_run_id)


if __name__ == "__main__":
    run_main()
