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

    if (cfg.run_preprocessing):
        preprocess_data(cfg)

    if (cfg.run_training):
        run_training(cfg)

    if (cfg.run_eval):
        run_evaluation(cfg)


if __name__ == "__main__":
    run_main()
