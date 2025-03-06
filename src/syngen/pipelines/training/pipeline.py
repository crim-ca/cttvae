from kedro.pipeline import Pipeline, node, pipeline

from .nodes import *

from pathlib import Path
from typing import Any

# import hydra
from kedro.pipeline import Pipeline, node
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from omegaconf import DictConfig, OmegaConf

# from .nodes import training
# from crim.utils.load_hydra_config import load_config_from_hydra

HYDRA_CONFIG_VERSION = "1.3"



def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=SMOTE_balancing,
                inputs=["train_machine_pred_maintenance"],
                outputs=["synthetic_machine_pred_maintenance"],
                name="SMOTE_balancing_node",
            ),
            # node(
            #     func=hyperparameters_tuning,
            #     inputs=["train_machine_pred_maintenance"],
            #     outputs=None, #["df_train"], TODO: Add output
            #     name="hyperparameters_tuning",
            # ),
        ]
    )
