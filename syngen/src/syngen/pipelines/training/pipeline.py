from kedro.pipeline import Pipeline, node, pipeline

from .nodes import evaluate_model, split_data, train_model

from pathlib import Path
from typing import Any

import hydra
from kedro.pipeline import Pipeline, node
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from omegaconf import DictConfig, OmegaConf

from .nodes import training
# from crim.utils.load_hydra_config import load_config_from_hydra

HYDRA_CONFIG_VERSION = "1.3"



def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=split_data,
                inputs=["model_input_table@pandas", "params:model_options"],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_data_node",
            ),
            node(
                func=train_model,
                inputs=["X_train", "y_train"],
                outputs="regressor",
                name="train_model_node",
            ),
            node(
                func=evaluate_model,
                inputs=["regressor", "X_test", "y_test"],
                outputs=None,
                name="evaluate_model_node",
            ),
        ]
    )
