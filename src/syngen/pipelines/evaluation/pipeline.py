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
            # node(
            #     func=hyperparameters_tuning,
            #     inputs=["train_machine_pred_maintenance", "xgboost"],
            #     outputs=None, #["df_train"], TODO: Add output
            #     name="hyperparameters_tuning",
            # ),
            node(
                func=train_classification_model,
                inputs=["synthetic_machine_pred_maintenance"],
                outputs="xgboost_synth",
                name="train_classification_model_node_synth",
            ),
            node(
                func=train_classification_model,
                inputs=["train_machine_pred_maintenance"],
                outputs="xgboost_real",
                name="train_model_node_real",
            ),
            node(
                func=calculate_MLE_score,
                inputs=["xgboost_real", "xgboost_synth", "test_machine_pred_maintenance"],
                outputs="relative_MLE_score",
                name="calculate_MLE_score_node",
            ),
            node(
                func=statistical_analysis,
                inputs=["train_machine_pred_maintenance", "synthetic_machine_pred_maintenance"],
                outputs=None,
                name="stat_eval_model_node_real",
            ),
        ]
    )
