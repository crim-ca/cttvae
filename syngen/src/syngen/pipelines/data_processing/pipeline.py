from kedro.pipeline import Pipeline, node, pipeline

from .nodes import (
    preprocess_ccfd,
    split_dataset,
    preprocess_mpm,
)


# def create_pipeline(**kwargs) -> Pipeline:
#     return pipeline(
#         [
#             node(
#                 func=preprocess_ccfd,
#                 inputs="cc_fraud_default_raw",
#                 outputs="cc_fraud_detection_processed",
#                 name="preprocess_ccfd_node",
#             ),
#             node(
#                 func=split_dataset,
#                 inputs="cc_fraud_detection_processed",
#                 outputs=["train_preprocessed_cc_fraud_detection", "test_preprocessed_cc_fraud_detection"],
#                 name="split_ccfd_node",
#             ),
#         ]
#     )



def create_pipeline(**kwargs) -> Pipeline:
    # list of datasets and their configurations
    datasets = {
        "cc_fraud_default_raw": {
            "name": "ccfd",
            "func": preprocess_ccfd,
            "output": "cc_fraud_detection_processed",
            "split_outputs": ["train_cc_fraud_detection", "test_cc_fraud_detection"],
        },
        "machine_pred_maintenance_raw": {
            "func": preprocess_mpm,
            "output": "mpm_processed",
            "split_outputs": ["train_mpm", "test_mpm"],
        },
    }

    # list of nodes
    nodes = []
    for dataset, config in datasets.items():
        # Preprocessing node
        nodes.append(
            node(
                func=config["func"],
                inputs=dataset,
                outputs=config["output"],
                name=f"preprocess_{config["name"]}_node",
            )
        )

        # Splitting node
        nodes.append(
            node(
                func=split_dataset,
                inputs=config["output"],
                outputs=config["split_outputs"],
                name=f"split_{config["name"]}_node",
            )
        )

    return pipeline(nodes)