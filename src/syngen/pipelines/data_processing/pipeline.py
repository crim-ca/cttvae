from kedro.pipeline import Pipeline, node, pipeline

from .nodes import *

def create_pipeline(**kwargs) -> Pipeline:
    # list of datasets and their configurations
    datasets = {
        "cc_fraud_detection_raw": {
            "name": "ccfd",
            "func": preprocess_ccfd,
            "output": "cc_fraud_detection_processed",
            "split_outputs": ["train_cc_fraud_detection", "test_cc_fraud_detection"],
        },
        "pred_maintenance_raw": {
            "name": "pm",
            "func": preprocess_pm,
            "output": "pred_maintenance_processed",
            "split_outputs": ["train_pred_maintenance", "test_pred_maintenance"],
        },
        "machine_pred_maintenance_raw": {
            "name": "mpm",
            "func": preprocess_mpm,
            "output": "machine_pred_maintenance_processed",
            "split_outputs": ["train_machine_pred_maintenance", "test_machine_pred_maintenance"],
        },
        "cardiovascular_disease_raw": {
            "name": "cardio",
            "func": preprocess_cardio,
            "output": "cardiovascular_disease_processed",
            "split_outputs": ["train_cardiovascular_disease", "test_cardiovascular_disease"],
        },
        # "statlog_german_credit_data_raw": {
        #     "name": "german",
        #     "func": preprocess_statlog_german,
        #     "output": "statlog_german_credit_data_processed",
        #     "split_outputs": ["train_statlog_german_credit_data", "test_statlog_german_credit_data"],
        # },
        # "default_cc_clients_raw": {
        #     "name": "dccc",
        #     "func": preprocess_default_cc_clients,
        #     "output": "default_cc_clients_processed",
        #     "split_outputs": ["train_default_cc_clients", "test_default_cc_clients"],
        # },
        "churn_modelling_raw": {
            "name": "cm",
            "func": preprocess_cm,
            "output": "churn_modelling_processed",
            "split_outputs": ["train_churn_modelling", "test_churn_modelling"],
        },
        "insurance_claim_raw": {
            "name": "ic",
            "func": preprocess_ic,
            "output": "insurance_claim_processed",
            "split_outputs": ["train_insurance_claim", "test_insurance_claim"],
        },
        "vehicle_insurance_claim_raw": {
            "name": "vic",
            "func": preprocess_vic,
            "output": "vehicle_insurance_claim_processed",
            "split_outputs": ["train_vehicle_insurance_claim", "test_vehicle_insurance_claim"],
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
                name=f'preprocess_{config["name"]}_node',
            )
        )

        # Splitting node
        nodes.append(
            node(
                func=split_dataset,
                inputs=config["output"],
                outputs=config["split_outputs"],
                name=f'split_{config["name"]}_node',
            )
        )

    return pipeline(nodes)