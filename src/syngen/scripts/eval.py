import numpy as np
import pandas as pd
import json
import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
from scipy.stats import ks_2samp
from sklearn.metrics import classification_report, balanced_accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import NearestNeighbors
# from sdmetrics.column_pairs import KSTest, TVComplement
# from sdmetrics.single_column import PearsonCorrelation


classifiers = {
    'RandomForest': RandomForestClassifier(),
    'GradientBoosting': GradientBoostingClassifier(),
    'LogisticRegression': LogisticRegression(),
    'SVM': SVC(),
    'MLP': MLPClassifier(),
    'XGBoost': XGBClassifier(),
    'LightGBM': LGBMClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
}


def evaluate_mle(real_data, synthetic_data, test_data, cfg: Config):
    results = {}
    
    X_real = real_data.drop(columns=[cfg.dataset.target_column])
    y_real = real_data[cfg.dataset.target_column]

    X_syn = synthetic_data.drop(columns=[cfg.dataset.target_column])
    y_syn = synthetic_data[cfg.dataset.target_column]

    X_test = test_data.drop(columns=[cfg.dataset.target_column])
    y_test = test_data[cfg.dataset.target_column]
    
    for name, clf in classifiers.items():
        clf.fit(X_real, y_real)
        real_preds = clf.predict(X_test)
        real_report = classification_report(y_test, real_preds, output_dict=True)
        
        clf.fit(X_syn, y_syn)
        syn_preds = clf.predict(X_test)
        syn_report = classification_report(y_test, syn_preds, output_dict=True)

        balanced_acc_real = balanced_accuracy_score(y_test, real_preds)
        balanced_acc_syn = balanced_accuracy_score(y_test, syn_preds)

        if len(y_test.unique()) == 2:
            auc_real = roc_auc_score(y_test, real_preds)
            auc_syn = roc_auc_score(y_test, syn_preds)
        else:
            auc_real = auc_syn = "N/A"

        results[name] = {
            'Balanced Accuracy (Real)': balanced_acc_real,
            'Balanced Accuracy (Synthetic)': balanced_acc_syn,
            'AUC-ROC (Real)': auc_real,
            'AUC-ROC (Synthetic)': auc_syn,
            'F1 Score (Real)': real_report['weighted avg']['f1-score'],
            'F1 Score (Synthetic)': syn_report['weighted avg']['f1-score']
        }
        
        # results[name] = {
        #     'Accuracy (Real)': real_report['accuracy'],
        #     'Accuracy (Synthetic)': syn_report['accuracy'],
        #     'Accuracy Diff': real_report['accuracy'] - syn_report['accuracy'],
        #     'Precision (Real)': real_report['weighted avg']['precision'],
        #     'Precision (Synthetic)': syn_report['weighted avg']['precision'],
        #     'Recall (Real)': real_report['weighted avg']['recall'],
        #     'Recall (Synthetic)': syn_report['weighted avg']['recall'],
        #     'F1 Score (Real)': real_report['weighted avg']['f1-score'],
        #     'F1 Score (Synthetic)': syn_report['weighted avg']['f1-score'],
        #     'Support (Real)': real_report['weighted avg']['support'],
        #     'Support (Synthetic)': syn_report['weighted avg']['support']
        # }
    
    with open(f'{cfg.dataset.name}_results.json', 'w') as fp:
        json.dump(results, fp)

    return pd.DataFrame(results).T


@hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def run_evaluation(cfg: Config):
    real_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    test_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    synthetic_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}") #f"{cfg.paths.synth_data_dir}synthetic_{cfg.dataset.name}.csv")

    # Check if target column exists
    # if cfg.dataset.target_column not in real_data.columns:
    #     raise KeyError(f"Target column '{cfg.dataset.target_column}' not found in 'real_data' columns: {real_data.columns}")

    # if cfg.dataset.target_column not in synthetic_data.columns:
    #     raise KeyError(f"Target column '{cfg.dataset.target_column}' not found in synthetic_data columns: {synthetic_data.columns}")

    # if cfg.dataset.target_column not in test_data.columns:
    #     raise KeyError(f"Target column '{cfg.dataset.target_column}' not found in 'test_data' columns: {test_data.columns}")

    # Remove special characters from column names
    real_data.columns = real_data.columns.str.replace(r"[\[\]<>]", "", regex=True)
    synthetic_data.columns = synthetic_data.columns.str.replace(r"[\[\]<>]", "", regex=True)
    test_data.columns = test_data.columns.str.replace(r"[\[\]<>]", "", regex=True)

    # print("Real Data:", real_data.columns)
    # print("Synthetic Data:", synthetic_data.columns)
    # print("Test Data:", test_data.columns)

    # Run evaluation
    mle_results = evaluate_mle(real_data, synthetic_data, test_data, cfg)
    # fidelity_results = evaluate_fidelity(real_data, synthetic_data)
    # correlation_results = evaluate_correlation(real_data, synthetic_data)
    # density_results = evaluate_high_density(real_data, synthetic_data)

    print("Machine Learning Efficacy (MLE):\n", mle_results)
    # print("\nFidelity Evaluation:\n", fidelity_results)
    # print("\nCorrelation Evaluation:\n", correlation_results)
    # print("\nHigh-Density Evaluation:\n", density_results)
    
    return mle_results#, fidelity_results, correlation_results, density_results


if __name__ == "__main__":
    run_evaluation()
