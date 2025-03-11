import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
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
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
# from imblearn.over_sampling import SMOTE
# from sdmetrics.column_pairs import KSTest, TVComplement
from sdmetrics.column_pairs import CorrelationSimilarity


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
        clf_real = clf.__class__(**clf.get_params())  
        clf_real.fit(X_real, y_real)
        joblib.dump(clf_real, f'{cfg.paths.MLE_models_dir}{cfg.datagen_method.name}/{cfg.dataset.name}/{name}_real_model.pkl')
        real_preds = clf_real.predict(X_test)
        real_report = classification_report(y_test, real_preds, output_dict=True)

        clf_syn = clf.__class__(**clf.get_params())  
        clf_syn.fit(X_syn, y_syn)
        joblib.dump(clf_syn, f'{cfg.paths.MLE_models_dir}{cfg.datagen_method.name}/{cfg.dataset.name}/{name}_synth_model.pkl')
        syn_preds = clf_syn.predict(X_test)
        syn_report = classification_report(y_test, syn_preds, output_dict=True)

        real_cm = confusion_matrix(y_test, real_preds)
        syn_cm = confusion_matrix(y_test, syn_preds)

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
            'Balanced Accuracy Diff': balanced_acc_syn - balanced_acc_real,

            'F1 Score (Class 0, Real)': real_report['0']['f1-score'],
            'F1 Score (Class 0, Synthetic)': syn_report['0']['f1-score'],
            'F1 Score Diff (Class 0)': syn_report['0']['f1-score'] - real_report['0']['f1-score'],

            'F1 Score (Class 1, Real)': real_report['1']['f1-score'],
            'F1 Score (Class 1, Synthetic)': syn_report['1']['f1-score'],
            'F1 Score Diff (Class 1)': syn_report['1']['f1-score'] - real_report['1']['f1-score'],

            'AUC-ROC (Real)': auc_real,
            'AUC-ROC (Synthetic)': auc_syn,
            'AUC-ROC Diff': auc_syn - auc_real,

            'Confusion Matrix (Real)': real_cm.tolist(),
            'Confusion Matrix (Synthetic)': syn_cm.tolist(),
        }

    return pd.DataFrame(results).T


def evaluate_fidelity(real_data, synthetic_data):
    pass


def compute_correlation_matrix(data):
    """Compute the Pearson correlation matrix."""
    return data.corr(method='pearson')


def compute_pairwise_correlation_error(real_corr, synthetic_corr):
    """Compute the error rate for pairwise column correlations."""
    error_matrix = np.abs(real_corr - synthetic_corr)
    return error_matrix.mean().mean() * 100


def compute_improvement(baseline_error, new_model_error):
    """Compute the percentage improvement."""
    return ((baseline_error - new_model_error) / baseline_error) * 100


def plot_correlation_error(real_corr, synth_corr, cfg: Config):
    """
    Generate a heatmap of the absolute differences between correlation matrices 
    computed on real and synthetic datasets.
    """
    error_matrix = np.abs(real_corr - synth_corr)
    plt.figure(figsize=(10, 8))
    sns.heatmap(error_matrix, annot=False, cmap='Reds', cbar=True)
    plt.title(f'Absolute Correlation Difference - {cfg.datagen_method.name} ({cfg.dataset.name})')
    plt.savefig(f"{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/correlation_difference.png")
    plt.close()


def evaluate_correlation(real_data, synthetic_data, cfg: Config):
    results = {}
    real_corr_matrix = compute_correlation_matrix(real_data)
    print(real_corr_matrix)
    synth_corr_matrix = compute_correlation_matrix(synthetic_data)
    print(synth_corr_matrix)

    # Save correlation matrices separately
    real_corr_matrix.to_csv(f'{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/real_correlation_matrix.csv', index=False)
    synth_corr_matrix.to_csv(f'{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/synth_correlation_matrix.csv', index=False)

    error_rate = compute_pairwise_correlation_error(real_corr_matrix, synth_corr_matrix)
    print(f"Pairwise Column Correlation Error: {error_rate:.2f}%")

    # plot and save correlation error heatmap
    # plot_correlation_error(real_corr_matrix, synth_corr_matrix, cfg)

    # compute improvement percentage wrt to baseline error (TBD)
    # baseline_error = 0.0
    # improvement = compute_improvement(error_rate, baseline_error)
    # print(f"Improvement: {improvement:.1f}% ↓")

    return error_rate # pd.DataFrame(results, index=['Pairwise-Correlation']).T


def evaluate_high_density(real_data, synthetic_data, k=5, percentile=90):
    pass


@hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def run_evaluation(cfg: Config):
    real_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    test_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    synthetic_data = pd.read_csv(f"{cfg.paths.synth_data_dir}{cfg.datagen_method.name}/synthetic_{cfg.dataset.name}.csv")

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

    # Run evaluation
    mle_results = evaluate_mle(real_data, synthetic_data, test_data, cfg)
    # fidelity_results = evaluate_fidelity(real_data, synthetic_data)
    correlation_results = evaluate_correlation(real_data, synthetic_data, cfg)
    # density_results = evaluate_high_density(real_data, synthetic_data)

    # Save evaluation results
    mle_results.to_csv(f"{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/mle.csv", index=True)

    print("Machine Learning Efficacy (MLE):\n", mle_results)
    # print("\nFidelity Evaluation:\n", fidelity_results)
    print("\nCorrelation Evaluation:\n", correlation_results)
    # print("\nHigh-Density Evaluation:\n", density_results)


if __name__ == "__main__":
    run_evaluation()
