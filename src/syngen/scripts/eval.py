import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig as Config
from scipy.stats import ks_2samp, gaussian_kde, wasserstein_distance
from scipy.spatial.distance import cdist
from sklearn.metrics import classification_report, balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import NearestNeighbors
# import synthcity
# print("Synthcity installed successfully:", synthcity.__version__)

# from synthcity.plugins import Plugins

# # List available generative models
# print(Plugins().list())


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

    mle_results = pd.DataFrame(results).T
    mle_results.to_csv(f"{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/mle.csv", index=True)
    return mle_results


def compute_kde(data):
    kde_dict = {}
    for col in data.columns:
        kde = gaussian_kde(data[col].dropna())
        kde_dict[col] = kde
    return kde_dict


def compute_density_error_WD(real_data, synthetic_data, cfg: Config):
    """Column-wise density estimation error using Wasserstein Distance."""
    errors = []

    real_kde_dict = compute_kde(real_data)
    synth_kde_dict = compute_kde(synthetic_data)
    
    for col in real_data.columns:
        real_kde = real_kde_dict[col]
        synth_kde = synth_kde_dict[col]
        
        # Generate sample points based on the combined range
        min_val = min(real_data[col].min(), synthetic_data[col].min())
        max_val = max(real_data[col].max(), synthetic_data[col].max())

        sample_points = np.linspace(min_val, max_val, 100)
        
        real_density = real_kde(sample_points)
        synth_density = synth_kde(sample_points)
        
        # Wasserstein distance as the density estimation error
        error = wasserstein_distance(real_density, synth_density)
        errors.append(error)

    return np.mean(errors) * 100


def compute_density_error_KST_TVD(real_data, synthetic_data, cfg: Config):
    """
    Column-wise density estimation error using Kolmogorov-SirnovTest (KST) for numerical
    columns and the Total Variation Distance (TVD) for categorical columns.
    """
    errors = []
    for col in real_data.columns:
        if np.issubdtype(real_data[col].dtype, np.number):  # Numeric columns --> TODO: check for categorical cols encoded as int
            error = ks_2samp(real_data[col], synthetic_data[col]).statistic
        else:
            real_counts = real_data[col].value_counts(normalize=True)
            synth_counts = synthetic_data[col].value_counts(normalize=True)
            all_categories = set(real_counts.index).union(set(synth_counts.index))
            tvd = 0.5 * sum(abs(real_counts.get(cat, 0) - synth_counts.get(cat, 0)) for cat in all_categories)
            error = tvd
        errors.append(error)

    return np.mean(errors) * 100


def compute_pairwise_correlation_error(real_corr, synthetic_corr):
    # error rate for pairwise column correlations
    error_matrix = np.abs(real_corr - synthetic_corr)
    return error_matrix.mean().mean() * 100


def plot_correlation_error(real_corr, synth_corr, cfg: Config):
    """
    Absolute differences between correlation matrices of real and synthetic datasets
    """
    error_matrix = np.abs(real_corr - synth_corr)
    plt.figure(figsize=(10, 8))
    sns.heatmap(error_matrix, annot=False, cmap='Reds', cbar=True)
    plt.title(f'Absolute Correlation Difference - {cfg.datagen_method.name} ({cfg.dataset.name})')
    plt.savefig(f"{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/correlation_difference.png")
    plt.close()


def plot_feature_distributions(real_data, synthetic_data, cfg: Config):
    num_cols = real_data.select_dtypes(include=[np.number]).columns
    cat_cols = real_data.select_dtypes(exclude=[np.number]).columns
    
    total_features = len(num_cols) + len(cat_cols)
    num_cols_per_row = 3
    num_rows = int(np.ceil(total_features / num_cols_per_row))
    
    fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols_per_row, figsize=(15, num_rows * 2))
    axes = axes.flatten()
    
    for i, col in enumerate(num_cols):
        sns.histplot(real_data[col], label='Real', color='blue', alpha=0.5, kde=True, ax=axes[i])
        sns.histplot(synthetic_data[col], label=cfg.datagen_method.name, color='red', alpha=0.5, kde=True, ax=axes[i])
        axes[i].set_title(f"{col}")
        axes[i].legend()
    
    for i, col in enumerate(cat_cols, start=len(num_cols)):
        real_counts = real_data[col].value_counts(normalize=True)
        synth_counts = synthetic_data[col].value_counts(normalize=True)
        categories = set(real_counts.index).union(set(synth_counts.index))
        real_values = [real_counts.get(cat, 0) for cat in categories]
        synth_values = [synth_counts.get(cat, 0) for cat in categories]
        
        x = np.arange(len(categories))
        width = 0.4
        axes[i].bar(x - width/2, real_values, width=width, label='Real', color='blue', alpha=0.7)
        axes[i].bar(x + width/2, synth_values, width=width, label=cfg.datagen_method.name, color='red', alpha=0.7)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(categories, rotation=45, ha='right')
        axes[i].set_title(f"{col}")
        axes[i].legend()
    
    # Hide unused subplots
    for j in range(total_features, len(axes)):
        fig.delaxes(axes[j])
    
    plt.tight_layout()
    plt.savefig(f'{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/feature_distributions.png')
    plt.close()


def evaluate_correlation(real_data, synthetic_data, cfg: Config):
    results = {}
    real_corr_matrix = real_data.corr(method='pearson')  # Pearson correlation matrix
    print(real_corr_matrix)
    synth_corr_matrix = synthetic_data.corr(method='pearson')
    print(synth_corr_matrix)

    # Save correlation matrices separately
    real_corr_matrix.to_csv(f'{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/real_correlation_matrix.csv', index=False)
    synth_corr_matrix.to_csv(f'{cfg.paths.results_dir}/{cfg.datagen_method.name}/{cfg.dataset.name}/synth_correlation_matrix.csv', index=False)

    error_rate = compute_pairwise_correlation_error(real_corr_matrix, synth_corr_matrix)
    print(f"Pairwise Column Correlation Error: {error_rate:.2f}%")

    # plot_correlation_error(real_corr_matrix, synth_corr_matrix, cfg)
    plot_feature_distributions(real_data, synthetic_data, cfg)

    # compute improvement percentage wrt to baseline error (TBD)
    # baseline_error = 0.0
    # improvement = ((baseline_error - error_rate) / baseline_error) * 100
    # print(f"Improvement: {improvement:.1f}% ↓")

    return error_rate # pd.DataFrame(results, index=['Pairwise-Correlation']).T


@hydra.main(version_base=None, config_path='../conf', config_name="datagen")
def run_evaluation(cfg: Config):
    real_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    test_data = pd.read_csv(f"{cfg.paths.processed_data_dir}{cfg.dataset.splits.train.path}")
    synthetic_data = pd.read_csv(f"{cfg.paths.synth_data_dir}{cfg.datagen_method.name}/{cfg.dataset.synthetic_path}")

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
    wasserstein_distance = compute_density_error_WD(real_data, synthetic_data, cfg)
    kst_tvd_dist = compute_density_error_KST_TVD(real_data, synthetic_data, cfg)
    correlation_results = evaluate_correlation(real_data, synthetic_data, cfg)
    # density_results = evaluate_high_density(real_data, synthetic_data)
    # test = compute_high_density(real_data, synthetic_data)

    print("Machine Learning Efficacy (MLE):\n", mle_results)
    print("\nWasserstein Distance:\n", wasserstein_distance)
    print("\nKST/TVD:\n", kst_tvd_dist)
    print("\nCorrelation Evaluation:\n", correlation_results)
    # print("\nHigh-Density Evaluation:\n", density_results)


if __name__ == "__main__":
    run_evaluation()
