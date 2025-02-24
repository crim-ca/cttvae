import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def compare_class_distributions(real_data, synthetic_data):
    """Visualizes how synthetic data affects class balance"""
    real_df = pd.DataFrame(real_data, columns=[f"Feature {i}" for i in range(real_data.shape[1])])
    synth_data = pd.DataFrame(synthetic_data, columns=[f"Feature {i}" for i in range(synthetic_data.shape[1])])

    plt.figure(figsize=(12, 6))
    sns.countplot(x=real_df.iloc[:, -1], color='blue', alpha=0.6, label='Original Data')
    sns.countplot(x=synth_data.iloc[:, -1], color='red', alpha=0.6, label='Synthetic Data')
    plt.xlabel('Class Label')
    plt.ylabel('Count')
    plt.legend()
    plt.title('Comparison of Class Distributions')
    plt.show()

if __name__ == "__main__":
    real_data = np.loadtxt("data.csv", delimiter=",")
    synthetic_data = np.loadtxt("synthetic_data_class_1.csv", delimiter=",")

    compare_class_distributions(real_data, synthetic_data)