# CTTVAE: Generating Synthetic Tabular Data with Transformer-based VAEs

![DOI](https://img.shields.io/badge/10.48550%2FarXiv.2602.03641-blue?logo=arxiv&label=DOI)

This is the official code for our paper **"CTTVAE: Latent Space Structuring for Conditional Tabular Data Generation on Imbalanced Datasets"** ([link to paper on arXiv](https://arxiv.org/abs/2602.03641)).

## Authors
---
- **Milosh Devic**, milosh.devic@gmail.com  
- **Jordan Gierschendorf**, jordan.gierschendorf@crim.ca  
- **David Garson**, david.garson@crim.ca  

## Abstract
---
Generating synthetic tabular data under severe class imbalance is essential for domains where rare but high-impact events drive decision-making. However, most generative models either overlook minority groups or fail to produce samples that are useful for downstream learning. We introduce CTTVAE, a Conditional Transformer-based Tabular Variational Autoencoder equipped with two complementary mechanisms: (i) a class-aware triplet margin loss that restructures the latent space for sharper intra-class compactness and inter-class separation, and (ii) a training-by-sampling strategy that adaptively increases exposure to underrepresented groups. Together, these components form CTTVAE+TBS, a framework that consistently yields more representative and utility-aligned samples without destabilizing training. Across six real-world benchmarks, CTTVAE+TBS achieves the strongest downstream utility on minority classes, often surpassing models trained on the original imbalanced data while maintaining competitive fidelity and bridging the gap for privacy for interpolation-based sampling methods and deep generative methods. Ablation studies further confirm that both latent structuring and targeted sampling contribute to these gains. By explicitly prioritizing downstream performance in rare categories, CTTVAE+TBS provides a robust and interpretable solution for conditional tabular data generation, with direct applicability to industries such as healthcare, fraud detection, and predictive maintenance where even small gains in minority cases can be critical.

## Visualization of the Conditional Generation Mechanism
---
![Texte](cttvae_conditional_generation.png)

## Folder Structure
- `src/`: Contains the main source code for the project.
- `src/syngen/conf`: Configuration files, including `datagen.yaml`.

## Versions Used
- Python = 3.11.11
- Conda = 23.3.1
- Mamba = 1.4.2
- Cuda = 12.4

## Installation
---

You must have `conda` and `mamba` installed beforehand.

### 1. Create the environment
```bash
mamba env create -f environment.yml
```
Or use `conda` if `mamba` isn't available:
```bash
conda env create -f environment.yml
```

### 2. Activate the environment and install the package
```bash
conda activate syngen
```

### 3. Update the environment
To update the environment with the latest dependencies:
```bash
make update
```

### 4. Lock the environment
To generate a reproducible lockfile:
```bash
make lockfile
```

## Running Experiments
---

The default seed value is 42, modify the `seed` parameter in `datagen.yaml` for another value or leave it empty for no seed.

### 1. Using a local MLflow tracking server
Below is an opinionated, step‑by‑step recipe for running MLflow entirely on your workstation so every experiment is logged, searchable and reproducible.

#### 1. Enable MLflow tracking in datagen.yaml
To enable experiment tracking with MLflow, set the `mlflow` parameter to `True` in your `datagen.yaml` configuration file:
```yaml
mlflow: True
```
#### 2. Start a dedicated tracking server
Run this once in a separate terminal:
```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./artifacts \
  --host 0.0.0.0 --port 5000
```

### 2. Run one method with one dataset
To train and evaluate one model on one dataset:
1. Edit the `datagen.yaml` file located in the `src/syngen/conf` folder as instructed in that file.
2. Ensure the `run_training` and `run_eval` parameters are set to `True`.
3. The default hyperparameters are for the default dataset available 'vehicle_insurance_claim'. Commented values are for 'default_cc'.
4. Run the following command from the terminal at the same level as the `src` folder:
```bash
python -m src.syngen.main
```

### 3. Run multiple methods and datasets
To run benchmarks across multiple models and datasets with Hydra, use the following command:
```bash
python -m src.syngen.main --multirun datagen_method=cttvae,cttvae_tbs dataset=vehicle_insurance_claim,default_cc launcher=slurm_gpu
```
   - Replace `datagen_method`, `dataset`, and `launcher` with your desired values.
   - The `launcher` parameter is optional and can be configured for GPU execution (e.g., Slurm). Default value is `null`

### 4. Results
Results, models, and data are stored in directories specified in the `datagen.yaml` file. Below are the different paths to define:

- **Raw Data**: Define `paths.raw_data_dir` for the path where your raw data is stored.
- **Clean Data**: Define `paths.clean_data_dir` for the path where clean data (data without duplicates or missing values) is stored.
- **Processed Data**: Define `paths.processed_data_dir` for the path where train and test subsets are stored.
- **Synthetic Data**: Define `paths.synth_data_dir` for the path where synthetic data generated by the methods is stored.
- **Trained Models and Metrics**: Define `paths.datagen_methods_dir` for the path where trained models and training metrics (e.g., loss plots and values) are stored.
- **MLE Models**: Define `paths.MLE_models_dir` for the path where trained models for the Machine Learning Efficacy (MLE) score are stored.
- **Evaluation Results**: Define `paths.results_dir` for the path where evaluation results (e.g., metrics, logs) are stored.


## Dataset Licenses
---

This project includes the following publicly available datasets:

- [**Default of Credit Card Clients**](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): Available from the UCI Machine Learning Repository. Licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license.
- [**Vehicle Insurance Claim**](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection): Available from the UCI Machine Learning Repository. Licensed under a CC0: Public Domain license.

These datasets are included solely for research and educational purposes. Please refer to the original sources for full licensing terms.


## License
---

This project is licensed under the **MIT** license.  
See the [`LICENSE`](./LICENSE) file for more details.

## Citing the Paper
---
If you use this code in your research, please cite our paper (see [`CITATION.cff`](./CITATION.cff) for more details):

```bibtex
@misc{devic2026cttvaelatentspacestructuring,
  title={CTTVAE: Latent Space Structuring for Conditional Tabular Data Generation on Imbalanced Datasets},
  author={Milosh Devic and Jordan Gierschendorf and David Garson},
  year={2026},
  eprint={2602.03641},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2602.03641}
}
