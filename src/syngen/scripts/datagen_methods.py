from abc import ABC, abstractmethod
from imblearn.over_sampling import RandomOverSampler, SMOTE, SMOTENC
import pandas as pd
import numpy as np
import pandas as pd
import os
import json
import pickle
import time
import logging
import torch 
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from collections import Counter
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer, CopulaGANSynthesizer
from src.syngen.baselines.ctabgan.main import CTABGAN
from src.syngen.baselines.tabddpm.train import *
from src.syngen.baselines.tabddpm.sample import *
from sdv.sampling import Condition
from sdv.metadata import SingleTableMetadata
from sklearn.neighbors import NearestNeighbors
from src.syngen.ttvae.tabmt import *
from src.syngen.ttvae.ttvae import TTVAE
from src.syngen.ttvae.ttvae_csag import TTVAECSAG
from src.syngen.ttvae.ttvae_tbs import TTVAETBS
from src.syngen.cttvae.cttvae import CTTVAE
from src.syngen.cttvae.cttvae_tbs import CTTVAETBS
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from typing import Tuple 
import time


_log = logging.getLogger(__name__)


def split_dataset(df: pd.DataFrame, target_column, test_size=0.2, random_state=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # splitting while preserving the same class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Merge back features and labels for both subsets
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
    return train_data, test_data


class InterpolationMethods(ABC):

    def __init__(self, sampling_strategy='minority', random_state=None):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.train_time = None
        self.gen_time = None

    
    def _fit_preprocessor(self, X):
        # Detect categorical columns: object dtype or low-cardinality integers
        self.categorical_cols = [
            col for col in X.columns
            if X[col].dtype == 'object' or
               (pd.api.types.is_integer_dtype(X[col]) and X[col].nunique() <= 10)
        ]
        self.numerical_cols = [col for col in X.columns if col not in self.categorical_cols]

        transformers = []
        if self.categorical_cols:
            transformers.append((
                'cat',
                OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                self.categorical_cols
            ))

        if self.numerical_cols:
            transformers.append(('num', 'passthrough', self.numerical_cols))

        self.preprocessor = ColumnTransformer(transformers)
        X_encoded = self.preprocessor.fit_transform(X)
        return X_encoded


    def _inverse_preprocess(self, X_encoded):
        X_cat_df = pd.DataFrame()
        n_cat_features = 0
        if self.categorical_cols:
            cat_transformer = self.preprocessor.named_transformers_['cat']
            n_cat_features = len(cat_transformer.get_feature_names_out())
            X_cat = cat_transformer.inverse_transform(X_encoded[:, :n_cat_features])
            X_cat_df = pd.DataFrame(X_cat, columns=self.categorical_cols)

        X_df = X_cat_df
        if self.numerical_cols:
            X_num = X_encoded[:, n_cat_features:]
            X_num_df = pd.DataFrame(X_num, columns=self.numerical_cols)
            X_df = pd.concat([X_cat_df, X_num_df], axis=1)

        # Force column order to match original dataset
        return X_df[self.categorical_cols + self.numerical_cols]


    def generate(self, train_data, target_column, n_to_generate=None):
        X = train_data.drop(columns=[target_column])
        y = train_data[target_column]
        X_encoded = self._fit_preprocessor(X)

        _log.info(Counter(y))
        X_resampled, y_resampled = self.sampler.fit_resample(X_encoded, y)
        _log.info(Counter(y_resampled))

        n_original = len(X)
        if n_to_generate is not None:
            X_new = X_resampled[n_original:n_original + n_to_generate]
            y_new = y_resampled[n_original:n_original + n_to_generate]
        else:
            X_new = X_resampled[n_original:]
            y_new = y_resampled[n_original:]

        # Inverse transform the new synthetic data
        X_decoded = self._inverse_preprocess(X_new)
        X_decoded[target_column] = y_new.reset_index(drop=True)

        # Final synthetic dataset with same column names and order as original
        synthetic_data = X_decoded[train_data.columns]
        
        augmented_data = pd.concat([train_data, synthetic_data], axis=0).reset_index(drop=True)
        return augmented_data


class RandomOverSampling(InterpolationMethods):

    def __init__(self, sampling_strategy='minority', random_state=None):
        super().__init__(sampling_strategy, random_state)
        self.sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)

    
    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='minority', n_to_generate=None):
        return super().generate(train_data, target_column=conditional_column, n_to_generate=n_to_generate)


class Smote(InterpolationMethods):

    def __init__(self, sampling_strategy='minority', random_state=None):
        super().__init__(sampling_strategy, random_state)
        self.sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
        # self.preprocessor = None
    

    def _generate_fully_synthetic(self, train_data: pd.DataFrame, target_column):
        n_total = len(train_data)

        X = train_data.drop(columns=[target_column])
        y = train_data[target_column]

        # Fit preprocessor to full dataset
        X_encoded = self._fit_preprocessor(X)
        # print("Preprocessor fitted:", hasattr(self.preprocessor.named_transformers_['cat'], 'categories_'))

        # Use same encoded data to get per-class slices
        encoded_df = pd.DataFrame(X_encoded, columns=self.preprocessor.get_feature_names_out())
        encoded_df[target_column] = y.reset_index(drop=True)

        proportions = y.value_counts(normalize=True)
        samples_per_class = {cls: int(n_total * prop) for cls, prop in proportions.items()}

        synthetic_parts = []

        for cls, n_samples in samples_per_class.items():
            class_df = encoded_df[encoded_df[target_column] == cls].reset_index(drop=True)
            if len(class_df) < 2:
                continue

            X_cls = class_df.drop(columns=[target_column]).values
            assert X_cls.ndim == 2, f"Expected 2D array, got shape {X_cls.shape}"

            nn = NearestNeighbors(n_neighbors=2).fit(X_cls)
            neighbors = nn.kneighbors(return_distance=False)

            synth_rows = []
            for _ in range(n_samples):
                i = np.random.randint(len(X_cls))
                j = neighbors[i][1]
                lam = np.random.rand()
                interpolated = lam * X_cls[i] + (1 - lam) * X_cls[j]
                synth_rows.append(interpolated)

            synth_df = pd.DataFrame(synth_rows, columns=self.preprocessor.get_feature_names_out())
            # Decode before storing
            X_decoded = self._inverse_preprocess(synth_df.values)
            X_decoded[target_column] = cls
            synthetic_parts.append(X_decoded)

        synthetic_df = pd.concat(synthetic_parts, axis=0).reset_index(drop=True)
        return synthetic_df[train_data.columns]


    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='minority', n_to_generate=None):
        if sampling_strategy == "all":
            return self._generate_fully_synthetic(train_data, target_column=conditional_column)
        else:
            return super().generate(train_data, target_column=conditional_column, n_to_generate=n_to_generate)


class SmoteENC(InterpolationMethods):

    def __init__(self, categorical_features, sampling_strategy='minority', random_state=None):
        super().__init__(sampling_strategy, random_state)
        self.categorical_features_names = categorical_features
        self.categorical_indices = None  # will be inferred later
        self.sampler = None  # will be initialized later

    def _fit_sampler(self, X):
        # Convert categorical column names to indices
        self.categorical_indices = [X.columns.get_loc(col) for col in self.categorical_features_names]
        self.sampler = SMOTENC(categorical_features=self.categorical_indices, sampling_strategy=self.sampling_strategy, random_state=self.random_state)
    

    def _generate_fully_synthetic(self, train_data: pd.DataFrame, target_column):
        n_total = len(train_data)

        X = train_data.drop(columns=[target_column])
        y = train_data[target_column]

        # Fit preprocessor to full dataset
        X_encoded = self._fit_preprocessor(X)

        # Use same encoded data to get per-class slices
        encoded_df = pd.DataFrame(X_encoded, columns=self.preprocessor.get_feature_names_out())
        encoded_df[target_column] = y.reset_index(drop=True)

        proportions = y.value_counts(normalize=True)
        samples_per_class = {cls: int(n_total * prop) for cls, prop in proportions.items()}

        synthetic_parts = []

        for cls, n_samples in samples_per_class.items():
            class_df = encoded_df[encoded_df[target_column] == cls].reset_index(drop=True)
            if len(class_df) < 2:
                continue

            X_cls = class_df.drop(columns=[target_column]).values

            nn = NearestNeighbors(n_neighbors=2).fit(X_cls)
            neighbors = nn.kneighbors(return_distance=False)

            synth_rows = []
            for _ in range(n_samples):
                i = np.random.randint(len(X_cls))
                j = neighbors[i][1]
                lam = np.random.rand()
                interpolated = lam * X_cls[i] + (1 - lam) * X_cls[j]
                synth_rows.append(interpolated)

            synth_df = pd.DataFrame(synth_rows, columns=self.preprocessor.get_feature_names_out())
            # Decode before storing
            X_decoded = self._inverse_preprocess(synth_df.values)
            X_decoded[target_column] = cls
            synthetic_parts.append(X_decoded)

        synthetic_df = pd.concat(synthetic_parts, axis=0).reset_index(drop=True)
        return synthetic_df[train_data.columns]


    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='minority', n_to_generate=None):
        if self.sampler is None:
            self._fit_sampler(train_data)
        if sampling_strategy == "all":
            return self._generate_fully_synthetic(train_data, target_column=conditional_column)
        else:
            return super().generate(train_data, target_column=conditional_column, n_to_generate=n_to_generate)


class BaseSDVGenerator(ABC):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=None, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.pac = pac
        self.model = None
        self.train_time = None
        self.gen_time = None
        self.final_loss = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    @abstractmethod
    def get_model_class(self):
        pass


    def fit(self, X, categorical_columns=None, conditional_column=None, save_path=''):
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(X)
        model_class = self.get_model_class()

        kwargs = {
            "metadata": metadata,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "verbose": self.verbose,
        }
        if self.pac is not None:
            kwargs["pac"] = self.pac

        self.model = model_class(**kwargs)
        self.model.fit(X)


    def load_model(self, model_path):
        self.model = self.get_model_class().load(model_path)


    def generate_minority(self, train_data, conditional_column, n_to_generate=None):
        """
        Generate synthetic samples for just the minority class.
        """
        class_counts = train_data[conditional_column].value_counts()
        min_class = class_counts.idxmin()
        max_count = class_counts.max()
        balanced_samples = []

        for cls in class_counts.index:
            if cls != min_class:
                continue

            if n_to_generate is None:
                n_to_generate = max_count - class_counts[min_class]
            _log.info(f"Number of samples to generate for class '{cls}': {n_to_generate}")

            if n_to_generate > 0:
                try:
                    condition = Condition(
                        column_values={conditional_column: min_class},
                        num_rows=n_to_generate
                    )

                    samples = self.model.sample_from_conditions(
                        conditions=[condition]
                    )

                    balanced_samples.append(samples)

                except Exception as e:
                    _log.warning(f"Conditional generation for class {cls} failed: {e}")

        if balanced_samples:
            balanced_df = pd.concat(balanced_samples).reset_index(drop=True)
            return pd.concat([train_data, balanced_df], axis=0).reset_index(drop=True)
        
        return None


    # def generate_not_majority(self, cfg:Config, train_data):
    #     """
    #     Generate synthetic samples for all classes except the majority class, to balance the dataset.
    #     """
    #     self.load_model(cfg)
    #     target_col = cfg.dataset.target_column
    #     class_counts = train_data[target_col].value_counts()
    #     max_class = class_counts.idxmax()
    #     max_count = class_counts[max_class]

    #     balanced_samples = []

    #     for cls in class_counts.index:
    #         if cls == max_class:
    #             continue

    #         n_to_generate = max_count - class_counts[cls]
    #         _log.info(f"Number of samples to generate for class '{cls}': {n_to_generate}")

    #         if n_to_generate > 0:
    #             try:
    #                 condition = Condition(
    #                     column_values={target_col: cls},
    #                     num_rows=n_to_generate
    #                 )

    #                 samples = self.model.sample_from_conditions(
    #                     conditions=[condition]
    #                 )

    #                 balanced_samples.append(samples)

    #             except Exception as e:
    #                 _log.warning(f"Conditional generation for class {cls} failed: {e}")

    #     if balanced_samples:
    #         balanced_df = pd.concat(balanced_samples, axis=0).reset_index(drop=True)
    #         synthetic_data = pd.concat([train_data, balanced_df], axis=0).reset_index(drop=True)
    #         synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
    #         _log.info(f"Partially balanced synthetic data (excluding majority class) saved to: {synthetic_data_path}")
    #         return synthetic_data

    #     return None


    def generate_all(self, train_data: pd.DataFrame, n_to_generate=None):
        try:
            if n_to_generate is None:
                n_to_generate = len(train_data)
            _log.info(f"Number of samples to generate: {n_to_generate}")
            return self.model.sample(n_to_generate)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None


    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='all', n_to_generate=None):
        # if self.sampling_strategy == '':
        #     for strat in ['all', 'minority', 'not_majority']:
        #         synthetic_data = getattr(self, f"generate_{strat}")(cfg, df)
        #         save_synthetic_data(cfg, df, synthetic_data)
        #     return None

        if sampling_strategy == "minority":
            synthetic_data = self.generate_minority(train_data, conditional_column=conditional_column, n_to_generate=n_to_generate)
        # elif sampling_strategy == "not majority":
        #     synthetic_data = self.generate_not_majority(df)
        elif sampling_strategy == "all":
            synthetic_data = self.generate_all(train_data, n_to_generate=n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: '{sampling_strategy}'.")

        return synthetic_data


class CTGANGenerator(BaseSDVGenerator):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=1, verbose=True):
        super().__init__(epochs, batch_size, sampling_strategy, pac, verbose)
        self.losses = []

    def get_model_class(self):
        return CTGANSynthesizer
    
    def fit(self, X, categorical_columns=None, conditional_column=None, save_path=''):
        super().fit(X, categorical_columns, save_path)
        self.final_loss = self.model.get_loss_values()["Generator Loss"].iloc[-1] if self.model.get_loss_values() is not None else None


class CTABGANGenerator:
    def __init__(self, epochs, batch_size, sampling_strategy, verbose=True, l2scale=1e-5, categorical_columns=[],
                log_columns=[], mixed_columns={}, general_columns=[], non_categorical_columns=[], integer_columns=[],
                problem_type={}, class_dim=(256, 256, 256, 256), random_dim=100, num_channels=64, lr=2e-4):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.l2scale = l2scale
        self.categorical_columns = categorical_columns
        self.log_columns = log_columns
        self.mixed_columns = mixed_columns
        self.general_columns = general_columns
        self.non_categorical_columns = non_categorical_columns
        self.integer_columns = integer_columns
        self.problem_type = problem_type
        self.class_dim = tuple(class_dim)
        self.random_dim = random_dim
        self.num_channels = num_channels
        self.l2scale = l2scale
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self.loss_values = None

        self.train_time = None
        self.gen_time = None
        self.final_loss = None


    def fit(self, X, categorical_columns=None, conditional_column=None, save_path=''):
        self.target_column = conditional_column
        self.model = CTABGAN(
            df=X,
            test_ratio=0.0,
            categorical_columns=self.categorical_columns if categorical_columns is None else categorical_columns,
            log_columns=self.log_columns,
            mixed_columns=self.mixed_columns,
            general_columns=self.general_columns,
            non_categorical_columns=self.non_categorical_columns,
            integer_columns=self.integer_columns,
            problem_type=self.problem_type,
            class_dim=self.class_dim,
            random_dim=self.random_dim,
            num_channels=self.num_channels,
            l2scale=self.l2scale,
            batch_size=self.batch_size,
            epochs=self.epochs,
            lr=self.lr,
        )
        self.model.fit()
        self.model.save(save_path)
        self.loss_values = pd.DataFrame(self.model.history)

    def generate_all(self, train_data, n_to_generate=None):
        if n_to_generate is None:
            n_to_generate = len(train_data)
        samples = self.model.generate_samples(n_to_generate)

        # Force class column to be integer if it’s binary (0 or 1) or categorical
        samples[self.target_column] = samples[self.target_column].round().astype(int)

        return samples

    def generate_minority(self, train_data: pd.DataFrame, conditional_column: str, n_to_generate=None):
        class_counts = train_data[conditional_column].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        extra_samples = self.model.generate_samples(n_to_generate * 2)
        filtered = extra_samples[extra_samples[conditional_column] == minority_class]

        if len(filtered) >= n_to_generate:
            final_samples = filtered.sample(n=n_to_generate, random_state=42)
        else:
            final_samples = filtered

        return pd.concat([train_data, final_samples], axis=0).reset_index(drop=True)

    def generate(self, train_data, conditional_column, sampling_strategy='all', n_to_generate=None):
        if sampling_strategy == 'all':
            return self.generate_all(train_data, n_to_generate)
        elif sampling_strategy == 'minority':
            return self.generate_minority(train_data, conditional_column, n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")


class CopulaGANGenerator(BaseSDVGenerator):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=1, verbose=True):
        super().__init__(epochs, batch_size, sampling_strategy, pac, verbose)
        self.losses = []
    
    def get_model_class(self):
        return CopulaGANSynthesizer
    
    def fit(self, X, categorical_columns=None, conditional_column=None, save_path=''):
        super().fit(X, categorical_columns, save_path)
        self.final_loss = self.model.get_loss_values()["Generator Loss"].iloc[-1] if self.model.get_loss_values() is not None else None


class TVAEGenerator(BaseSDVGenerator):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=None, verbose=True):
        super().__init__(epochs, batch_size, sampling_strategy, pac, verbose)

    def get_model_class(self):
        return TVAESynthesizer
    
    def fit(self, X, categorical_columns=None, conditional_column=None, save_path=''):
        super().fit(X, categorical_columns, save_path)
        self.final_loss = self.model.get_loss_values()["Loss"].iloc[-1] if self.model.get_loss_values() is not None else None
#idk

class TabDDPMGenerator:
    def __init__(self, num_noise_steps, beta_start, beta_end, lr, ratio_nan, dim_embedding, num_blocks, p_dropout, num_sampling, is_clip, random_state, batch_size, real_data_path, sampling_strategy='all', verbose=True):
        self.num_noise_steps = num_noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.lr = lr
        self.ratio_nan = ratio_nan
        self.dim_embedding = dim_embedding
        self.num_blocks = num_blocks
        self.p_dropout = p_dropout
        self.num_sampling = num_sampling
        self.is_clip = is_clip
        self.random_state = random_state
        self.batch_size = batch_size
        self.real_data_path = real_data_path
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info(f"Using device: {self.device}")

        self.train_time = None
        self.gen_time = None
        self.training_history = []
        self.final_loss = None
        self.model_path = None
        self.T_dict = None
        self.model_params = None
        self.task_type = None

    def save(self, save_path: str):
        """
        Save model checkpoint and relevant configuration to disk.
        """
        # os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # # Save model weights
        # torch.save(self.model.state_dict(), save_path)

        # # Optionally save configuration
        # config_path = save_path.replace(".pt", "_config.json")
        # if hasattr(self.model, "config"):
        #     with open(config_path, "w") as f:
        #         json.dump(self.model.config, f, indent=2)

        print(f"Model saved to {save_path}")
    
    def fit(self, X: pd.DataFrame, categorical_columns=None, conditional_column=None, save_path=''):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.model_path = save_path
        self.conditional_column = conditional_column
        self.categorical_columns = categorical_columns
        self.column_names = X.columns.tolist()

        if self.conditional_column is not None:
            n_unique = X[self.conditional_column].nunique()
            self.task_type = "binclass" if n_unique == 2 else "multiclass"
        else:
            self.task_type = "regression"

        self.T_dict = {
            "cat_encoding": "one-hot",
            "seed": 0,
            "normalization": "quantile",
            "cat_nan_policy": None
        }

        category_sizes, num_numerical = self._get_category_sizes_and_num_numerical(X)
        true_d_in = num_numerical + sum(category_sizes)

        self.model_params = {
            "d_in": true_d_in,
            "num_classes": X[self.conditional_column].nunique() if self.conditional_column else 0,
            "is_y_cond": self.conditional_column is not None,
            "rtdl_params": {
                "d_layers": [self.dim_embedding] * self.num_blocks,
                "dropout": self.p_dropout
            }
        }

        start_time = time.time()

        train(
            model_save_path=save_path,
            real_data_path=self.real_data_path,
            task_type=self.task_type,
            model_type='mlp',
            model_params=self.model_params,
            batch_size=self.batch_size,
            T_dict=self.T_dict,
            steps=self.num_noise_steps,
            lr=self.lr,
            weight_decay=1e-4,
            num_timesteps=self.num_noise_steps,
            gaussian_loss_type='mse',
            scheduler='cosine',
            device=self.device,
            categorical_columns=categorical_columns,
            target_column=self.conditional_column
        )
        self.train_time = time.time() - start_time

        loss_file = os.path.join(self.model_path, "loss.csv")
        if os.path.exists(loss_file):
            self.training_history = pd.read_csv(loss_file)
            if not self.training_history.empty:
                self.final_loss = self.training_history["loss"].iloc[-1]

        from omegaconf import OmegaConf

        model_params = OmegaConf.to_container(self.model_params, resolve=True) \
            if 'ListConfig' in str(type(self.model_params)) else self.model_params

        T_dict = OmegaConf.to_container(self.T_dict, resolve=True) \
            if 'DictConfig' in str(type(self.T_dict)) else self.T_dict

        categorical_columns = list(self.categorical_columns) \
            if 'ListConfig' in str(type(self.categorical_columns)) else self.categorical_columns

        with open(os.path.join(self.model_path, "config.json"), "w") as f:
            json.dump({
                "model_params": model_params,
                "T_dict": T_dict,
                "categorical_columns": categorical_columns,
                "target_column": self.conditional_column
            }, f)

        # Save num_numerical and category sizes for consistent generation
        # num_numerical = X.select_dtypes(include=["float", "int"]).shape[1]
        # category_sizes = self._get_category_sizes_from_yaml_or_data(X)

        # with open(os.path.join(self.model_path, "info.json"), "w") as f:
        #     json.dump({
        #         "d_in": true_d_in,
        #         "num_numerical_features": num_numerical,
        #         "category_sizes": category_sizes
        #     }, f)


    # def _get_category_sizes_from_yaml_or_data(self, df):
    #     cat_cols = self.categorical_columns + ([self.conditional_column] if self.conditional_column else [])
    #     return [df[col].nunique() for col in cat_cols]
    

    def _get_category_sizes_and_num_numerical(self, X):
        cat_cols = self.categorical_columns or []
        if self.conditional_column:
            cat_cols = cat_cols + [self.conditional_column]
        category_sizes = [X[col].nunique() for col in cat_cols]
        num_numerical = X.drop(columns=cat_cols).select_dtypes(include=["float", "int"]).shape[1]
        return category_sizes, num_numerical



    def generate_all(self, train_data: pd.DataFrame, n_to_generate=None):
        try:
            if n_to_generate is None:
                n_to_generate = len(train_data)
            _log.info(f"Generating {n_to_generate} synthetic samples using TabDDPM...")

            save_path = os.path.join(self.model_path, "synthetic.csv")

            # Load training-time config
            with open(os.path.join(self.model_path, "config.json"), "r") as f:
                cfg = json.load(f)

            # Recompute d_in exactly like training
            with open(os.path.join(self.model_path, "info.json"), "r") as f:
                info = json.load(f)
            
            d_in = info["d_in"]
            # self.model_params["d_in"] = d_in

            cfg["model_params"]["d_in"] = info["d_in"]
            _log.info(f"Updated model_params['d_in'] to {d_in} based on info.json")
            _log.info(f"Updated cfg['model_params']['d_in'] to {info['d_in']} based on info.json")
            _log.debug(f"About to sample with model_params['d_in'] = {cfg['model_params']['d_in']}")

            start_time = time.time()
            sample(
                model_save_path=self.model_path,
                sample_save_path=save_path,
                real_data_path=self.real_data_path,
                num_samples=n_to_generate,
                task_type="binclass",
                model_type="mlp",
                model_params=cfg["model_params"],
                num_timesteps=self.num_noise_steps,
                gaussian_loss_type="mse",
                scheduler="cosine",
                T_dict=cfg["T_dict"],
                device=self.device,
                save_path=save_path,
                target_column=cfg["target_column"],
                categorical_columns=cfg["categorical_columns"],
                column_names=self.column_names
            )
            self.gen_time = time.time() - start_time

            return pd.read_csv(save_path)

        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None


    def generate_minority(self, train_data: pd.DataFrame, conditional_column, n_to_generate=None):
        try:
            class_counts = train_data[conditional_column].value_counts()
            minority_class = class_counts.idxmin()
            max_count = class_counts.max()

            if n_to_generate is None:
                n_to_generate = max_count - class_counts[minority_class]
            _log.info(f"Generating {n_to_generate} samples for minority class '{minority_class}' using TabDDPM...")

            # Paths for sampling
            save_path = os.path.join(self.model_path, "synthetic.csv")

            # Generate more samples than needed to filter for the minority class
            oversample_count = 2 * n_to_generate
            # Load training-time config
            with open(os.path.join(self.model_path, "config.json"), "r") as f:
                cfg = json.load(f)

            # Recompute d_in exactly like training
            with open(os.path.join(self.model_path, "info.json"), "r") as f:
                info = json.load(f)
            
            d_in = info["d_in"]
            self.model_params["d_in"] = d_in

            cfg["model_params"]["d_in"] = d_in
            _log.debug(f"Updated model_params['d_in'] to {d_in} based on info.json")

            start_time = time.time()
            sample(
                model_save_path=self.model_path,
                sample_save_path=save_path,
                real_data_path=self.real_data_path,
                num_samples=oversample_count,
                task_type="binclass",
                model_type="mlp",
                model_params=cfg["model_params"],
                num_timesteps=self.num_noise_steps,
                gaussian_loss_type="mse",
                scheduler="cosine",
                T_dict=cfg["T_dict"],
                device=self.device,
                save_path=save_path,
                target_column=cfg["target_column"],
                categorical_columns=cfg["categorical_columns"],
                column_names=self.column_names
            )
            self.gen_time = time.time() - start_time

            synthetic_df = pd.read_csv(save_path)
            minority_df = synthetic_df[synthetic_df[conditional_column] == minority_class]

            # Filter to exactly n_to_generate
            if len(minority_df) > n_to_generate:
                final_samples = minority_df.sample(n=n_to_generate, random_state=42)
            else:
                final_samples = minority_df

            augmented_df = pd.concat([train_data, final_samples], axis=0).reset_index(drop=True)
            return augmented_df

        except Exception as e:
            _log.warning(f"Minority generation failed: {e}")
            return train_data.copy()


    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='all', n_to_generate=None):
        if sampling_strategy == 'all':
            return self.generate_all(train_data, n_to_generate=n_to_generate)
        elif sampling_strategy == 'minority':
            return self.generate_minority(train_data, conditional_column=conditional_column, n_to_generate=n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: '{sampling_strategy}'.")

    

# class TabMTGenerator:

#     def __init__(self, epochs, batch_size, sampling_strategy, d_model, nhead, num_layers, verbose=True):
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.sampling_strategy = sampling_strategy
#         self.d_model = d_model
#         self.nhead = nhead
#         self.num_layers = num_layers
#         self.verbose = verbose
#         self.model = None
#         self.category_dims = None
#         self.label_encoders = None
#         self.scaler = None
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.field_dims = None
#         self.tabmt_columns = None
#         self.quantized_values = None
#         self.label_encoders = None


#     def preprocess(self, cfg:Config, df):
#         train_data, test_data = split_dataset(df, target_column=cfg.dataset.target_column, test_size=cfg.dataset.splits.test.size, random_state=cfg.dataset.splits.train.shuffle_seed)

#         train_data.to_csv(cfg.paths.processed_data_dir + cfg.dataset.splits.train.path, index=False)
#         test_data.to_csv(cfg.paths.processed_data_dir + cfg.dataset.splits.test.path, index=False)

#         categorical_cols = cfg.dataset.categorical_columns
#         numerical_cols = cfg.dataset.numerical_columns
#         target_col = cfg.dataset.target_column

#         self.label_encoders = {}
#         for col in categorical_cols + [target_col]:
#             le = LabelEncoder()
#             train_data[col] = le.fit_transform(train_data[col])
#             self.label_encoders[col] = le

#         # Quantize numerical columns using k-means
#         self.quantized_values = {}
#         n_bins = 10

#         for col in numerical_cols:
#             values = train_data[col].values.reshape(-1, 1)
#             km = KMeans(n_clusters=n_bins, n_init=10, random_state=42).fit(values)
#             train_data[col + "_quant"] = km.predict(values)
#             self.quantized_values[col] = km.cluster_centers_.flatten()

#         # Compute minority mask based on transformed target column
#         target_vals = train_data[target_col].values
#         counts = np.bincount(target_vals)
#         minority_class = np.argmin(counts)
#         is_minority = (target_vals == minority_class).astype(int)

#         self.tabmt_columns = categorical_cols + [col + "_quant" for col in numerical_cols] + [target_col]
#         df_tabmt = train_data[self.tabmt_columns]

#         # Track vocab sizes (+1 for mask token)
#         self.field_dims = [train_data[col].nunique() + 1 for col in self.tabmt_columns]
#         df_tensor = torch.tensor(df_tabmt.values, dtype=torch.long)

#         is_minority_tensor = torch.tensor(is_minority, dtype=torch.bool)

#         return df_tensor, is_minority_tensor

    
#     def fit(self, cfg:Config, X):
#         X = pd.read_csv("/misc/data29-bs/syngen01/02_clean/churn_modelling.csv") 
#         df_tensor, is_minority = self.preprocess(cfg, X)

#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.model = MaskedTransformer(field_dims=self.field_dims, d_model=self.d_model, nhead=self.nhead, num_layers=self.num_layers).to(device)
#         optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-4)
#         scheduler = torch.optim.lr_scheduler.LambdaLR(
#             optimizer,
#             lr_lambda=lambda epoch: min((epoch + 1) / 10, 1.0)
#         )

#         dataset = TensorDataset(df_tensor, is_minority)
#         loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

#         for epoch in range(self.epochs):
#             total_loss = 0
#             for (batch, batch_mask) in loader:
#                 batch = batch.to(device)
#                 batch_mask = batch_mask.to(device)
#                 loss = training_step(self.model, batch, is_minority=batch_mask)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 scheduler.step()
#                 total_loss += loss.item() * batch.size(0)
#             self.model.loss_values = pd.concat([self.model.loss_values,
#                                           pd.DataFrame([{'Epoch': epoch + 1, 'Loss': total_loss / len(loader.dataset)}])],
#                                          ignore_index=True)

#             print(f"Epoch {epoch+1} | Loss: {total_loss / len(df_tensor):.4f}")


#     def generate_minority(self, cfg:Config, df, n_to_generate=None):
#         # Optional: per-field temperature (can tune)
#         temps = [torch.tensor(1.0) for _ in self.field_dims]

#         class_counts = df[cfg.dataset.target_column].value_counts()
#         min_class = class_counts.idxmin()
#         max_count = class_counts.max()

#         # Generate 10 samples where Exited = 1
#         n_to_generate = max_count - class_counts[min_class]
#         fixed_targets = torch.full((n_to_generate,), 1, dtype=torch.long)
#         # samples = generate_batch(self.model, n=n_to_generate, l=len(self.field_dims), temps=temps, fixed_targets=fixed_targets)
#         samples = generate_samples_in_chunks(
#             self.model,
#             total=n_to_generate,
#             batch_size=500,
#             l=len(self.field_dims),
#             temps=temps,
#             fixed_targets=fixed_targets
#         )
#         samples = samples.cpu().numpy()

#         decoded = []
#         for i, col in enumerate(self.tabmt_columns):
#             col_values = samples[:, i]

#             if col in self.label_encoders:
#                 max_valid = len(self.label_encoders[col].classes_)  # exclude mask token
#                 safe_values = np.where(col_values >= max_valid, 0, col_values)  # fallback to 0 (or np.nan)
#                 val = self.label_encoders[col].inverse_transform(safe_values)
#             elif '_quant' in col:
#                 base_col = col.replace('_quant', '')
#                 centers = self.quantized_values[base_col]
#                 val = [centers[idx] if idx < len(centers) else np.nan for idx in col_values]
#             else:
#                 val = col_values
#             decoded.append(val)

#         decoded_df = pd.DataFrame(np.array(decoded).T, columns=self.tabmt_columns)
#         decode_column_map = {
#             **{f"{col}_quant": col for col in cfg.dataset.numerical_columns},
#             **{col: col for col in cfg.dataset.categorical_columns + [cfg.dataset.target_column]},
#         }
#         decoded_df = decoded_df.rename(columns=decode_column_map)

#         # Reorder according to original dataset
#         decoded_df = decoded_df[cfg.dataset.original_order]
        
#         # Ensure integer types for specific columns
#         int_cols = [col for col in cfg.dataset.numerical_columns + cfg.dataset.categorical_columns if df[col].dtype in ['int64', 'int32', 'int']]
#         decoded_df = decoded_df.dropna(subset=int_cols)
#         decoded_df[int_cols] = decoded_df[int_cols].round().astype(int)

#         float_cols = [col for col in cfg.dataset.numerical_columns if df[col].dtype in ['float64', 'float32']]
#         decoded_df = decoded_df.dropna(subset=float_cols)
#         decoded_df[float_cols] = decoded_df[float_cols].apply(pd.to_numeric, errors='coerce')
#         decoded_df[float_cols] = decoded_df[float_cols].round(2)

#         synthetic_data = pd.concat([df, decoded_df], axis=0).reset_index(drop=True)
#         # save_synthetic_data(cfg, df, synthetic_data)

#         return synthetic_data
    

#     def generate_all(self, cfg: Config, df, n_to_generate=None):
#         # Optional: per-field temperature (can tune)
#         temps = [torch.tensor(1.0) for _ in self.field_dims]

#         # Default to same size as original dataset
#         if n_to_generate is None:
#             n_to_generate = len(df)

#         # Generate unconditioned samples in chunks
#         samples = generate_samples_in_chunks(
#             model=self.model,
#             total=n_to_generate,
#             batch_size=500,
#             l=len(self.field_dims),
#             temps=temps,
#             fixed_targets=None  # no conditioning
#         )
#         samples = samples.cpu().numpy()

#         decoded = []
#         for i, col in enumerate(self.tabmt_columns):
#             col_values = samples[:, i]

#             if col in self.label_encoders:
#                 max_valid = len(self.label_encoders[col].classes_)
#                 safe_values = np.where(col_values >= max_valid, 0, col_values)
#                 val = self.label_encoders[col].inverse_transform(safe_values)
#             elif '_quant' in col:
#                 base_col = col.replace('_quant', '')
#                 centers = self.quantized_values[base_col]
#                 val = [centers[idx] if idx < len(centers) else np.nan for idx in col_values]
#             else:
#                 val = col_values
#             decoded.append(val)

#         decoded_df = pd.DataFrame(np.array(decoded).T, columns=self.tabmt_columns)

#         decode_column_map = {
#             **{f"{col}_quant": col for col in cfg.dataset.numerical_columns},
#             **{col: col for col in cfg.dataset.categorical_columns + [cfg.dataset.target_column]},
#         }
#         decoded_df = decoded_df.rename(columns=decode_column_map)

#         # Reorder according to original dataset
#         decoded_df = decoded_df[cfg.dataset.original_order]

#         # Ensure integer types for specific columns
#         int_cols = [col for col in cfg.dataset.numerical_columns + cfg.dataset.categorical_columns if df[col].dtype in ['int64', 'int32', 'int']]
#         decoded_df = decoded_df.dropna(subset=int_cols)
#         decoded_df[int_cols] = decoded_df[int_cols].round().astype(int)

#         # Ensure float precision
#         float_cols = [col for col in cfg.dataset.numerical_columns if df[col].dtype in ['float64', 'float32']]
#         decoded_df = decoded_df.dropna(subset=float_cols)
#         decoded_df[float_cols] = decoded_df[float_cols].apply(pd.to_numeric, errors='coerce')
#         decoded_df[float_cols] = decoded_df[float_cols].round(2)

#         return decoded_df
    

#     def generate(self, cfg:Config, df, n_to_generate=None):
#         # if self.sampling_strategy == '':
#         #     for strat in ['all', 'minority', 'not_majority']:
#         #         synthetic_data = getattr(self, f"generate_{strat}")(cfg, df)
#         #         save_synthetic_data(cfg, df, synthetic_data)
#         #     return None

#         if self.sampling_strategy == "minority":
#             synthetic_data = self.generate_minority(cfg, df, n_to_generate)
#         # elif self.sampling_strategy == "not majority":
#         #     synthetic_data = self.generate_not_majority(cfg, df)
#         elif self.sampling_strategy == "all":
#             synthetic_data = self.generate_all(cfg, df)
#         else:
#             raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")
        
#         # save_synthetic_data(cfg, df, synthetic_data)
#         return synthetic_data


class TTVAEGenerator:
    def __init__(self, epochs, batch_size, sampling_strategy, verbose=True, l2scale=1e-5, loss_factor=2, latent_dim=32,
                 embedding_dim=128, nhead=8, dim_feedforward=1028, dropout=0.1):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.l2scale = l2scale
        self.loss_factor = loss_factor
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.model = None
        self.training_history = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info(f"Using device: {self.device}")
        _log.info(f"GPU available: {torch.cuda.is_available()}")
        # _log.info(f"Model on GPU: {next(self.encoder.parameters()).is_cuda}")

        self.train_time = None
        self.gen_time = None
        self.final_loss = None


    def fit(self, df: pd.DataFrame, categorical_columns, conditional_column=None, save_path=''):
        if conditional_column is not None:
            if conditional_column not in df.columns:
                raise ValueError(f"Conditional column '{conditional_column}' not found in DataFrame.")
            target_col = conditional_column
        else:
            target_col = df.columns[-1]
        _log.info(f"Categorical columns: {categorical_columns}")
        discrete_cols = list(categorical_columns) + [target_col]

        self.model = TTVAE(
            epochs=self.epochs,
            batch_size=self.batch_size,
            device=self.device,
            verbose=self.verbose,
            l2scale=self.l2scale,
            loss_factor=self.loss_factor,
            latent_dim=self.latent_dim,
            embedding_dim=self.embedding_dim,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
        )

        _log.info(f"Saving model to {save_path}")
        _log.info(f"Fitting TTVAE model...")
        self.model.fit(df, discrete_columns=discrete_cols, save_path=save_path)

        self.training_history = self.model.loss_values
        self.final_loss = self.training_history['Loss'].iloc[-1] if not self.training_history.empty else None

    def load_model(self, model_path):
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, train_data: pd.DataFrame, n_to_generate=None):
        try:
            if n_to_generate is None:
                n_to_generate = len(train_data)
            _log.info(f"Number of samples to generate: {n_to_generate}")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None
        
    def generate_minority(self, train_data: pd.DataFrame, conditional_column, n_to_generate=None):
        class_counts = train_data[conditional_column].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]
        _log.info(f"Number of samples to generate for class '{minority_class}': {n_to_generate}")

        # if n_to_generate <= 0:
        #     _log.warning("No need to generate minority samples — already balanced.")
        #     return train_data.copy()

        batch_size = 2 * n_to_generate  # generate more to filter from
        collected = []

        while True:
            synthetic_samples = self.model.sample(n_samples=batch_size)
            synthetic_df = pd.DataFrame(synthetic_samples)
            minority_df = synthetic_df[synthetic_df[conditional_column] == minority_class]

            needed = n_to_generate - len(collected)
            if len(minority_df) > needed:
                collected.append(minority_df.sample(n=needed, random_state=42))
                break
            else:
                collected.append(minority_df)
                if sum(len(df) for df in collected) >= n_to_generate:
                    break

        final_minority_samples = pd.concat(collected, axis=0).head(n_to_generate)
        augmented_df = pd.concat([train_data, final_minority_samples], axis=0).reset_index(drop=True)
        return augmented_df


    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='all', n_to_generate=None):
        if sampling_strategy == 'all':
            synthetic_data = self.generate_all(train_data, n_to_generate=n_to_generate)
        elif sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(train_data, conditional_column=conditional_column, n_to_generate=n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: '{sampling_strategy}'.")

        return synthetic_data


class TTVAETBSGenerator:
    def __init__(self, epochs, batch_size, sampling_strategy, verbose=True, l2scale=1e-5, loss_factor=2, latent_dim=32,
                 embedding_dim=128, nhead=8, dim_feedforward=1028, dropout=0.1, cond_strategy='specific', conditional_column=None):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.l2scale = l2scale
        self.loss_factor = loss_factor
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.model = None
        self.training_history = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info(f"Using device: {self.device}")
        _log.info(f"GPU available: {torch.cuda.is_available()}")
        # _log.info(f"Model on GPU: {next(self.encoder.parameters()).is_cuda}")

        self.cond_strategy = cond_strategy
        self.conditional_column = conditional_column

        self.train_time = None
        self.gen_time = None
        self.final_loss = None


    def fit(self, df: pd.DataFrame, categorical_columns, conditional_column=None, save_path=''):
        if conditional_column is not None:
            if conditional_column not in df.columns:
                raise ValueError(f"Conditional column '{conditional_column}' not found in DataFrame.")
            target_col = conditional_column
        else:
            target_col = df.columns[-1]
        print(f"Categorical columns: {categorical_columns}")
        discrete_cols = list(categorical_columns) + [target_col]

        self.model = TTVAETBS(
            epochs=self.epochs,
            batch_size=self.batch_size,
            device=self.device,
            verbose=self.verbose,
            l2scale=self.l2scale,
            loss_factor=self.loss_factor,
            latent_dim=self.latent_dim,
            embedding_dim=self.embedding_dim,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
        )

        # Important: give it the correct save_dir according to sampling_strategy
        _log.info(f"Saving model to {save_path}")
        _log.info(f"Fitting TTVAE model with TBS...")
        self.model.fit(df, discrete_columns=discrete_cols, cond_strategy=self.cond_strategy, condition_column=conditional_column, save_path=save_path)

        self.training_history = self.model.loss_values
        self.final_loss = self.training_history['Loss'].iloc[-1] if not self.training_history.empty else None

    def load_model(self, model_path):
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, train_data: pd.DataFrame, n_to_generate=None):
        try:
            if n_to_generate is None:
                n_to_generate = len(train_data)
            _log.info(f"Number of samples to generate: {n_to_generate}")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None
        
    def generate_minority(self, train_data: pd.DataFrame, conditional_column, n_to_generate=None):
        class_counts = train_data[conditional_column].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]
        _log.info(f"Number of samples to generate for class '{minority_class}': {n_to_generate}")

        # if n_to_generate <= 0:
        #     _log.warning("No need to generate minority samples — already balanced.")
        #     return train_data.copy()

        batch_size = 2 * n_to_generate  # generate more to filter from
        collected = []
    
        while True:
            synthetic_samples = self.model.sample(n_samples=batch_size)
            synthetic_df = pd.DataFrame(synthetic_samples)
            minority_df = synthetic_df[synthetic_df[conditional_column] == minority_class]
    
            needed = n_to_generate - len(collected)
            if len(minority_df) > needed:
                collected.append(minority_df.sample(n=needed, random_state=42))
                break
            else:
                collected.append(minority_df)
                if sum(len(df) for df in collected) >= n_to_generate:
                    break
                
        final_minority_samples = pd.concat(collected, axis=0).head(n_to_generate)
        augmented_df = pd.concat([train_data, final_minority_samples], axis=0).reset_index(drop=True)
        return augmented_df


    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='all', n_to_generate=None):
        if sampling_strategy == 'all':
            synthetic_data = self.generate_all(train_data, n_to_generate=n_to_generate)
        elif sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(train_data, conditional_column=conditional_column, n_to_generate=n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: '{sampling_strategy}'.")

        return synthetic_data


class CTTVAEGenerator:
    def __init__(self, epochs, batch_size, sampling_strategy, verbose=True, l2scale=1e-5, loss_factor=2, latent_dim=32,
                 embedding_dim=128, nhead=8, dim_feedforward=1028, dropout=0.1, triplet_margin=0.2, cond_strategy='specific',
                 conditional_column=None):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.l2scale = l2scale
        self.loss_factor = loss_factor
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.triplet_margin = triplet_margin
        self.model = None
        self.training_history = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info(f"Using device: {self.device}")
        _log.info(f"GPU available: {torch.cuda.is_available()}")
        # _log.info(f"Model on GPU: {next(self.encoder.parameters()).is_cuda}")

        self.cond_strategy = cond_strategy
        self.conditional_column = conditional_column

        self.train_time = None
        self.gen_time = None
        self.final_loss = None

    def fit(self, df: pd.DataFrame, categorical_columns, conditional_column=None, save_path=''):
        if conditional_column is not None:
            if conditional_column not in df.columns:
                raise ValueError(f"Conditional column '{conditional_column}' not found in DataFrame.")
            target_col = conditional_column
        else:
            target_col = df.columns[-1]
        _log.info(f"Categorical columns: {categorical_columns}")
        discrete_cols = list(categorical_columns) + [target_col]

        if self.conditional_column is not None:
            conditional_column = self.conditional_column
        elif conditional_column is None:
            conditional_column = target_col

        _log.info(f"Conditional column: {conditional_column}")
        
        self.model = CTTVAE(
            epochs=self.epochs,
            batch_size=self.batch_size,
            device=self.device,
            verbose=self.verbose,
            l2scale=self.l2scale,
            loss_factor=self.loss_factor,
            latent_dim=self.latent_dim,
            embedding_dim=self.embedding_dim,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            triplet_margin=self.triplet_margin
        )

        _log.info(f"Saving model to {save_path}")
        _log.info(f"Fitting CTTVAE model...")
        self.model.fit(df, discrete_columns=discrete_cols, cond_strategy='specific_column', condition_column=conditional_column, save_path=save_path)

        self.training_history = self.model.loss_values
        self.final_loss = self.training_history['Loss'].iloc[-1] if not self.training_history.empty else None

    def load_model(self, model_path):
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, train_data: pd.DataFrame, n_to_generate=None):
        try:
            if n_to_generate is None:
                n_to_generate = len(train_data)
            _log.info(f"Generating {n_to_generate} synthetic samples using CTTVAE...")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None

    def generate_minority(self, train_data: pd.DataFrame, conditional_column, n_to_generate=None):
        class_counts = train_data[conditional_column].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        # if n_to_generate <= 0:
        #     _log.warning("No need to generate minority samples — already balanced.")
        #     return train_data.copy()

        # Sample synthetic data conditioned on the minority instance
        synthetic_samples = self.model.sample(
            n_samples=n_to_generate,
            condition_column=conditional_column,
            condition_value=minority_class
        )
        minority_samples = pd.DataFrame(synthetic_samples)

        # if len(minority_samples) > n_to_generate:
        #     minority_samples = minority_samples.sample(n=n_to_generate, random_state=42)
        # elif len(minority_samples) < n_to_generate:
        #     _log.warning(f"Generated only {len(minority_samples)} minority samples instead of {n_to_generate}")

        augmented_df = pd.concat([train_data, minority_samples], axis=0).reset_index(drop=True)
        return augmented_df

    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='all', n_to_generate=None):
        if sampling_strategy == 'all':
            synthetic_data = self.generate_all(train_data, n_to_generate)
        elif sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(train_data, conditional_column=conditional_column, n_to_generate=n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: '{sampling_strategy}'.")

        return synthetic_data


class CTTVAETBSGenerator:
    def __init__(self, epochs, batch_size, sampling_strategy, verbose=True, l2scale=1e-5, loss_factor=2, latent_dim=32,
                 embedding_dim=128, nhead=8, dim_feedforward=1028, dropout=0.1, triplet_margin=0.2, cond_strategy='specific',
                 conditional_column=None):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.l2scale = l2scale
        self.loss_factor = loss_factor
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.triplet_margin = triplet_margin
        self.model = None
        self.training_history = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info(f"Using device: {self.device}")
        _log.info(f"GPU available: {torch.cuda.is_available()}")
        # _log.info(f"Model on GPU: {next(self.encoder.parameters()).is_cuda}")

        self.cond_strategy = cond_strategy
        self.conditional_column = conditional_column

        self.train_time = None
        self.gen_time = None
        self.final_loss = None

    def fit(self, df: pd.DataFrame, categorical_columns, conditional_column=None, save_path=''):
        if conditional_column is not None:
            if conditional_column not in df.columns:
                raise ValueError(f"Conditional column '{conditional_column}' not found in DataFrame.")
            target_col = conditional_column
        else:
            target_col = df.columns[-1]
        _log.info(f"Categorical columns: {categorical_columns}")
        discrete_cols = list(categorical_columns) + [target_col]

        if self.conditional_column is not None:
            conditional_column = self.conditional_column
        elif conditional_column is None:
            conditional_column = target_col

        _log.info(f"Conditional column: {conditional_column}")

        self.model = CTTVAETBS(
            epochs=self.epochs,
            batch_size=self.batch_size,
            device=self.device,
            verbose=self.verbose,
            l2scale=self.l2scale,
            loss_factor=self.loss_factor,
            latent_dim=self.latent_dim,
            embedding_dim=self.embedding_dim,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            triplet_margin=self.triplet_margin
        )

        _log.info(f"Saving model to {save_path}")
        _log.info(f"Fitting CTTVAE+TBS model...")
        self.model.fit(df, discrete_columns=discrete_cols, cond_strategy=self.cond_strategy, condition_column=conditional_column, save_path=save_path)

        self.training_history = self.model.loss_values
        self.final_loss = self.training_history['Loss'].iloc[-1] if not self.training_history.empty else None

    def load_model(self, model_path):
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, train_data: pd.DataFrame, n_to_generate=None):
        try:
            if n_to_generate is None:
                n_to_generate = len(train_data)
            _log.info(f"Generating {n_to_generate} synthetic samples using CTTVAE...")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None

    def generate_minority(self, train_data: pd.DataFrame, conditional_column, n_to_generate=None):
        class_counts = train_data[conditional_column].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        # if n_to_generate <= 0:
        #     _log.warning("No need to generate minority samples — already balanced.")
        #     return train_data.copy()

        # Sample synthetic data conditioned on the minority instance
        synthetic_samples = self.model.sample(
            n_samples=n_to_generate,
            condition_column=conditional_column,
            condition_value=minority_class
        )
        minority_samples = pd.DataFrame(synthetic_samples)

        # if len(minority_samples) > n_to_generate:
        #     minority_samples = minority_samples.sample(n=n_to_generate, random_state=42)
        # elif len(minority_samples) < n_to_generate:
        #     _log.warning(f"Generated only {len(minority_samples)} minority samples instead of {n_to_generate}")

        augmented_df = pd.concat([train_data, minority_samples], axis=0).reset_index(drop=True)
        return augmented_df

    def generate(self, train_data: pd.DataFrame, conditional_column, sampling_strategy='all', n_to_generate=None):
        if sampling_strategy == 'all':
            synthetic_data = self.generate_all(train_data, n_to_generate)
        elif sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(train_data, conditional_column=conditional_column, n_to_generate=n_to_generate)
        else:
            raise ValueError(f"Unknown sampling strategy: '{sampling_strategy}'.")

        return synthetic_data