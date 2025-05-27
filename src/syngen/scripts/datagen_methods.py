from abc import ABC, abstractmethod
from imblearn.over_sampling import RandomOverSampler, SMOTE, SMOTENC
import pandas as pd
import numpy as np
import pandas as pd
import os
import pickle
import time
import logging
from omegaconf import DictConfig as Config
import torch 
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from collections import Counter
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer, CopulaGANSynthesizer
from sdv.sampling import Condition
from sdv.metadata import SingleTableMetadata
from sklearn.neighbors import NearestNeighbors
from src.syngen.ttvae.tabmt import *
from src.syngen.ttvae.ttvae import TTVAE
from src.syngen.ttvae.ttvae_csag import TTVAECSAG
from src.syngen.ttvae.ttvae_tbs import TTVAETBS
from src.syngen.cttvae.cttvae import CTTVAE
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from typing import Tuple 


_log = logging.getLogger(__name__)


def split_dataset(df: pd.DataFrame, cfg: Config, test_size=0.2, random_state=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=[cfg.dataset.target_column])
    y = df[cfg.dataset.target_column]

    # splitting while preserving the same class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Merge back features and labels for both subsets
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
    return train_data, test_data


def save_synthetic_data(cfg:Config, df, synthetic_data):
    out_dir = os.path.join(cfg.paths.synth_data_dir, cfg.datagen_method.name, cfg.datagen_method.params.sampling_strategy)
    os.makedirs(out_dir, exist_ok=True)

    out_file = os.path.join(out_dir, cfg.dataset.synthetic_path)
    synthetic_data.to_csv(out_file, index=False)
    _log.info(f"Synthetic data saved to {out_file}")

    _log.info("Original distribution:")
    _log.info(df[cfg.dataset.target_column].value_counts(normalize=True))

    _log.info("Synthetic distribution:")
    _log.info(synthetic_data[cfg.dataset.target_column].value_counts(normalize=True))


class InterpolationMethods(ABC):

    def __init__(self, sampling_strategy='minority', random_state=None):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state


    def generate(self, cfg:Config, df):
        target_col = cfg.dataset.target_column
        X = df.drop(columns=[target_col])
        y = df[target_col]
        _log.info(Counter(y))
        X_resampled, y_resampled = self.sampler.fit_resample(X, y)
        _log.info(Counter(y_resampled))
        synthetic_data = pd.concat([X_resampled, y_resampled], axis=1)
        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data


class RandomOverSampling(InterpolationMethods):

    def __init__(self, sampling_strategy='minority', random_state=None):
        super().__init__(sampling_strategy, random_state)
        self.sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)


class Smote(InterpolationMethods):

    def __init__(self, sampling_strategy='minority', random_state=None):
        super().__init__(sampling_strategy, random_state)
        self.sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
    

    def _generate_fully_synthetic(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        n_total = len(df)

        X = df.drop(columns=[target_col])
        y = df[target_col]

        proportions = y.value_counts(normalize=True)
        samples_per_class = {cls: int(n_total * prop) for cls, prop in proportions.items()}

        synthetic_parts = []

        for cls, n_samples in samples_per_class.items():
            class_df = df[df[target_col] == cls].reset_index(drop=True)
            if len(class_df) < 2:
                continue

            X_cls = class_df.drop(columns=[target_col]).values
            y_cls = class_df[target_col].values

            nn = NearestNeighbors(n_neighbors=2).fit(X_cls)
            neighbors = nn.kneighbors(return_distance=False)

            synth_rows = []
            for _ in range(n_samples):
                i = np.random.randint(len(X_cls))
                j = neighbors[i][1]
                lam = np.random.rand()
                interpolated = lam * X_cls[i] + (1 - lam) * X_cls[j]
                synth_rows.append(interpolated)

            synth_df = pd.DataFrame(synth_rows, columns=class_df.columns.drop(target_col))
            synth_df[target_col] = cls
            synthetic_parts.append(synth_df)

        synthetic_df = pd.concat(synthetic_parts, axis=0).reset_index(drop=True)
        save_synthetic_data(cfg, df, synthetic_data=synthetic_df)
        return synthetic_df


    def generate(self, cfg: Config, df: pd.DataFrame):
        if self.sampling_strategy == "all":
            return self._generate_fully_synthetic(cfg, df)
        else:
            return super().generate(cfg, df)


class SmoteENC(InterpolationMethods):

    def __init__(self, sampling_strategy='minority', random_state=None):
        super().__init__(sampling_strategy, random_state)
        self.sampler = SMOTENC(sampling_strategy=sampling_strategy, random_state=random_state)


    def _generate_fully_synthetic(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        n_total = len(df)

        X = df.drop(columns=[target_col])
        y = df[target_col]

        proportions = y.value_counts(normalize=True)
        samples_per_class = {cls: int(n_total * prop) for cls, prop in proportions.items()}

        synthetic_parts = []

        for cls, n_samples in samples_per_class.items():
            class_df = df[df[target_col] == cls].reset_index(drop=True)
            if len(class_df) < 2:
                continue

            X_cls = class_df.drop(columns=[target_col]).values
            y_cls = class_df[target_col].values

            nn = NearestNeighbors(n_neighbors=2).fit(X_cls)
            neighbors = nn.kneighbors(return_distance=False)

            synth_rows = []
            for _ in range(n_samples):
                i = np.random.randint(len(X_cls))
                j = neighbors[i][1]
                lam = np.random.rand()
                interpolated = lam * X_cls[i] + (1 - lam) * X_cls[j]
                synth_rows.append(interpolated)

            synth_df = pd.DataFrame(synth_rows, columns=class_df.columns.drop(target_col))
            synth_df[target_col] = cls
            synthetic_parts.append(synth_df)

        synthetic_df = pd.concat(synthetic_parts, axis=0).reset_index(drop=True)
        save_synthetic_data(cfg, df, synthetic_data=synthetic_df)
        return synthetic_df


    def generate(self, cfg: Config, df: pd.DataFrame):
        if self.sampling_strategy == "all":
            return self._generate_fully_synthetic(cfg, df)
        else:
            return super().generate(cfg, df)


class BaseSDVGenerator(ABC):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=None, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.pac = pac
        self.model = None


    @abstractmethod
    def get_model_class(self):
        pass


    def fit(self, cfg:Config, X):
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


    def _load_model(self, cfg):
        model_path = os.path.join(
            cfg.paths.datagen_methods_dir,
            f"{cfg.datagen_method.name}/{cfg.dataset.name}",
            cfg.datagen_method.model_filename
        )
        self.model = self.get_model_class().load(model_path)


    def generate_minority(self, cfg:Config, df, n_to_generate=None):
        """
        Generate synthetic samples for just the minority class.
        """
        self._load_model(cfg)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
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
                        column_values={target_col: min_class},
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
            return pd.concat([df, balanced_df], axis=0).reset_index(drop=True)
        
        return None


    def generate_not_majority(self, cfg:Config, df):
        """
        Generate synthetic samples for all classes except the majority class, to balance the dataset.
        """
        self._load_model(cfg)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        max_class = class_counts.idxmax()
        max_count = class_counts[max_class]

        balanced_samples = []

        for cls in class_counts.index:
            if cls == max_class:
                continue

            n_to_generate = max_count - class_counts[cls]
            _log.info(f"Number of samples to generate for class '{cls}': {n_to_generate}")

            if n_to_generate > 0:
                try:
                    condition = Condition(
                        column_values={target_col: cls},
                        num_rows=n_to_generate
                    )

                    samples = self.model.sample_from_conditions(
                        conditions=[condition]
                    )

                    balanced_samples.append(samples)

                except Exception as e:
                    _log.warning(f"Conditional generation for class {cls} failed: {e}")

        if balanced_samples:
            balanced_df = pd.concat(balanced_samples, axis=0).reset_index(drop=True)
            synthetic_data = pd.concat([df, balanced_df], axis=0).reset_index(drop=True)
            synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
            _log.info(f"Partially balanced synthetic data (excluding majority class) saved to: {synthetic_data_path}")
            return synthetic_data

        return None


    def generate_all(self, cfg, df, n_to_generate=None):
        self._load_model(cfg)
        try:
            if n_to_generate is None:
                n_to_generate = len(df)
            _log.info(f"Number of samples to generate: {n_to_generate}")
            return self.model.sample(n_to_generate)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None


    def generate(self, cfg:Config, df, n_to_generate=None):
        if self.sampling_strategy == '':
            for strat in ['all', 'minority', 'not_majority']:
                synthetic_data = getattr(self, f"generate_{strat}")(cfg, df)
                save_synthetic_data(cfg, df, synthetic_data)
            return None

        if self.sampling_strategy == "minority":
            synthetic_data = self.generate_minority(cfg, df, n_to_generate)
        elif self.sampling_strategy == "not majority":
            synthetic_data = self.generate_not_majority(cfg, df)
        elif self.sampling_strategy == "all":
            synthetic_data = self.generate_all(cfg, df)
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")
        
        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data


class CTGANGenerator(BaseSDVGenerator):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=1, verbose=True):
        super().__init__(epochs, batch_size, sampling_strategy, pac, verbose)
        self.losses = []

    def get_model_class(self):
        return CTGANSynthesizer
        

class CopulaGANGenerator(BaseSDVGenerator):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=1, verbose=True):
        super().__init__(epochs, batch_size, sampling_strategy, pac, verbose)
        self.losses = []
    
    def get_model_class(self):
        return CopulaGANSynthesizer


class TVAEGenerator(BaseSDVGenerator):

    def __init__(self, epochs, batch_size, sampling_strategy, pac=None, verbose=True):
        super().__init__(epochs, batch_size, sampling_strategy, pac, verbose)

    def get_model_class(self):
        return TVAESynthesizer
    

class TabMTGenerator:

    def __init__(self, epochs, batch_size, sampling_strategy, d_model, nhead, num_layers, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.verbose = verbose
        self.model = None
        self.category_dims = None
        self.label_encoders = None
        self.scaler = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.field_dims = None
        self.tabmt_columns = None
        self.quantized_values = None
        self.label_encoders = None


    def preprocess(self, cfg:Config, df):
        train_data, test_data = split_dataset(df, cfg, test_size=cfg.dataset.splits.test.size, random_state=cfg.dataset.splits.train.shuffle_seed)

        train_data.to_csv(cfg.paths.processed_data_dir + cfg.dataset.splits.train.path, index=False)
        test_data.to_csv(cfg.paths.processed_data_dir + cfg.dataset.splits.test.path, index=False)

        categorical_cols = cfg.dataset.categorical_columns
        numerical_cols = cfg.dataset.numerical_columns
        target_col = cfg.dataset.target_column

        self.label_encoders = {}
        for col in categorical_cols + [target_col]:
            le = LabelEncoder()
            train_data[col] = le.fit_transform(train_data[col])
            self.label_encoders[col] = le

        # Quantize numerical columns using k-means
        self.quantized_values = {}
        n_bins = 10

        for col in numerical_cols:
            values = train_data[col].values.reshape(-1, 1)
            km = KMeans(n_clusters=n_bins, n_init=10, random_state=42).fit(values)
            train_data[col + "_quant"] = km.predict(values)
            self.quantized_values[col] = km.cluster_centers_.flatten()

        # Compute minority mask based on transformed target column
        target_vals = train_data[target_col].values
        counts = np.bincount(target_vals)
        minority_class = np.argmin(counts)
        is_minority = (target_vals == minority_class).astype(int)

        self.tabmt_columns = categorical_cols + [col + "_quant" for col in numerical_cols] + [target_col]
        df_tabmt = train_data[self.tabmt_columns]

        # Track vocab sizes (+1 for mask token)
        self.field_dims = [train_data[col].nunique() + 1 for col in self.tabmt_columns]
        df_tensor = torch.tensor(df_tabmt.values, dtype=torch.long)

        is_minority_tensor = torch.tensor(is_minority, dtype=torch.bool)

        return df_tensor, is_minority_tensor

    
    def fit(self, cfg:Config, X):
        X = pd.read_csv("/misc/data29-bs/syngen01/02_clean/churn_modelling.csv") 
        df_tensor, is_minority = self.preprocess(cfg, X)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MaskedTransformer(field_dims=self.field_dims, d_model=self.d_model, nhead=self.nhead, num_layers=self.num_layers).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: min((epoch + 1) / 10, 1.0)
        )

        dataset = TensorDataset(df_tensor, is_minority)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            total_loss = 0
            for (batch, batch_mask) in loader:
                batch = batch.to(device)
                batch_mask = batch_mask.to(device)
                loss = training_step(self.model, batch, is_minority=batch_mask)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.item() * batch.size(0)
            self.model.loss_values = pd.concat([self.model.loss_values,
                                          pd.DataFrame([{'Epoch': epoch + 1, 'Loss': total_loss / len(loader.dataset)}])],
                                         ignore_index=True)

            print(f"Epoch {epoch+1} | Loss: {total_loss / len(df_tensor):.4f}")


    def generate_minority(self, cfg:Config, df, n_to_generate=None):
        # Optional: per-field temperature (can tune)
        temps = [torch.tensor(1.0) for _ in self.field_dims]

        class_counts = df[cfg.dataset.target_column].value_counts()
        min_class = class_counts.idxmin()
        max_count = class_counts.max()

        # Generate 10 samples where Exited = 1
        n_to_generate = max_count - class_counts[min_class]
        fixed_targets = torch.full((n_to_generate,), 1, dtype=torch.long)
        # samples = generate_batch(self.model, n=n_to_generate, l=len(self.field_dims), temps=temps, fixed_targets=fixed_targets)
        samples = generate_samples_in_chunks(
            self.model,
            total=n_to_generate,
            batch_size=500,
            l=len(self.field_dims),
            temps=temps,
            fixed_targets=fixed_targets
        )
        samples = samples.cpu().numpy()

        decoded = []
        for i, col in enumerate(self.tabmt_columns):
            col_values = samples[:, i]

            if col in self.label_encoders:
                max_valid = len(self.label_encoders[col].classes_)  # exclude mask token
                safe_values = np.where(col_values >= max_valid, 0, col_values)  # fallback to 0 (or np.nan)
                val = self.label_encoders[col].inverse_transform(safe_values)
            elif '_quant' in col:
                base_col = col.replace('_quant', '')
                centers = self.quantized_values[base_col]
                val = [centers[idx] if idx < len(centers) else np.nan for idx in col_values]
            else:
                val = col_values
            decoded.append(val)

        decoded_df = pd.DataFrame(np.array(decoded).T, columns=self.tabmt_columns)
        decode_column_map = {
            **{f"{col}_quant": col for col in cfg.dataset.numerical_columns},
            **{col: col for col in cfg.dataset.categorical_columns + [cfg.dataset.target_column]},
        }
        decoded_df = decoded_df.rename(columns=decode_column_map)

        # Reorder according to original dataset
        decoded_df = decoded_df[cfg.dataset.original_order]
        
        # Ensure integer types for specific columns
        int_cols = [col for col in cfg.dataset.numerical_columns + cfg.dataset.categorical_columns if df[col].dtype in ['int64', 'int32', 'int']]
        decoded_df = decoded_df.dropna(subset=int_cols)
        decoded_df[int_cols] = decoded_df[int_cols].round().astype(int)

        float_cols = [col for col in cfg.dataset.numerical_columns if df[col].dtype in ['float64', 'float32']]
        decoded_df = decoded_df.dropna(subset=float_cols)
        decoded_df[float_cols] = decoded_df[float_cols].apply(pd.to_numeric, errors='coerce')
        decoded_df[float_cols] = decoded_df[float_cols].round(2)

        synthetic_data = pd.concat([df, decoded_df], axis=0).reset_index(drop=True)
        # save_synthetic_data(cfg, df, synthetic_data)

        return synthetic_data
    

    def generate_all(self, cfg: Config, df, n_to_generate=None):
        # Optional: per-field temperature (can tune)
        temps = [torch.tensor(1.0) for _ in self.field_dims]

        # Default to same size as original dataset
        if n_to_generate is None:
            n_to_generate = len(df)

        # Generate unconditioned samples in chunks
        samples = generate_samples_in_chunks(
            model=self.model,
            total=n_to_generate,
            batch_size=500,
            l=len(self.field_dims),
            temps=temps,
            fixed_targets=None  # no conditioning
        )
        samples = samples.cpu().numpy()

        decoded = []
        for i, col in enumerate(self.tabmt_columns):
            col_values = samples[:, i]

            if col in self.label_encoders:
                max_valid = len(self.label_encoders[col].classes_)
                safe_values = np.where(col_values >= max_valid, 0, col_values)
                val = self.label_encoders[col].inverse_transform(safe_values)
            elif '_quant' in col:
                base_col = col.replace('_quant', '')
                centers = self.quantized_values[base_col]
                val = [centers[idx] if idx < len(centers) else np.nan for idx in col_values]
            else:
                val = col_values
            decoded.append(val)

        decoded_df = pd.DataFrame(np.array(decoded).T, columns=self.tabmt_columns)

        decode_column_map = {
            **{f"{col}_quant": col for col in cfg.dataset.numerical_columns},
            **{col: col for col in cfg.dataset.categorical_columns + [cfg.dataset.target_column]},
        }
        decoded_df = decoded_df.rename(columns=decode_column_map)

        # Reorder according to original dataset
        decoded_df = decoded_df[cfg.dataset.original_order]

        # Ensure integer types for specific columns
        int_cols = [col for col in cfg.dataset.numerical_columns + cfg.dataset.categorical_columns if df[col].dtype in ['int64', 'int32', 'int']]
        decoded_df = decoded_df.dropna(subset=int_cols)
        decoded_df[int_cols] = decoded_df[int_cols].round().astype(int)

        # Ensure float precision
        float_cols = [col for col in cfg.dataset.numerical_columns if df[col].dtype in ['float64', 'float32']]
        decoded_df = decoded_df.dropna(subset=float_cols)
        decoded_df[float_cols] = decoded_df[float_cols].apply(pd.to_numeric, errors='coerce')
        decoded_df[float_cols] = decoded_df[float_cols].round(2)

        return decoded_df
    

    def generate(self, cfg:Config, df, n_to_generate=None):
        if self.sampling_strategy == '':
            for strat in ['all', 'minority', 'not_majority']:
                synthetic_data = getattr(self, f"generate_{strat}")(cfg, df)
                save_synthetic_data(cfg, df, synthetic_data)
            return None

        if self.sampling_strategy == "minority":
            synthetic_data = self.generate_minority(cfg, df, n_to_generate)
        # elif self.sampling_strategy == "not majority":
        #     synthetic_data = self.generate_not_majority(cfg, df)
        elif self.sampling_strategy == "all":
            synthetic_data = self.generate_all(cfg, df)
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")
        
        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data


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

    def fit(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        categorical_cols = cfg.dataset.categorical_columns
        print(f"Categorical columns: {categorical_cols}")
        discrete_cols = list(categorical_cols) + [target_col]

        save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name, cfg.datagen_method.params.sampling_strategy)
        os.makedirs(save_dir, exist_ok=True)

        model = TTVAE(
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
        print(f"Saving model to {save_dir}")
        _log.info(f"Saving model to {save_dir}")
        _log.info(f"Fitting TTVAE model...")
        model.fit(df, discrete_columns=discrete_cols, save_path=save_dir)

        self.model = model
        self.training_history = model.loss_values

    def _load_model(self, cfg):
        model_path = os.path.join(
            cfg.paths.datagen_methods_dir,
            cfg.datagen_method.name,
            cfg.datagen_method.params.sampling_strategy,
            "ttvae.pt"
        )
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        try:
            if n_to_generate is None:
                n_to_generate = len(df)
            _log.info(f"Generating {n_to_generate} synthetic samples using TTVAE...")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None
        
    def generate_minority(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        if n_to_generate <= 0:
            _log.warning("No need to generate minority samples — already balanced.")
            return df.copy()

        _log.info(f"Generating {n_to_generate} minority class ({minority_class}) samples using TTVAE...")

        # Sample synthetic data
        synthetic_samples = self.model.sample(n_samples=n_to_generate)
        synthetic_df = pd.DataFrame(synthetic_samples)

        # Filter only rows where target_col == minority_class
        minority_samples = synthetic_df[synthetic_df[target_col] == minority_class]

        # If too many or too few, adjust
        if len(minority_samples) > n_to_generate:
            minority_samples = minority_samples.sample(n=n_to_generate, random_state=42)
        elif len(minority_samples) < n_to_generate:
            _log.warning(f"Generated only {len(minority_samples)} minority samples instead of {n_to_generate}")

        # Concatenate with original dataset
        augmented_df = pd.concat([df, minority_samples], axis=0).reset_index(drop=True)

        return augmented_df


    def generate(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.sampling_strategy == 'all':
            synthetic_data = self.generate_all(cfg, df, n_to_generate)
        elif self.sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(cfg, df, n_to_generate)
        else:
            raise ValueError(f"TTVAE currently only supports 'all' sampling strategy, not '{self.sampling_strategy}'.")

        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data
    

class TTVAECSAGGenerator:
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

    def fit(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        categorical_cols = cfg.dataset.categorical_columns
        discrete_cols = list(categorical_cols) + [target_col]

        save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name, cfg.datagen_method.params.sampling_strategy)
        os.makedirs(save_dir, exist_ok=True)

        model = TTVAECSAG(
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
        print(f"Saving model to {save_dir}")
        _log.info(f"Saving model to {save_dir}")
        _log.info(f"Fitting TTVAE model with CSAG...")
        model.fit(df, discrete_columns=discrete_cols, save_path=save_dir)

        self.model = model
        self.training_history.append({"final_loss": None})

    def _load_model(self, cfg):
        model_path = os.path.join(
            cfg.paths.datagen_methods_dir,
            cfg.datagen_method.name,
            cfg.datagen_method.params.sampling_strategy,
            "model.pt"   # NOT just under dataset name!
        )
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        try:
            if n_to_generate is None:
                n_to_generate = len(df)
            _log.info(f"Generating {n_to_generate} synthetic samples using TTVAE...")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None
        
    def generate_minority(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        if n_to_generate <= 0:
            _log.warning("No need to generate minority samples — already balanced.")
            return df.copy()

        _log.info(f"Generating {n_to_generate} minority class ({minority_class}) samples using TTVAE with CSAG...")

        # Sample synthetic data
        synthetic_samples = self.model.sample(n_samples=n_to_generate)
        synthetic_df = pd.DataFrame(synthetic_samples)

        # Filter only rows where target_col == minority_class
        minority_samples = synthetic_df[synthetic_df[target_col] == minority_class]

        # If too many or too few, adjust
        if len(minority_samples) > n_to_generate:
            minority_samples = minority_samples.sample(n=n_to_generate, random_state=42)
        elif len(minority_samples) < n_to_generate:
            _log.warning(f"Generated only {len(minority_samples)} minority samples instead of {n_to_generate}")

        # Concatenate with original dataset
        augmented_df = pd.concat([df, minority_samples], axis=0).reset_index(drop=True)

        return augmented_df


    def generate(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.sampling_strategy == 'all':
            synthetic_data = self.generate_all(cfg, df, n_to_generate)
        elif self.sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(cfg, df, n_to_generate)
        else:
            raise ValueError(f"TTVAE currently only supports 'all' sampling strategy, not '{self.sampling_strategy}'.")

        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data


class TTVAETBSGenerator:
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

    def fit(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        categorical_cols = cfg.dataset.categorical_columns
        print(f"Categorical columns: {categorical_cols}")
        discrete_cols = list(categorical_cols) + [target_col]

        save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name, cfg.datagen_method.params.sampling_strategy)
        os.makedirs(save_dir, exist_ok=True)

        model = TTVAETBS(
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

        print(f"Saving model to {save_dir}")
        _log.info(f"Saving model to {save_dir}")
        _log.info(f"Fitting TTVAE model with TBS...")
        model.fit(df, discrete_columns=discrete_cols, save_path=save_dir)

        self.model = model
        self.training_history.append({"final_loss": None})

    def _load_model(self, cfg):
        model_path = os.path.join(
            cfg.paths.datagen_methods_dir,
            cfg.datagen_method.name,
            cfg.datagen_method.params.sampling_strategy,
            "model.pt"
        )
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        try:
            if n_to_generate is None:
                n_to_generate = len(df)
            _log.info(f"Generating {n_to_generate} synthetic samples using TTVAE...")
            generated_data = self.model.sample(n_samples=n_to_generate)
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None

    def generate_minority(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        if n_to_generate <= 0:
            _log.warning("No need to generate minority samples — already balanced.")
            return df.copy()

        _log.info(f"Generating {n_to_generate} minority class ({minority_class}) samples using TTVAE...")

        synthetic_samples = self.model.sample(n_samples=n_to_generate)
        synthetic_df = pd.DataFrame(synthetic_samples)
        print(synthetic_df.columns)

        minority_samples = synthetic_df[synthetic_df[target_col] == minority_class]

        if len(minority_samples) > n_to_generate:
            minority_samples = minority_samples.sample(n=n_to_generate, random_state=42)
        elif len(minority_samples) < n_to_generate:
            _log.warning(f"Generated only {len(minority_samples)} minority samples instead of {n_to_generate}")

        augmented_df = pd.concat([df, minority_samples], axis=0).reset_index(drop=True)

        return augmented_df

    def generate(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.sampling_strategy == 'all':
            synthetic_data = self.generate_all(cfg, df, n_to_generate)
        elif self.sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(cfg, df, n_to_generate)
        else:
            raise ValueError(f"TTVAE currently only supports 'all' and 'minority' sampling strategies, not '{self.sampling_strategy}'.")

        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data


class CTTVAEGenerator:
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

    def fit(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        categorical_cols = cfg.dataset.categorical_columns
        print(f"Categorical columns: {categorical_cols}")
        discrete_cols = list(categorical_cols) + [target_col]

        save_dir = os.path.join(cfg.paths.datagen_methods_dir, cfg.datagen_method.name, cfg.datagen_method.params.sampling_strategy)
        os.makedirs(save_dir, exist_ok=True)

        model = CTTVAE(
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

        print(f"Saving model to {save_dir}")
        _log.info(f"Saving model to {save_dir}")
        _log.info(f"Fitting CTTVAE model...")
        model.fit(df, discrete_columns=discrete_cols, cond_strategy='specific_column', condition_column='Exited', save_path=save_dir)

        self.model = model
        self.training_history = model.loss_values

    def _load_model(self, cfg):
        model_path = os.path.join(
            cfg.paths.datagen_methods_dir,
            cfg.datagen_method.name,
            cfg.datagen_method.params.sampling_strategy,
            "model.pt"
        )
        self.model = torch.load(model_path, map_location=self.device)

    def generate_all(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        try:
            if n_to_generate is None:
                n_to_generate = len(df)
            _log.info(f"Generating {n_to_generate} synthetic samples using CTTVAE...")
            generated_data = self.model.sample(n_samples=n_to_generate, condition_column="Exited")
            return pd.DataFrame(generated_data)
        except Exception as e:
            _log.warning(f"Generation failed: {e}")
            return None

    def generate_minority(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.model is None:
            self._load_model(cfg)

        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        minority_class = class_counts.idxmin()
        max_count = class_counts.max()

        if n_to_generate is None:
            n_to_generate = max_count - class_counts[minority_class]

        if n_to_generate <= 0:
            _log.warning("No need to generate minority samples — already balanced.")
            return df.copy()

        _log.info(f"Generating {n_to_generate} minority class ({minority_class}) samples using CTTVAE...")
        print(minority_class)
        synthetic_samples = self.model.sample(
            n_samples=n_to_generate,
            condition_column=target_col,
            condition_value=minority_class
        )
        print(pd.DataFrame(synthetic_samples)[target_col].value_counts(normalize=True))
        minority_samples = pd.DataFrame(synthetic_samples)

        # if len(minority_samples) > n_to_generate:
        #     minority_samples = minority_samples.sample(n=n_to_generate, random_state=42)
        # elif len(minority_samples) < n_to_generate:
        #     _log.warning(f"Generated only {len(minority_samples)} minority samples instead of {n_to_generate}")

        augmented_df = pd.concat([df, minority_samples], axis=0).reset_index(drop=True)

        return augmented_df

    def generate(self, cfg: Config, df: pd.DataFrame, n_to_generate=None):
        if self.sampling_strategy == 'all':
            synthetic_data = self.generate_all(cfg, df, n_to_generate)
        elif self.sampling_strategy == 'minority':
            synthetic_data = self.generate_minority(cfg, df, n_to_generate)
        else:
            raise ValueError(f"CTTVAE currently only supports 'all' and 'minority' sampling strategies, not '{self.sampling_strategy}'.")

        save_synthetic_data(cfg, df, synthetic_data)
        return synthetic_data
