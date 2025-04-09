from abc import ABC, abstractmethod
from imblearn.over_sampling import RandomOverSampler, SMOTE
import pandas as pd
import numpy as np
import os
import time
import logging
from omegaconf import DictConfig as Config
from collections import Counter
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer, CopulaGANSynthesizer
from sdv.sampling import Condition
from sdv.metadata import SingleTableMetadata
from sklearn.neighbors import NearestNeighbors


_log = logging.getLogger(__name__)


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

    
    @abstractmethod
    def _generate_fully_synthetic(self, cfg:Config, df):
        pass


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
        if sampling_strategy != "all":
            self.sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)


    def _resample_class(self, X_cls: np.ndarray, n_samples: int) -> np.ndarray:
        idxs = np.random.choice(len(X_cls), size=n_samples, replace=True)
        return X_cls[idxs]

    
    def _generate_fully_synthetic(self, cfg: Config, df: pd.DataFrame):
        target_col = cfg.dataset.target_column
        n_total = len(df)

        proportions = df[target_col].value_counts(normalize=True)
        samples_per_class = {cls: int(n_total * prop) for cls, prop in proportions.items()}
        synthetic_parts = []

        for cls, n_samples in samples_per_class.items():
            class_df = df[df[target_col] == cls].reset_index(drop=True)
            if len(class_df) < 2 or n_samples == 0:
                continue
            samples = self._resample_class(class_df.drop(columns=[target_col]).values, n_samples)
            synth_df = pd.DataFrame(samples, columns=class_df.columns.drop(target_col))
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


    def fit(self, X):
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

