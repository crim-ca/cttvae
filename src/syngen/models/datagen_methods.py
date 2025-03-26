from sklearn.utils import resample
from imblearn.over_sampling import RandomOverSampler, SMOTE
from ctgan import CTGAN
import pandas as pd
import os
import logging
from omegaconf import DictConfig as Config
from collections import Counter
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sdv.sampling import Condition
from sdv.metadata import SingleTableMetadata


_log = logging.getLogger(__name__)


class RandomOverSampling:
    def __init__(self, sampling_strategy='minority', random_state=None):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)

    def generate(self, X, y):
        X_resampled, y_resampled = self.sampler.fit_resample(X, y)
        return X_resampled, y_resampled


class Smote:
    def __init__(self, sampling_strategy='minority', random_state=None):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)

    def generate(self, cfg:Config, df):
        X = df.drop(columns=[cfg.dataset.target_column])
        y = df[cfg.dataset.target_column]
        _log.info(Counter(y))
        X_resampled, y_resampled = self.sampler.fit_resample(X, y)
        _log.info(Counter(y_resampled))
        synthetic_data = pd.concat([X_resampled, y_resampled], axis=1)
        return synthetic_data


class CTGANGenerator:
    def __init__(self, epochs, batch_size, pac=1, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.pac = pac
        self.verbose = verbose
        self.model = None
        self.losses = []

    def fit(self, X):
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(X)
        self.model = CTGANSynthesizer(metadata, epochs=self.epochs, batch_size=self.batch_size, pac=self.pac, verbose=self.verbose)
        self.model.fit(X)

    def generate(self, cfg, df):
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = CTGANSynthesizer.load(model_path)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        # max_class = class_counts.idxmax()
        max_count = class_counts.max()

        balanced_samples = []

        for cls in class_counts.index:
            n_to_generate = max_count - class_counts[cls]
            print(n_to_generate)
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

        print(balanced_samples)
        if balanced_samples:
            balanced_df = pd.concat(balanced_samples, axis=0).reset_index(drop=True)
            synthetic_data = pd.concat([df, balanced_df], axis=0).reset_index(drop=True)
            synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
            _log.info(f"Balanced synthetic data saved to: {synthetic_data_path}")
            return synthetic_data
        
        return None


class TVAEGenerator:
    def __init__(self, epochs, batch_size, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.model = None

    def fit(self, X):
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(X)
        self.model = TVAESynthesizer(metadata, epochs=self.epochs, batch_size=self.batch_size, verbose=self.verbose)
        self.model.fit(X)

    def generate(self,cfg:Config, df):
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = TVAESynthesizer.load(model_path)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        # max_class = class_counts.idxmax()
        max_count = class_counts.max()

        balanced_samples = []

        for cls in class_counts.index:
            n_to_generate = max_count - class_counts[cls]
            print(n_to_generate)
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

        print(balanced_samples)
        if balanced_samples:
            balanced_df = pd.concat(balanced_samples, axis=0).reset_index(drop=True)
            synthetic_data = pd.concat([df, balanced_df], axis=0).reset_index(drop=True)
            synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
            _log.info(f"Balanced synthetic data saved to: {synthetic_data_path}")
            return synthetic_data
        
        return None
