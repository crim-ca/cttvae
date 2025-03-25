from sklearn.utils import resample
from imblearn.over_sampling import RandomOverSampler, SMOTE
from ctgan import CTGAN
import pandas as pd
import os
import logging
from omegaconf import DictConfig as Config
from collections import Counter
from sdv.single_table import CTGANSynthesizer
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
        pass


# class TVAEGenerator:
#     def __init__(self, epochs=300, batch_size=500):
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.model = None

#     def fit(self, X):
#         self.model = TVAE(epochs=self.epochs, batch_size=self.batch_size)
#         self.model.fit(X)

#     def generate(self, num_samples):
#         return self.model.sample(num_samples) if self.model else None
