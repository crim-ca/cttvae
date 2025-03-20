from sklearn.utils import resample
from imblearn.over_sampling import RandomOverSampler, SMOTE
# from sdv import CTGAN, TVAE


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

    def generate(self, X, y):
        X_resampled, y_resampled = self.sampler.fit_resample(X, y)
        return X_resampled, y_resampled


# class CTGANGenerator:
#     def __init__(self, epochs=300, batch_size=500):
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.model = None

#     def fit(self, X):
#         self.model = CTGAN(epochs=self.epochs, batch_size=self.batch_size)
#         self.model.fit(X)

#     def generate(self, num_samples):
#         return self.model.sample(num_samples) if self.model else None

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
