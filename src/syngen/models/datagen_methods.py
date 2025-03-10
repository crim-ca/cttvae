from sklearn.utils import resample
from imblearn.over_sampling import RandomOverSampler, SMOTE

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

