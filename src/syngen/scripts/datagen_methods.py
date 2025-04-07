from sklearn.utils import resample
from imblearn.over_sampling import RandomOverSampler, SMOTE
import pandas as pd
import os
import time
import logging
from omegaconf import DictConfig as Config
from collections import Counter
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer, CopulaGANSynthesizer
from sdv.sampling import Condition
from sdv.metadata import SingleTableMetadata
# from copy import deepcopy
# import torch
# from src.syngen.baselines.tabddpm.train import train as train_tabddpm
# from src.syngen.baselines.tabddpm.sample import sample as sample_tabddpm
from src.syngen.baselines.tabdiff import src  # load_config
import torch
# from src.syngen.baselines.ctabgan.model import CTABGANSynthesizer
# from src.syngen.baselines.ctabgan.util import DataPrep


_log = logging.getLogger(__name__)


class RandomOverSampling:

    def __init__(self, sampling_strategy='minority', random_state=None):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=random_state)


    def generate(self, cfg:Config, df):
        X = df.drop(columns=[cfg.dataset.target_column])
        y = df[cfg.dataset.target_column]
        _log.info(Counter(y))
        X_resampled, y_resampled = self.sampler.fit_resample(X, y)
        _log.info(Counter(y_resampled))
        synthetic_data = pd.concat([X_resampled, y_resampled], axis=1)
        return synthetic_data
    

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

    def __init__(self, epochs, batch_size, sampling_strategy, pac=1, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.pac = pac
        self.verbose = verbose
        self.model = None
        self.losses = []


    def fit(self, X):
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(X)
        self.model = CTGANSynthesizer(metadata, epochs=self.epochs, batch_size=self.batch_size, pac=self.pac, verbose=self.verbose)
        self.model.fit(X)


    def generate_minority(self, cfg:Config, df):
        """
        Generate synthetic samples for just the minority class.
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.datagen_method.params.sampling_strategy}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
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


    def generate_not_majority(self, cfg:Config, df):
        """
        Generate synthetic samples for all classes except the majority class, to balance the dataset.
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = CTGANSynthesizer.load(model_path)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        max_class = class_counts.idxmax()
        max_count = class_counts[max_class]

        balanced_samples = []

        for cls in class_counts.index:
            if cls == max_class:
                continue

            n_to_generate = max_count - class_counts[cls]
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


    def generate_all(self, cfg:Config, df):
        """
        Generate a fully synthetic dataset (no original samples included).
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = CTGANSynthesizer.load(model_path)
        n_samples = len(df)

        try:
            synthetic_data = self.model.sample(n_samples)
            # synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
            # _log.info(f"Fully synthetic data saved to: {synthetic_data_path}")

            print("Original distribution:")
            print(df[cfg.dataset.target_column].value_counts(normalize=True))

            print("Synthetic distribution:")
            print(synthetic_data[cfg.dataset.target_column].value_counts(normalize=True))
            return synthetic_data
        except Exception as e:
            _log.warning(f"Full dataset generation failed: {e}")
            return None


    def generate(self, cfg:Config, df):
        if self.sampling_strategy == "minority":
            return self.generate_minority(cfg, df)
        elif self.sampling_strategy == "not_majority":
            return self.generate_not_majority(cfg, df)
        elif self.sampling_strategy == "all":
            return self.generate_all(cfg, df)
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")


# class CTABGANGenerator:

#     def __init__(self,
#                  df,
#                 #  test_ratio = 0.20,
#                  categorical_columns = [],
#                  log_columns = [],
#                  mixed_columns= {},
#                  general_columns = [],
#                  non_categorical_columns = [],
#                  integer_columns = [],
#                  problem_type= {},
#                  class_dim=(256, 256, 256, 256),
#                  random_dim=100,
#                  num_channels=64,
#                  l2scale=1e-5,
#                  batch_size=500,
#                  epochs=150,
#                  lr=2e-4
#                  ):
              
#         self.model = CTABGANSynthesizer(
#                 class_dim=class_dim,
#                 random_dim=random_dim,
#                 num_channels=num_channels,
#                 l2scale=l2scale,
#                 lr=lr,
#                 batch_size=batch_size,
#                 epochs=epochs,
#         )
#         self.raw_df = df
#         # self.test_ratio = test_ratio
#         self.categorical_columns = categorical_columns
#         self.log_columns = log_columns
#         self.mixed_columns = mixed_columns
#         self.general_columns = general_columns
#         self.non_categorical_columns = non_categorical_columns
#         self.integer_columns = integer_columns
#         self.problem_type = problem_type
                
#     def fit(self, X: pd.DataFrame):
        
#         start_time = time.time()
#         # self.data_prep = DataPrep(self.raw_df,self.categorical_columns,self.log_columns,self.mixed_columns,self.general_columns,self.non_categorical_columns,self.integer_columns,self.problem_type,self.test_ratio)
#         self.model.fit(train_data=X)  #, categorical = self.data_prep.column_types["categorical"], mixed = self.data_prep.column_types["mixed"],
#         # general = self.data_prep.column_types["general"], non_categorical = self.data_prep.column_types["non_categorical"], type=self.problem_type)
#         end_time = time.time()
#         print('Finished training in',end_time-start_time," seconds.")


#     def generate_samples(self, cfg:Config, df, num_samples):
        
#         sample = self.model.sample(num_samples) 
#         sample_df = self.data_prep.inverse_prep(sample)
        
#         return sample_df


class CopulaGANGenerator:

    def __init__(self, epochs, batch_size, sampling_strategy, pac=1, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.pac = pac
        self.verbose = verbose
        self.model = None
        self.losses = []


    def fit(self, X):
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(X)
        self.model = CopulaGANSynthesizer(metadata, epochs=self.epochs, batch_size=self.batch_size, pac=self.pac, verbose=self.verbose)
        self.model.fit(X)


    def generate_minority(self, cfg:Config, df):
        """
        Generate synthetic samples for just the minority class.
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = CopulaGANSynthesizer.load(model_path)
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


    def generate_not_majority(self, cfg:Config, df):
        """
        Generate synthetic samples for all classes except the majority class, to balance the dataset.
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = CopulaGANSynthesizer.load(model_path)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        max_class = class_counts.idxmax()
        max_count = class_counts[max_class]

        balanced_samples = []

        for cls in class_counts.index:
            if cls == max_class:
                continue

            n_to_generate = max_count - class_counts[cls]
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


    def generate_all(self, cfg: Config, df):
        """
        Generate a fully synthetic dataset (no original samples included).
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = CopulaGANSynthesizer.load(model_path)
        n_samples = len(df)

        try:
            synthetic_data = self.model.sample(n_samples)
            synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
            _log.info(f"Fully synthetic data saved to: {synthetic_data_path}")
            return synthetic_data
        except Exception as e:
            _log.warning(f"Full dataset generation failed: {e}")
            return None


    def generate(self, cfg:Config, df):
        if self.sampling_strategy == "minority":
            return self.generate_minority(cfg, df)
        elif self.sampling_strategy == "not_majority":
            return self.generate_not_majority(cfg, df)
        elif self.sampling_strategy == "all":
            return self.generate_all(cfg, df)
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")


class TVAEGenerator:

    def __init__(self, epochs, batch_size, sampling_strategy, verbose=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.sampling_strategy = sampling_strategy
        self.verbose = verbose
        self.model = None


    def fit(self, X):
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(X)
        self.model = TVAESynthesizer(metadata, epochs=self.epochs, batch_size=self.batch_size, verbose=self.verbose)
        self.model.fit(X)


    def generate_minority(self, cfg:Config, df):
        """
        Generate synthetic samples for just the minority class.
        """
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


    def generate_not_majority(self, cfg: Config, df):
        """
        Generate synthetic samples for all classes except the majority class, to balance the dataset.
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = TVAESynthesizer.load(model_path)
        target_col = cfg.dataset.target_column
        class_counts = df[target_col].value_counts()
        max_class = class_counts.idxmax()
        max_count = class_counts[max_class]

        balanced_samples = []

        for cls in class_counts.index:
            if cls == max_class:
                continue

            n_to_generate = max_count - class_counts[cls]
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


    def generate_all(self, cfg: Config, df):
        """
        Generate a fully synthetic dataset (no original samples included).
        """
        model_path = os.path.join(cfg.paths.datagen_methods_dir, f"{cfg.datagen_method.name}/{cfg.dataset.name}", cfg.datagen_method.model_filename)
        self.model = TVAESynthesizer.load(model_path)
        n_samples = len(df)

        try:
            synthetic_data = self.model.sample(n_samples)
            synthetic_data_path = os.path.join(cfg.paths.synth_data_dir, f"{cfg.datagen_method.name}/")
            _log.info(f"Fully synthetic data saved to: {synthetic_data_path}")
            return synthetic_data
        except Exception as e:
            _log.warning(f"Full dataset generation failed: {e}")
            return None


    def generate(self, cfg:Config, df):
        if self.sampling_strategy == "minority":
            return self.generate_minority(cfg, df)
        elif self.sampling_strategy == "not_majority":
            return self.generate_not_majority(cfg, df)
        elif self.sampling_strategy == "all":
            return self.generate_all(cfg, df)
        else:
            raise ValueError(f"Unknown sampling strategy: {self.sampling_strategy}")


# class TabDDPMGenerator:

#     def __init__(self, dataname="churn_modelling", gpu=0, epochs=1000, config_path=None, verbose=True):
#         self.verbose = verbose
#         self.device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
#         self.dataname = dataname
#         self.epochs = epochs
#         self.config_path = f"src/syngen/baselines/tabddpm/configs/tabddpm.toml"
#         self.model_save_path = f"/misc/data29-bs/syngen01/datagen_methods/tabddpm/churn_modelling/"
#         self.sample_save_path= f"/misc/data29-bs/syngen01/synthetic_data/tabddpm/"
#         os.makedirs(self.model_save_path, exist_ok=True)
#         self.model = None
#         self.trainer = None


#     def fit(self, X: pd.DataFrame):

#         config_path = f"src/syngen/baselines/tabddpm/configs/tabddpm.toml"
#         model_save_path = f"/misc/data29-bs/syngen01/datagen_methods/tabddpm/churn_modelling/"
#         real_data_path = f"/misc/data29-bs/syngen01/03_processed/train_churn_modelling.csv"

#         raw_config = src.load_config(self.config_path)

#         # with open(config_path, "r") as f:
#         #     raw_config = yaml.safe_load(f)

#         self.trainer = train_tabddpm(
#             model_save_path=self.model_save_path,
#             df=X,
#             task_type=raw_config['task_type'],
#             model_type=raw_config['model_type'],
#             model_params=raw_config['model_params'],
#             T_dict=raw_config['train']['T'],
#             steps=raw_config['train']['main']['steps'],
#             device=torch.device(f"cuda:{self.config.gpu}" if torch.cuda.is_available() else "cpu")
#         )

#     def generate(self, cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
#         dataname = cfg.dataset.name
#         # config_path = f"conf/datagen_methods/tabddpm.toml"
#         # model_save_path = f"ckpt/{dataname}"
#         # real_data_path = f"data/{dataname}"
#         # sample_save_path = f"synthetic/{dataname}"

#         raw_config = src.load_config(self.config_path)

#         # device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
#         device = torch.device(f"cuda:{self.config.gpu}" if torch.cuda.is_available() else "cpu")

#         target_col = raw_config['sample'].get('condition_column', 'target')
#         class_counts = df[target_col].value_counts()
#         minority_class = class_counts.idxmin()
#         minority_count = class_counts.min()
#         majority_count = class_counts.max()

#         print(f"[TabDDPM] Minority class is '{minority_class}' with {minority_count} samples.")
#         num_to_generate = majority_count - minority_count
#         print(f"[TabDDPM] Generating {num_to_generate} synthetic samples for class '{minority_class}'.")


#         synthetic_df = sample_tabddpm(
#             num_samples=raw_config['sample']['num_samples'],
#             batch_size=raw_config['sample']['batch_size'],
#             disbalance=raw_config['sample'].get('disbalance', None),
#             condition_column=target_col,
#             condition_value=minority_class,
#             **raw_config['diffusion_params'],
#             model_save_path=self.model_save_path,
#             sample_save_path=self.sample_save_path,
#             df=df,
#             task_type=raw_config['task_type'],
#             model_type=raw_config['model_type'],
#             model_params=raw_config['model_params'],
#             T_dict=raw_config['train']['T'],
#             device=device,
#             ddim=cfg.datagen_method.params.get("ddim", False),
#             steps=cfg.datagen_method.params.get("sample_steps", 100),
#             save_path=None,
#             is_y_cond = raw_config["model_params"].get("is_y_cond", False)
#         )
        
#         print(f"[TabDDPM] Concatenating real and synthetic data...")
#         augmented_df = pd.concat([df, synthetic_df], ignore_index=True)

#         return augmented_df
#         # return pd.read_csv(f"{self.sample_save_path}synthetic_churn_modelling.csv")

#     def save(self, save_path):
#         dataname = self.dataname
#         # model_path = f"ckpt/{dataname}/model.pt"
#         os.makedirs(os.path.dirname(save_path), exist_ok=True)
#         torch.save(torch.load(f"{self.model_save_path}/model.pt"), save_path)
#         _log.info(f"TabDDPM model saved to {save_path}")


# class TabDDPMGenerator:
#     def __init__(self, 
#                 num_noise_steps: int = 50,
#                 beta_start: float = 1e-4,
#                 beta_end: float = 0.02,
#                 lr: float = 0.001,
#                 ratio_nan: float = 0.1,
#                 dim_embedding: int = 128,
#                 num_blocks: int = 1,
#                 p_dropout: float = 0.0,
#                 num_sampling: int = 1,
#                 is_clip: bool = True,
#                 random_state: int = 42):
        
#         self.params = dict(
#             num_noise_steps=num_noise_steps,
#             beta_start=beta_start,
#             beta_end=beta_end,
#             lr=lr,
#             ratio_nan=ratio_nan,
#             dim_embedding=dim_embedding,
#             num_blocks=num_blocks,
#             p_dropout=p_dropout,
#             num_sampling=num_sampling,
#             is_clip=is_clip,
#             random_state=random_state,
#         )
#         self.model = None
#         # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


#     def fit(self, df):
#         _log.info("Fitting TabDDPM model (local qolmat version)...")
#         self.model = TabDDPM(**self.params) 
#         self.model.fit(df)
#         _log.info("TabDDPM training complete.")


#     def sample(self, n_samples: int, conditions: Dict[str, Any]) -> pd.DataFrame:
#         rows = []
#         for _ in range(n_samples):
#             row = {}
#             for col in self.model.columns:
#                 row[col] = conditions.get(col, np.nan)  # fill known, rest as NaN
#             rows.append(row)
    
#         # Create DataFrame
#         sample_df = pd.DataFrame(rows)

#         # Impute the missing values
#         imputed_df = self.model.predict(sample_df)
#         return imputed_df


#     def generate(self, cfg:Config, df):
#         target_col = cfg.dataset.target_column
#         class_counts = df[target_col].value_counts()
#         max_count = class_counts.max()

#         balanced_samples = []

#         for cls in class_counts.index:
#             n_to_generate = max_count - class_counts[cls]
#             if n_to_generate > 0:
#                 try:
#                     samples = self.sample(n_to_generate, conditions={target_col: cls})
#                     balanced_samples.append(samples)
#                 except Exception as e:
#                     _log.warning(f"Conditional generation for class {cls} failed: {e}")

#         if balanced_samples:
#             balanced_df = pd.concat(balanced_samples, axis=0).reset_index(drop=True)
#             synthetic_data = pd.concat([df, balanced_df], axis=0).reset_index(drop=True)
#             return synthetic_data

#         return None

    
#     def save(self, save_path):
#         os.makedirs(os.path.dirname(save_path), exist_ok=True)

#         state = {
#             "model_state_dict": self.model._eps_model.state_dict(),
#             "config": {
#                 "num_noise_steps": self.model.num_noise_steps,
#                 "beta_start": self.model.beta_start,
#                 "beta_end": self.model.beta_end,
#                 "num_sampling": self.model.num_sampling,
#                 "ratio_nan": self.model.ratio_nan,
#                 "lr": self.model.lr,
#                 "num_blocks": self.model.num_blocks,
#                 "dim_embedding": self.model.dim_embedding
#             }
#         }

#         torch.save(state, save_path)
#         _log.info(f"TabDDPM model saved to {save_path}")


# class TabDiffGenerator:
#     def __init__(self, epochs=10000, batch_size=512, gpu=0, config_path="tabdiff_configs.toml"):
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
#         self.config_path = config_path
#         self.model = None
#         self.diffusion = None
#         self.trainer = None
#         self.exp_name = "tabdiff_run"
#         self.result_path = None

#     def fit(self, df):
#         os.makedirs("data/tabdiff", exist_ok=True)
#         df.to_csv("data/tabdiff/train.csv", index=False)

#         info = {
#             "target_col": "label",
#             "task_type": "classification",
#             "num_classes": len(df['label'].unique()),
#             "numerical_cols": [col for col in df.columns if df[col].dtype in ['int64', 'float64'] and col != "label"],
#             "categorical_cols": [col for col in df.columns if df[col].dtype == 'object']
#         }
#         with open("data/tabdiff/info.json", "w") as f:
#             json.dump(info, f, indent=4)

#         raw_config = src.load_config(self.config_path)
#         raw_config['train']['main']['batch_size'] = self.batch_size
#         raw_config['train']['main']['steps'] = self.epochs
#         raw_config['model_save_path'] = "tabdiff_ckpt/"
#         raw_config['result_save_path'] = "tabdiff_results/"
#         os.makedirs(raw_config['model_save_path'], exist_ok=True)
#         os.makedirs(raw_config['result_save_path'], exist_ok=True)

#         train_data = TabDiffDataset("tabdiff", "data/tabdiff", info, isTrain=True,
#                                     y_only=False,
#                                     dequant_dist=raw_config['data']['dequant_dist'],
#                                     int_dequant_factor=raw_config['data']['int_dequant_factor'])
#         val_data = TabDiffDataset("tabdiff", "data/tabdiff", info, isTrain=False,
#                                   y_only=False,
#                                   dequant_dist=raw_config['data']['dequant_dist'],
#                                   int_dequant_factor=raw_config['data']['int_dequant_factor'])

#         train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, num_workers=4)

#         d_numerical, categories = train_data.d_numerical, train_data.categories
#         raw_config['unimodmlp_params']['d_numerical'] = d_numerical
#         raw_config['unimodmlp_params']['categories'] = (categories + 1).tolist()

#         backbone = UniModMLP(**raw_config['unimodmlp_params'])
#         self.model = Model(backbone, **raw_config['diffusion_params']['edm_params']).to(self.device)

#         self.diffusion = UnifiedCtimeDiffusion(
#             num_classes=categories,
#             num_numerical_features=d_numerical,
#             denoise_fn=self.model,
#             y_only_model=None,
#             **raw_config['diffusion_params'],
#             device=self.device,
#         )
#         self.diffusion.to(self.device)
#         self.diffusion.train()

#         real_data_path = "data/tabdiff/train.csv"
#         test_data_path = "data/tabdiff/train.csv"
#         metrics = TabMetrics(real_data_path, test_data_path, None, info, self.device, metric_list=["density"])

#         class DummyLogger:
#             def log(self, x): pass
#             def define_metric(self, *args, **kwargs): pass

#         self.trainer = Trainer(
#             self.diffusion,
#             train_loader,
#             train_data,
#             val_data,
#             metrics,
#             DummyLogger(),
#             **raw_config['train']['main'],
#             sample_batch_size=raw_config['sample']['batch_size'],
#             model_save_path=raw_config['model_save_path'],
#             result_save_path=raw_config['result_save_path'],
#             device=self.device,
#         )
#         self.trainer.run_loop()

#         # Save path to the best model
#         ema_models = sorted([f for f in os.listdir("tabdiff_ckpt/") if f.startswith("best_ema_model")])
#         if not ema_models:
#             raise FileNotFoundError("No checkpoint found after training.")
#         self.model_path = os.path.join("tabdiff_ckpt/", ema_models[0])
#         self.result_path = os.path.join("tabdiff_results/", "val/ema/samples.csv")

#     def generate(self, cfg, df):
#         if self.result_path is None:
#             raise RuntimeError("Model not trained or results not found.")
#         return pd.read_csv(self.result_path)
    

# class TabDiffGenerator:
#     def __init__(self, dataname, exp_name="tabdiff_exp", gpu=0, verbose=True):
#         self.dataname = dataname
#         self.exp_name = exp_name
#         self.gpu = gpu
#         self.verbose = verbose
#         self.script_path = "src/syngen/models/tabdiff/main.py"
#         self.model = None

#     def fit(self, X):
#         data_dir = f"/misc/data29-bs/syngen01/03_processed"
#         os.makedirs(data_dir, exist_ok=True)
#         X.to_csv(os.path.join(data_dir, "train_churn_modelling.csv"), index=False)

#         info_json = {
#             "target_col": "Exited",
#             "task_type": "classification",
#             "num_classes": len(X['Exited'].unique()),
#             "numerical_cols": [col for col in X.columns if X[col].dtype in ['int64', 'float64'] and col != "label"],
#             "categorical_cols": [col for col in X.columns if X[col].dtype == 'object']
#         }

#         with open(os.path.join(data_dir, "info.json"), "w") as f:
#             json.dump(info_json, f, indent=4)

#         command = [
#             "python", "-m", "src.syngen.models.tabdiff.main",
#             "--dataname", self.dataname,
#             "--gpu", str(self.gpu),
#             "--mode", "train",
#             "--exp_name", self.exp_name
#         ]
#         try:
#             print("Launching subprocess...")
#             result = subprocess.run(command, capture_output=True, text=True)
#             print("Subprocess stdout:\n", result.stdout)
#             print("Subprocess stderr:\n", result.stderr)
#             print("Subprocess return code:", result.returncode)
#         except subprocess.CalledProcessError as e:
#             print(f"Subprocess failed: {e.stderr}")
#             raise

#         ckpt_glob = glob.glob("/misc/data29-bs/syngen01/datagen_methods/tabdiff/best_ema_model_*.pt")
#         if not ckpt_glob:
#             raise FileNotFoundError("No trained model checkpoint found after training.")
#         self.model = ckpt_glob[0]

#     def generate(self, cfg, df):
#         if not self.model:
#             raise RuntimeError("Model not trained. Call `fit()` before `generate()`.")

#         command = [
#             "python", self.script_path,
#             "--dataname", self.dataname,
#             "--gpu", str(self.gpu),
#             "--mode", "test",
#             "--exp_name", self.exp_name,
#             "--ckpt_path", self.model
#         ]
#         subprocess.run(command, check=True)

#         synthetic_path = f"results/{self.dataname}/{self.exp_name}/val/ema/samples.csv"
#         synthetic_data = pd.read_csv(synthetic_path)
#         return synthetic_data
