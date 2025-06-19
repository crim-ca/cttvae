import torch
import numpy as np
import pandas as pd
import os
import json
import time

from src.syngen.baselines.tabddpm.models.gaussian_multinomial_distribution import GaussianMultinomialDiffusion
from src.syngen.baselines.tabddpm.models.modules import MLPDiffusion

from src.syngen.baselines.tabddpm.src.data import *
from src.syngen.baselines.tabddpm.utils_train import make_dataset

# @torch.no_grad()
# def split_num_cat_target(syn_data, info, num_inverse, cat_inverse):
#     task_type = info['task_type']

#     num_col_idx = info['num_col_idx']
#     cat_col_idx = info['cat_col_idx']
#     target_col_idx = info['target_col_idx']

#     n_num_feat = len(num_col_idx)
#     n_cat_feat = len(cat_col_idx)

#     if task_type == 'regression':
#         n_num_feat += len(target_col_idx)
#     else:
#         n_cat_feat += len(target_col_idx)

#     syn_num = syn_data[:, :n_num_feat]
#     syn_cat = syn_data[:, n_num_feat:]

#     # syn_num = num_inverse(syn_num).astype(np.float32)
#     # Only pass the first N numerical features to the inverse transformer
#     n_num = len(info['num_col_idx'])
#     syn_num = num_inverse(syn_num[:, :n_num]).astype(np.float32)
#     syn_cat = cat_inverse(syn_cat)


#     if info['task_type'] == 'regression':
#         syn_target = syn_num[:, :len(target_col_idx)]
#         syn_num = syn_num[:, len(target_col_idx):]
    
#     else:
#         print(syn_cat.shape)
#         syn_target = syn_cat[:, :len(target_col_idx)]
#         syn_cat = syn_cat[:, len(target_col_idx):]

#     return syn_num, syn_cat, syn_target

@torch.no_grad()
def split_num_cat_target(syn_data, info, num_inverse, cat_inverse):
    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']
    task_type = info.get("task_type", "binclass")

    print("[DEBUG] num_col_idx:", num_col_idx)
    print("[DEBUG] cat_col_idx:", cat_col_idx)
    print("[DEBUG] target_col_idx:", target_col_idx)

    n_num = len(num_col_idx)
    n_cat = len(cat_col_idx)
    n_target = len(target_col_idx)

    if task_type == 'regression':
        n_total_num = n_target + n_num
        syn_num = syn_data[:, :n_total_num]
        syn_cat = syn_data[:, n_total_num:]

        print(f"[DEBUG] syn_num.shape (with target): {syn_num.shape}, expected: {n_total_num}")
        print(f"[DEBUG] syn_cat.shape: {syn_cat.shape}, expected: {n_cat}")

        syn_num = num_inverse(syn_num).astype(np.float32)
        syn_target = syn_num[:, :n_target]
        syn_num = syn_num[:, n_target:]

    else:
        syn_num = syn_data[:, :n_num]
        syn_cat_raw = syn_data[:, n_num:]

        print(f"[DEBUG] syn_num.shape: {syn_num.shape}, expected: {n_num}")
        print(f"[DEBUG] syn_cat_raw.shape: {syn_cat_raw.shape}, expected: {n_cat + n_target}")

        syn_num = num_inverse(syn_num).astype(np.float32)

        try:
            full_cat = cat_inverse(syn_cat_raw)
            full_cat = np.array(full_cat)

            if full_cat.shape[1] < max(cat_col_idx + target_col_idx) + 1:
                raise ValueError("Inverse transform did not return expected number of columns.")
        except Exception as e:
            print(f"[WARNING] cat_inverse failed or returned bad shape: {e}")
            print("[INFO] Falling back to manual argmax decoding...")

            syn_cat_raw_np = syn_cat_raw.cpu().numpy() if hasattr(syn_cat_raw, "cpu") else syn_cat_raw
            one_hot_blocks = []
            start = 0
            for k in info['category_sizes']:
                end = start + k
                block = np.argmax(syn_cat_raw_np[:, start:end], axis=1).reshape(-1, 1)
                one_hot_blocks.append(block)
                start = end
            full_cat = np.concatenate(one_hot_blocks, axis=1)

        print("[DEBUG] full_cat.shape:", full_cat.shape)
        print("[DEBUG] full_cat sample row:", full_cat[0])

        syn_target = full_cat[:, target_col_idx].reshape(-1, len(target_col_idx))
        syn_cat = full_cat[:, cat_col_idx].reshape(-1, len(cat_col_idx))

    return syn_num, syn_cat, syn_target





def recover_data(syn_num, syn_cat, syn_target, info):

    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']


    idx_mapping = info['idx_mapping']
    idx_mapping = {int(key): value for key, value in idx_mapping.items()}

    syn_df = pd.DataFrame()

    if info['task_type'] == 'regression':
        for i in range(len(num_col_idx) + len(cat_col_idx) + len(target_col_idx)):
            if i in set(num_col_idx):
                syn_df[i] = syn_num[:, idx_mapping[i]] 
            elif i in set(cat_col_idx):
                syn_df[i] = syn_cat[:, idx_mapping[i] - len(num_col_idx)]
            else:
                syn_df[i] = syn_target[:, idx_mapping[i] - len(num_col_idx) - len(cat_col_idx)]


    else:
        for i in range(len(num_col_idx) + len(cat_col_idx) + len(target_col_idx)):
            if i in set(num_col_idx):
                syn_df[i] = syn_num[:, idx_mapping[i]]
            elif i in set(cat_col_idx):
                syn_df[i] = syn_cat[:, idx_mapping[i] - len(num_col_idx)]
            else:
                syn_df[i] = syn_target[:, idx_mapping[i] - len(num_col_idx) - len(cat_col_idx)]

    return syn_df

def get_model(
    model_name,
    model_params,
    n_num_features,
    category_sizes
): 
    print(model_name)
    if model_name == 'mlp':
        model = MLPDiffusion(**model_params)
    else:
        raise "Unknown model!"
    return model

def to_good_ohe(ohe, X):
    indices = np.cumsum([0] + ohe._n_features_outs)
    Xres = []
    for i in range(1, len(indices)):
        x_ = np.max(X[:, indices[i - 1]:indices[i]], axis=1)
        t = X[:, indices[i - 1]:indices[i]] - x_.reshape(-1, 1)
        Xres.append(np.where(t >= 0, 1, 0))
    return np.hstack(Xres)

def sample(
    model_save_path,
    sample_save_path,
    real_data_path,
    batch_size = 2000,
    num_samples = 0,
    task_type = 'binclass',
    model_type = 'mlp',
    model_params = None,
    num_timesteps = 1000,
    gaussian_loss_type = 'mse',
    scheduler = 'cosine',
    T_dict = None,
    # num_numerical_features = 0,
    disbalance = None,
    device = torch.device('cuda:0'),
    change_val = False,
    ddim = False,
    steps = 1000,
    save_path = None,
    target_column = None,
    categorical_columns = None,
    column_names=None
):
    # Load training-time metadata
    info_path = os.path.join(model_save_path, "info.json")
    with open(info_path, "r") as f:
        metadata = json.load(f)

    # category_sizes = metadata["category_sizes"]
    # num_numerical_features = metadata["num_numerical_features"]
    # output_dim = sum(category_sizes) + num_numerical_features
    # print(f"[DEBUG] Loaded output_dim: {output_dim}, category sizes: {category_sizes}, num_num: {num_numerical_features}")

    # Ensure model params match training time
    model_params["d_in"] = metadata["d_in"]
    print(f"[DEBUG] Loaded model_params d_in: {model_params['d_in']}")

    T = Transformations(**T_dict)
    print("[DEBUG] categorical_columns:", categorical_columns)
    print("[DEBUG] target_column:", target_column)
    D = make_dataset(
        real_data_path,
        T,
        task_type = task_type,
        change_val = False,
        categorical_columns=categorical_columns,
        target_column=target_column
    )
    print("[DEBUG] Category sizes:", D.get_category_sizes('train'))

    # K = np.array(D.get_category_sizes('train'))
    # if len(K) == 0 or T_dict['cat_encoding'] == 'one-hot':
    #     K = np.array([0])
    K = np.array(metadata["category_sizes"])
    num_numerical_features_ = metadata["num_numerical_features"]

    d_in = model_params["d_in"]

    # Get expected numerical and categorical input sizes from info.json
    num_numerical_features_ = metadata["num_numerical_features"]
    category_sizes_ = metadata["category_sizes"]

    print(f"[DEBUG] For sampling, using d_in = {d_in}, num_numerical = {num_numerical_features_}, cat_sizes = {category_sizes_}")

    model = get_model(
        model_type,
        model_params,
        num_numerical_features_,
        category_sizes=D.get_category_sizes('train')
    )
   
    model_path =f'{model_save_path}/model.pt'

    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )

    if not os.path.exists(sample_save_path):
        os.makedirs(sample_save_path)

    diffusion = GaussianMultinomialDiffusion(
        K,
        num_numerical_features=num_numerical_features_,
        denoise_fn=model, num_timesteps=num_timesteps, 
        gaussian_loss_type=gaussian_loss_type, scheduler=scheduler, device=device
    )

    diffusion.to(device)
    diffusion.eval()

    start_time = time.time()
    if not ddim:
        x_gen = diffusion.sample_all(num_samples, batch_size, ddim=False)
    else:
        x_gen = diffusion.sample_all(num_samples, batch_size, ddim=True, steps = steps)
    

    print('Shape', x_gen.shape)

    syn_data = x_gen
    num_inverse = D.num_transform.inverse_transform
    cat_inverse = D.cat_transform.inverse_transform
    
    # info_path = f'{real_data_path}/info.json'

    # with open(info_path, 'r') as f:
    #     info = json.load(f)
    info = {
        "categorical_columns": categorical_columns or [],
        "target_column": target_column,
        "column_names": column_names,
        "idx_name_mapping": {i: name for i, name in enumerate(column_names)} if column_names else {}
    }
        # Infer full column index lists
    num_col_idx = list(range(D.X_num['train'].shape[1])) if D.X_num else []
    cat_col_idx = list(range(len(num_col_idx), len(num_col_idx) + D.X_cat['train'].shape[1])) if D.X_cat else []
    target_col_idx = [len(num_col_idx) + len(cat_col_idx)]

    idx_mapping = {
        i: i for i in range(len(num_col_idx) + len(cat_col_idx) + len(target_col_idx))
    }

    info.update({
        "task_type": task_type,
        "num_col_idx": num_col_idx,
        "cat_col_idx": cat_col_idx,
        "target_col_idx": target_col_idx,
        "idx_mapping": idx_mapping,
        "category_sizes": metadata["category_sizes"]
    })

    syn_num, syn_cat, syn_target = split_num_cat_target(syn_data, info, num_inverse, cat_inverse) 
    syn_df = recover_data(syn_num, syn_cat, syn_target, info)

    idx_name_mapping = info['idx_name_mapping']
    idx_name_mapping = {int(key): value for key, value in idx_name_mapping.items()}

    syn_df.rename(columns = idx_name_mapping, inplace=True)
    end_time = time.time()

    print('Sampling time:', end_time - start_time)

    syn_df.to_csv(save_path, index = False)