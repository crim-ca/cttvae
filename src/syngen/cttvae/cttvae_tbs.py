from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn import Linear, Module, Parameter, ReLU, Sequential, functional, TripletMarginLoss
from torch.nn.functional import cross_entropy
from torch.optim import Adam
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torch.autograd import Variable
from src.syngen.cttvae.util import DataTransformer, reparameterize, _loss_function_MMD,z_gen # src.syngen.cttvae.
from src.syngen.cttvae.data_sampler import DataSampler # src.syngen.cttvae.


class Encoder_T(nn.Module):
    def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1):
      super(Encoder_T, self).__init__()
      # Input data to Transformer
      self.linear = nn.Linear(input_dim,embedding_dim)
      # Transformer Encoder
      self.transformerencoder_layer = nn.TransformerEncoderLayer(embedding_dim, nhead, dim_feedforward, dropout)
      self.encoder = nn.TransformerEncoder(self.transformerencoder_layer, num_layers=2)
      # Latent Space Representation
      self.fc_mu = nn.Linear(embedding_dim, latent_dim)
      self.fc_log_var = nn.Linear(embedding_dim, latent_dim)

    def forward(self, x):
      # Encoder
      x = self.linear(x)
      enc_output = self.encoder(x)
      # Latent Space Representation
      mu = self.fc_mu(enc_output)
      logvar = self.fc_log_var(enc_output)
      std = torch.exp(0.5 * logvar)
      return mu, std, logvar, enc_output


class Decoder_T(nn.Module):
    def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1):
      super(Decoder_T, self).__init__()
      # Linear layer for mapping latent space to decoder input size
      # self.latent_to_decoder_input = nn.Linear(latent_dim, embedding_dim)
      self.latent_to_decoder_input = nn.Linear(latent_dim, embedding_dim)
      # Transformer Decoder
      self.transformerdecoder_layer = nn.TransformerDecoderLayer(embedding_dim, nhead, dim_feedforward, dropout)
      self.decoder = nn.TransformerDecoder(self.transformerdecoder_layer, num_layers=2)
      # Transformer Embedding to input
      self.linear = nn.Linear(embedding_dim,input_dim)
      self.sigma = Parameter(torch.ones(input_dim) * 0.1)

    def forward(self, z, enc_output):
      # Encoder
      z_decoder_input = self.latent_to_decoder_input(z)
      # Decoder
      # Note: Pass enc_output (memory) to the decoder
      dec_output = self.decoder(z_decoder_input, enc_output)

      return self.linear(dec_output), self.sigma


class CTTVAE():

    def __init__(
        self,
        l2scale=1e-5,
        batch_size=500,
        epochs=300,
        loss_factor=2,
        latent_dim =32,
        embedding_dim=128,
        nhead=8,
        dim_feedforward=1028,
        dropout=0.1,
        log_frequency=True,
        cuda=True,
        verbose=False,
        device='cuda'
    ):
        self.latent_dim=latent_dim
        self.embedding_dim = embedding_dim
        self.nhead=nhead
        self.dim_feedforward=dim_feedforward
        self.dropout=dropout
        self.log_frequency = log_frequency
        self.l2scale = l2scale
        self.batch_size = batch_size
        self.loss_factor = loss_factor
        self.epochs = epochs
        self.verbose = verbose

        if not cuda or not torch.cuda.is_available():
            device = 'cpu'
        elif isinstance(cuda, str):
            device = cuda
        else:
            device = 'cuda'
        self._device = torch.device(device)

        self.data_sampler = None
        self.loss_values = None
        self.labels = None
        self.class_centroids = None

    
    def save(self, save_path: str):
        """Save the TTVAE model to the given path."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self, save_path)


    def _cond_loss(self, data, c, m):
        """Compute the cross entropy loss on the fixed discrete column."""
        loss = []
        st = 0
        st_c = 0
        for column_info in self.transformer.output_info_list:
            for span_info in column_info:
                if len(column_info) != 1 or span_info.activation_fn != 'softmax':
                    # not discrete column
                    st += span_info.dim
                else:
                    ed = st + span_info.dim
                    ed_c = st_c + span_info.dim
                    # TODO: change loss function to MMD
                    tmp = functional.cross_entropy(
                        data[:, st:ed], torch.argmax(c[:, st_c:ed_c], dim=1), reduction='none'
                    )
                    loss.append(tmp)
                    st = ed
                    st_c = ed_c

        loss = torch.stack(loss, dim=1)  # noqa: PD013

        return (loss * m).sum() / data.size()[0]


    def fit(self, train_data, discrete_columns=(), cond_strategy='all_categories', condition_column=None, save_path=''):
        self.raw_df = train_data.copy()
        self.transformer = DataTransformer()
        self.transformer.fit(train_data, discrete_columns)
        self.train_data = self.transformer.transform(train_data).astype('float32')
        self.labels = train_data[condition_column].values.astype('int64')
        self.data_sampler = DataSampler(
            self.train_data, self.transformer.output_info_list, self.log_frequency,
            discrete_column_names=discrete_columns
        )
        
        data_tensor = torch.from_numpy(self.train_data).to(self._device)
        label_tensor = torch.tensor(self.labels).to(self._device)
        dataset = TensorDataset(data_tensor, label_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        data_dim = self.transformer.output_dimensions
        
        self.encoder = Encoder_T(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)
        self.decoder = Decoder_T(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)

        optimizer = Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), weight_decay=self.l2scale)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20, verbose=True)

        self.encoder.train()
        self.decoder.train()

        triplet_loss_fn = TripletMarginLoss(margin=0.2, p=2)

        best_loss = float('inf')
        patience = 0

        self.loss_values = pd.DataFrame(columns=['Epoch', 'Loss'])

        for epoch in range(self.epochs):
            pbar = tqdm(loader, total=len(loader))
            pbar.set_description(f"Epoch {epoch+1}/{self.epochs}")

            batch_loss = 0.0
            len_input = 0

            for id_, (real_x, batch_labels) in enumerate(pbar):
                optimizer.zero_grad()

                mean, std, logvar, enc_output = self.encoder(real_x)
                z = reparameterize(mean, logvar)

                recon_x, sigmas = self.decoder(z, enc_output)

                # reconstruction + KL + MMD loss
                loss = _loss_function_MMD(recon_x, real_x, sigmas, mean, logvar,
                                          self.transformer.output_info_list, self.loss_factor)

                # Triplet loss on latent space
                anchors, positives, negatives = [], [], []
                valid_triplets = 0
                with torch.no_grad():
                    dists = torch.cdist(mean, mean, p=2)  # pairwise distance matrix

                for i in range(len(batch_labels)):
                    label_i = batch_labels[i].item()
                    anchor = mean[i]
                    pos_idx = (batch_labels == label_i).nonzero(as_tuple=True)[0]
                    neg_idx = (batch_labels != label_i).nonzero(as_tuple=True)[0]

                    pos_sample = pos_idx[pos_idx != i]  # exclude self

                    if len(pos_idx) == 0 or len(neg_idx) == 0:
                        continue

                    # Get distances to anchor
                    dist_to_anchor_pos = dists[i][pos_idx]
                    dist_to_anchor_negative = dists[i][neg_idx]

                    # Pick farthest positive
                    # hardest_pos_idx = pos_idx[torch.argmax(dist_to_anchor_pos)]
                    # Pick semi-hard negative: d(an) > d(ap) but d(an) < d(ap) + margin
                    semi_hard_mask = (dist_to_anchor_negative > dist_to_anchor_pos.min()) & (dist_to_anchor_negative < dist_to_anchor_pos.min() + triplet_loss_fn.margin)
                    semi_hard_candidates = neg_idx[semi_hard_mask]
                    
                    # Select hardest positive
                    pos_j = pos_idx[torch.argmax(dist_to_anchor_pos)]
                    positive = mean[pos_j]

                    # Select semi-hard negative if exists, else fallback to hardest negative
                    if len(semi_hard_candidates) > 0:
                        neg_j = semi_hard_candidates[torch.randint(len(semi_hard_candidates), (1,)).item()]
                        negative = mean[neg_j]
                    else:
                        # fallback: use hardest negative (closest)
                        neg_j = neg_idx[torch.argmin(dist_to_anchor_negative)]
                        negative = mean[neg_j]

                
                    anchors.append(anchor)
                    positives.append(positive)
                    negatives.append(negative)
                    valid_triplets += 1

                if valid_triplets > 0:
                    triplet_loss = triplet_loss_fn(
                        torch.stack(anchors),
                        torch.stack(positives),
                        torch.stack(negatives)
                    )
                    loss += triplet_loss

                batch_loss += loss.item() * len(real_x)
                len_input += len(real_x)

                loss.backward()
                optimizer.step()
                self.decoder.sigma.data.clamp_(0.01, 1.0)

                pbar.set_postfix({"Loss": loss.item()})

            curr_loss = batch_loss / len_input
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
                best_loss = loss.item()
                patience = 0
            else:
                patience += 1
                if patience == 500:
                    print('Early stopping')
                    break

            self.loss_values = pd.concat([self.loss_values,
                                          pd.DataFrame([{'Epoch': epoch + 1, 'Loss': curr_loss}])],
                                         ignore_index=True)
            

    # # @random_state
    # def fit(self, train_data, discrete_columns=(), cond_strategy='all_categories', condition_column=None, save_path=''):
    #     self.raw_df = train_data.copy()
    #     self.transformer = DataTransformer()
    #     self.transformer.fit(train_data, discrete_columns)
    #     self.train_data = self.transformer.transform(train_data).astype('float32')
    #     self.data_sampler = DataSampler(
    #         self.train_data, self.transformer.output_info_list, self.log_frequency,discrete_column_names=discrete_columns
    #     )
    #     dataset = TensorDataset(torch.from_numpy(self.train_data).to(self._device))
    #     loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

    #     data_dim = self.transformer.output_dimensions
    #     cond_dim = self.data_sampler.dim_cond_vec()
    #     input_dim_enc = data_dim + (cond_dim if cond_strategy != 'none' else 0) # [x | condvec]
    #     input_dim_dec = self.latent_dim + (cond_dim if cond_strategy != 'none' else 0)

    #     print(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout)

    #     self.encoder = Encoder_T(input_dim_enc, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)
    #     self.decoder = Decoder_T(data_dim, input_dim_dec, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)

    #     optimizer = Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), weight_decay=self.l2scale)
    #     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20, verbose=True)

    #     self.encoder.train()
    #     self.decoder.train()

    #     best_loss = float('inf')
    #     patience = 0
    #     start_time = time.time()

    #     self.loss_values = pd.DataFrame(columns=['Epoch', 'Loss'])

    #     for epoch in range(self.epochs):
        
    #         pbar = tqdm(loader, total=len(loader))
    #         pbar.set_description(f"Epoch {epoch+1}/{self.epochs}")

    #         batch_loss = 0.0
    #         len_input = 0

    #         for id_, data in enumerate(pbar):
    #             optimizer.zero_grad()

    #             real_x = data[0].to(self._device)
    #             condvec = self.data_sampler.sample_condvec(self.batch_size, strategy='specific_column', condition_column='Exited')
    #             if condvec is not None:
    #                 c1, m1, col, opt = condvec
    #                 c1 = torch.from_numpy(c1).to(self._device)
    #                 m1 = torch.from_numpy(m1).to(self._device)
    #             else:
    #                 c1 = m1 = None
                    
    #             if c1 is not None and cond_strategy != 'none':
    #                 enc_input = torch.cat([real_x, c1], dim=1)
    #             else:
    #                 enc_input = real_x

    #             mean, std, logvar, enc_output = self.encoder(enc_input)
    #             self.enc_ouput = enc_output
    #             z = reparameterize(mean, logvar)
    #             if c1 is not None:
    #                 z = torch.cat([z, c1], dim=1)
    #             recon_x, sigmas = self.decoder(z,enc_output)
    #             loss = _loss_function_MMD(recon_x, real_x, sigmas, mean, logvar, self.transformer.output_info_list, self.loss_factor)

    #             if c1 is not None:
    #                 cond_loss = self._cond_loss(recon_x, c1, m1)
    #                 loss += cond_loss

    #             batch_loss += loss.item() * len(real_x)
    #             len_input += len(real_x)

    #             loss.backward()
    #             optimizer.step()
    #             self.decoder.sigma.data.clamp_(0.01, 1.0)

    #             pbar.set_postfix({"Loss": loss.item()})

    #         curr_loss = batch_loss/len_input
    #         scheduler.step(curr_loss)

    #         if curr_loss < best_loss:
    #           best_loss = loss.item()
    #           patience = 0
    #         #   torch.save(self, save_path+'/model.pt')
    #         else:
    #             patience += 1
    #             if patience == 500:
    #                 print('Early stopping')
    #                 break

    #         self.loss_values = pd.concat([self.loss_values, pd.DataFrame([{'Epoch': epoch + 1, 'Loss': curr_loss}])], ignore_index=True)


    # @random_state
    # def sample(self, n_samples=100, condition_column=None, condition_value=None):
    #     """Sample data similar to the training data, optionally conditioned on a discrete column value.

    #     Args:
    #         n_samples (int): Number of samples to generate.
    #         condition_column (str, optional): Name of a discrete column to condition on.
    #         condition_value (str or int, optional): Value in the discrete column to condition on.

    #     Returns:
    #         np.ndarray or pd.DataFrame: Synthetic samples (decoded from latent space).
    #     """
    #     self.encoder.eval()
    #     self.decoder.eval()

    #     # Encode to get context/memory for decoder
    #     with torch.no_grad():
    #         cond_dim = self.data_sampler.dim_cond_vec()
    #         if cond_dim > 0:
    #             cond_pad = torch.zeros((self.train_data.shape[0], cond_dim), device=self._device)
    #             enc_input = torch.cat([torch.Tensor(self.train_data).to(self._device), cond_pad], dim=1)
    #         else:
    #             enc_input = torch.Tensor(self.train_data).to(self._device)

    #         mean, std, logvar, enc_embed = self.encoder(enc_input)

    #     # Generate synthetic latent points (z) via SMOTE or other interpolation
    #     embeddings = torch.normal(mean=mean, std=std).cpu().detach().numpy()

    #     if condition_column is not None and condition_value is not None:
    #         # Determine matching embeddings for given category
    #         class_mask = self.raw_df[condition_column] == condition_value
    #         if class_mask.sum() == 0:
    #             raise ValueError(f"No samples found for: {condition_column} = {condition_value}")
    #         filtered_embeddings = embeddings[class_mask.values]
    #         z_gen_input = filtered_embeddings
    #     else:
    #         z_gen_input = embeddings

    #     synthetic_embeddings = z_gen(
    #         z_gen_input, n_to_sample=n_samples, 
    #         metric='minkowski', interpolation_method='SMOTE'
    #     )
    #     z = torch.tensor(synthetic_embeddings, dtype=torch.float32, device=self._device)
        
    #     if condition_column is not None and condition_value is not None:
    #         cond_info = self.transformer.convert_column_name_value_to_id(
    #             condition_column, condition_value
    #         )
    #         cond_vector = self.data_sampler.generate_cond_from_condition_column_info(
    #             cond_info, n_samples
    #         )
    #         cond_tensor = torch.from_numpy(cond_vector).to(self._device)
    #     else:
    #         cond_dim = self.decoder.cond_dim if hasattr(self.decoder, 'cond_dim') else 0
    #         cond_tensor = torch.zeros((n_samples, cond_dim), device=self._device)

    #     z_full = torch.cat([z, cond_tensor], dim=1)
    #     with torch.no_grad():
    #         fake, sigmas = self.decoder(z_full, enc_embed)
    #         fake = torch.tanh(fake).cpu().numpy()

    #     return self.transformer.inverse_transform(fake)


    def sample(self, n_samples=100, condition_column=None, condition_value=None):
        """
        Sample data similar to training data, optionally conditioned on a discrete column value.
        """

        # Encode training data to get latent means
        self.encoder.eval()
        with torch.no_grad():
            enc_input = torch.Tensor(self.train_data).to(self._device)
            mean, std, logvar, enc_embed = self.encoder(enc_input)

        # Select relevant latent embeddings based on condition
        embeddings = torch.normal(mean=mean, std=std).cpu().numpy()
        if condition_column is not None and condition_value is not None:
            class_mask = self.raw_df[condition_column] == condition_value
            if class_mask.sum() == 0:
                raise ValueError(f"No samples found for: {condition_column} = {condition_value}")
            filtered_embeddings = embeddings[class_mask.values]
        else:
            filtered_embeddings = embeddings
        
        # Generate synthetic latent points by interpolation
        synthetic_embeddings = z_gen(
            filtered_embeddings, n_to_sample=n_samples,
            metric='minkowski', interpolation_method='SMOTE'
        )
        z = torch.tensor(synthetic_embeddings, dtype=torch.float32, device=self._device)

        self.decoder.eval()
        with torch.no_grad():
            fake, _ = self.decoder(z, enc_embed)
            fake = torch.tanh(fake).cpu().numpy()

        return self.transformer.inverse_transform(fake)


    # def sample(self, n_samples=100, condition_column=None, condition_value=None):
    #     """
    #     Sample synthetic data from a latent distribution centered on the class centroid,
    #     and decode it using real encoder embeddings from matching class samples.
    #     """
    #     self.encoder.eval()
    #     self.decoder.eval()

    #     if condition_column is None or condition_value is None:
    #         raise ValueError("Conditional sampling requires condition_column and condition_value.")

    #     # Convert condition to int label if needed
    #     class_id = int(condition_value)

    #     if class_id not in self.class_centroids:
    #         raise ValueError(f"No centroid found for class {class_id} in self.class_centroids.")

    #     # === 1. Sample z around latent centroid
    #     latent_centroid = torch.tensor(self.class_centroids[class_id], dtype=torch.float32).to(self._device)
    #     z = latent_centroid + 0.1 * torch.randn((n_samples, latent_centroid.shape[0]), device=self._device)

    #     # === 2. Get real encoder memory (enc_embed) from same class
    #     # Filter training data for matching class
    #     class_mask = self.raw_df[condition_column] == condition_value
    #     if class_mask.sum() == 0:
    #         raise ValueError(f"No samples found in training data for {condition_column} = {condition_value}")

    #     real_class_data = self.train_data[class_mask.values]
    #     real_class_tensor = torch.tensor(real_class_data, dtype=torch.float32).to(self._device)

    #     with torch.no_grad():
    #         mean_, std_, logvar_, enc_embed = self.encoder(real_class_tensor)

    #     # Select n_samples of encoder embeddings (repeat or sample randomly if needed)
    #     if enc_embed.size(0) >= n_samples:
    #         selected_indices = torch.randperm(enc_embed.size(0))[:n_samples]
    #         enc_memory = enc_embed[selected_indices]
    #     else:
    #         repeats = n_samples // enc_embed.size(0) + 1
    #         enc_memory = enc_embed.repeat(repeats, 1)[:n_samples]

    #     # === 3. Build condition vector
    #     cond_info = self.transformer.convert_column_name_value_to_id(
    #         condition_column, condition_value
    #     )
    #     cond_vector = self.data_sampler.generate_cond_from_condition_column_info(
    #         cond_info, n_samples
    #     )
    #     cond_tensor = torch.from_numpy(cond_vector).to(self._device)

    #     # === 4. Decode
    #     z_full = torch.cat([z, cond_tensor], dim=1)

    #     with torch.no_grad():
    #         fake, sigmas = self.decoder(z_full, enc_memory)
    #         fake = torch.tanh(fake).cpu().numpy()

    #     return self.transformer.inverse_transform(fake)


    # def sample(self, n_samples=100, condition_column=None, condition_value=None):
    #     """
    #     Sample synthetic data either:
    #     - guided by a specific condition (centroid + encoder memory), or
    #     - proportionally across classes using centroids + encoder memory.

    #     Returns:
    #         np.ndarray or pd.DataFrame: Decoded synthetic samples.
    #     """
    #     self.encoder.eval()
    #     self.decoder.eval()

    #     all_synthetic = []

    #     if condition_column is not None and condition_value is not None:
    #         class_ids = [int(condition_value)]
    #         class_counts = [n_samples]
    #     elif condition_column is not None:
    #         # Sample by class proportions in raw data
    #         label_counts = self.raw_df[condition_column].value_counts(normalize=True).sort_index()
    #         class_ids = label_counts.index.tolist()
    #         class_counts = (label_counts * n_samples).round().astype(int).tolist()
    #     else:
    #         raise ValueError("Sampling requires 'condition_column'. You can leave 'condition_value' as None to sample proportionally.")

    #     for class_id, n_class_samples in zip(class_ids, class_counts):
    #         if n_class_samples == 0:
    #             continue
    #         if class_id not in self.class_centroids:
    #             raise ValueError(f"No centroid found for class {class_id} in self.class_centroids.")

    #         # --- 1. Sample z around centroid
    #         latent_centroid = torch.tensor(self.class_centroids[class_id], dtype=torch.float32).to(self._device)
    #         z = latent_centroid + 0.65 * torch.randn((n_class_samples, latent_centroid.shape[0]), device=self._device)

    #         # --- 2. Get encoder memory (enc_embed) from real class samples
    #         class_mask = self.raw_df[condition_column] == class_id
    #         real_class_data = self.train_data[class_mask.values]
    #         real_class_tensor = torch.tensor(real_class_data, dtype=torch.float32).to(self._device)

    #         with torch.no_grad():
    #             _, _, _, enc_embed = self.encoder(real_class_tensor)

    #         # Match size to sample count
    #         if enc_embed.size(0) >= n_class_samples:
    #             selected_indices = torch.randperm(enc_embed.size(0))[:n_class_samples]
    #             enc_memory = enc_embed[selected_indices]
    #         else:
    #             repeats = n_class_samples // enc_embed.size(0) + 1
    #             enc_memory = enc_embed.repeat(repeats, 1)[:n_class_samples]

    #         # --- 3. Build cond vector
    #         cond_info = self.transformer.convert_column_name_value_to_id(
    #             condition_column, class_id
    #         )
    #         cond_vector = self.data_sampler.generate_cond_from_condition_column_info(
    #             cond_info, n_class_samples
    #         )
    #         cond_tensor = torch.from_numpy(cond_vector).to(self._device)

    #         # --- 4. Decode
    #         z_full = torch.cat([z, cond_tensor], dim=1)
    #         with torch.no_grad():
    #             fake, _ = self.decoder(z_full, enc_memory)
    #             fake = torch.tanh(fake).cpu().numpy()

    #         all_synthetic.append(fake)

    #     # Combine and inverse transform
    #     all_synthetic_np = np.vstack(all_synthetic)
    #     return self.transformer.inverse_transform(all_synthetic_np)


    def set_device(self, device):
        """Set the `device` to be used ('GPU' or 'CPU)."""
        self._device = device
        self.decoder.to(self._device)
