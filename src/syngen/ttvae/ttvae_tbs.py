# Updated TTVAE with label-aware sampling (Train-by-Sampling on class labels only)
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.nn import Linear, Module, Parameter
from torch.optim import Adam
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torch.autograd import Variable
from src.syngen.ttvae.util import DataTransformer, reparameterize, _loss_function_MMD, z_gen


class Encoder_T(nn.Module):
    def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1):
        super(Encoder_T, self).__init__()
        self.linear = nn.Linear(input_dim, embedding_dim)
        self.transformerencoder_layer = nn.TransformerEncoderLayer(embedding_dim, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(self.transformerencoder_layer, num_layers=2)
        self.fc_mu = nn.Linear(embedding_dim, latent_dim)
        self.fc_log_var = nn.Linear(embedding_dim, latent_dim)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.linear(x)
        enc_output = self.encoder(x)
        mu = self.fc_mu(enc_output)
        logvar = self.fc_log_var(enc_output)
        std = torch.exp(0.5 * logvar)
        return mu.squeeze(1), std.squeeze(1), logvar.squeeze(1), enc_output


class Decoder_T(nn.Module):
    def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1):
        super(Decoder_T, self).__init__()
        self.latent_to_decoder_input = nn.Linear(latent_dim, embedding_dim)
        self.transformerdecoder_layer = nn.TransformerDecoderLayer(embedding_dim, nhead, dim_feedforward, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(self.transformerdecoder_layer, num_layers=2)
        self.linear = nn.Linear(embedding_dim, input_dim)
        self.sigma = Parameter(torch.ones(input_dim) * 0.1)

    def forward(self, z, enc_output):
        z = z.unsqueeze(1)
        z_decoder_input = self.latent_to_decoder_input(z)
        dec_output = self.decoder(z_decoder_input, enc_output)
        return self.linear(dec_output).squeeze(1), self.sigma


class TTVAETBS():
    def __init__(
        self,
        l2scale=1e-5,
        batch_size=500,
        epochs=300,
        loss_factor=2,
        latent_dim=32,
        embedding_dim=128,
        nhead=8,
        dim_feedforward=1028,
        dropout=0.1,
        cuda=True,
        verbose=False,
        device='cuda'
    ):
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.l2scale = l2scale
        self.batch_size = batch_size
        self.loss_factor = loss_factor
        self.epochs = epochs
        self._device = torch.device(device)

    def save(self, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self, save_path)

    def fit(self, train_data, discrete_columns=(), save_path=''):
        target_col = discrete_columns[-1]  # assume label is last discrete column

        self.transformer = DataTransformer()
        self.transformer.fit(train_data, discrete_columns=discrete_columns)
        transformed = self.transformer.transform(train_data).astype('float32')
        self.train_data = transformed

        data_dim = self.transformer.output_dimensions

        # Build class label tensor
        label_values = train_data[target_col].values
        classes = np.unique(label_values)
        label_to_idx = {v: i for i, v in enumerate(classes)}
        class_indices = np.array([label_to_idx[v] for v in label_values])
        labels_tensor = torch.tensor(class_indices, dtype=torch.long)

        # Weighted sampling for label balance
        class_sample_counts = np.bincount(class_indices)
        weights = 1. / torch.tensor(class_sample_counts, dtype=torch.float)
        sample_weights = weights[labels_tensor]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

        features_tensor = torch.from_numpy(transformed).float().to(self._device)
        dataset = TensorDataset(features_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)

        self.encoder = Encoder_T(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)
        self.decoder = Decoder_T(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)

        optimizer = Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), weight_decay=self.l2scale)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20, verbose=True)

        self.encoder.train()
        self.decoder.train()

        best_loss = float('inf')
        patience = 0

        for epoch in range(self.epochs):
            pbar = tqdm(loader, total=len(loader))
            pbar.set_description(f"Epoch {epoch + 1}/{self.epochs}")

            batch_loss = 0.0
            len_input = 0

            for (real_x,) in pbar:
                real_x = real_x.to(self._device)
                optimizer.zero_grad()
                mean, std, logvar, enc_output = self.encoder(real_x)
                z = reparameterize(mean, logvar)
                recon_x, sigmas = self.decoder(z, enc_output)
                loss = _loss_function_MMD(recon_x, real_x, sigmas, mean, logvar, self.transformer.output_info_list, self.loss_factor)

                batch_loss += loss.item() * len(real_x)
                len_input += len(real_x)

                loss.backward()
                optimizer.step()
                self.decoder.sigma.data.clamp_(0.01, 1.0)
                pbar.set_postfix({"Loss": loss.item()})

            curr_loss = batch_loss / len_input
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
                best_loss = curr_loss
                patience = 0
                torch.save(self, save_path + '/model.pt')
            else:
                patience += 1
                if patience == 500:
                    print('Early stopping')
                    break

    def sample(self, n_samples=100):
        self.encoder.eval()
        with torch.no_grad():
            mean, std, _, _ = self.encoder(torch.Tensor(self.train_data).to(self._device))
        embeddings = torch.normal(mean=mean, std=std).cpu().detach().numpy()
        synthetic_embeddings = z_gen(embeddings, n_to_sample=n_samples, metric='minkowski', interpolation_method='SMOTE')
        noise = torch.Tensor(synthetic_embeddings).to(self._device)

        self.decoder.eval()
        with torch.no_grad():
            dummy_memory = torch.zeros((n_samples, 1, self.embedding_dim), device=self._device)
            fake, sigmas = self.decoder(noise, dummy_memory)
            fake = torch.tanh(fake).cpu().detach().numpy()

        return self.transformer.inverse_transform(fake)

    def set_device(self, device):
        self._device = device
        self.decoder.to(self._device)
