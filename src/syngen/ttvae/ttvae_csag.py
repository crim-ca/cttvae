from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn import Linear, Module, Parameter, ReLU, Sequential
from torch.nn.functional import cross_entropy
from torch.optim import Adam
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torch.autograd import Variable
from src.syngen.ttvae.util import DataTransformer, reparameterize, _loss_function_MMD,z_gen
from src.syngen.ttvae.csag import CSAG
# from ttvae.base import BaseSynthesizer, random_state


# class Encoder_T(nn.Module):
#     def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1):
#       super(Encoder_T, self).__init__()
#       # Input data to Transformer
#       self.linear = nn.Linear(input_dim,embedding_dim)
#       # Transformer Encoder
#       self.transformerencoder_layer = nn.TransformerEncoderLayer(embedding_dim, nhead, dim_feedforward, dropout)
#       self.encoder = nn.TransformerEncoder(self.transformerencoder_layer, num_layers=2)
#       # Latent Space Representation
#       self.fc_mu = nn.Linear(embedding_dim, latent_dim)
#       self.fc_log_var = nn.Linear(embedding_dim, latent_dim)

#     def forward(self, x):
#       # Encoder
#       x = self.linear(x)
#       enc_output = self.encoder(x)
#       # Latent Space Representation
#       mu = self.fc_mu(enc_output)
#       logvar = self.fc_log_var(enc_output)
#       std = torch.exp(0.5 * logvar)
#       return mu, std, logvar, enc_output


# class Decoder_T(nn.Module):
#     def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1):
#       super(Decoder_T, self).__init__()
#       # Linear layer for mapping latent space to decoder input size
#       self.latent_to_decoder_input = nn.Linear(latent_dim, embedding_dim)
#       # Transformer Decoder
#       self.transformerdecoder_layer = nn.TransformerDecoderLayer(embedding_dim, nhead, dim_feedforward, dropout)
#       self.decoder = nn.TransformerDecoder(self.transformerdecoder_layer, num_layers=2)
#       # Transformer Embedding to input
#       self.linear = nn.Linear(embedding_dim,input_dim)
#       self.sigma = Parameter(torch.ones(input_dim) * 0.1)

#     def forward(self, z, enc_output):
#       # Encoder
#       z_decoder_input = self.latent_to_decoder_input(z)
#       # Decoder
#       # Note: Pass enc_output (memory) to the decoder
#       dec_output = self.decoder(z_decoder_input, enc_output)

#       return self.linear(dec_output), self.sigma


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout, batch_first=True)
        self.csag = CSAG(embed_dim)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        attn_output, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        x = self.csag(x)  # CSAG amplification
        ff_output = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.norm2(x + self.dropout(ff_output))
        return x

class DecoderBlock(nn.Module):
    def __init__(self, embed_dim, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout, batch_first=True)
        self.csag = CSAG(embed_dim)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.activation = nn.ReLU()

    def forward(self, x, memory=None):
        attn_output, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))

        if memory is not None:
            cross_output, _ = self.cross_attn(x, memory, memory)
            x = self.norm2(x + self.dropout(cross_output))
        else:
            x = self.norm2(x)

        # x = self.csag(x)
        ff_output = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.norm3(x + self.dropout(ff_output))
        return x

class Encoder_T(nn.Module):
    def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1, num_layers=2):
        super().__init__()
        self.linear = nn.Linear(input_dim, embedding_dim)
        self.layers = nn.ModuleList([
            EncoderBlock(embedding_dim, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.fc_mu = nn.Linear(embedding_dim, latent_dim)
        self.fc_log_var = nn.Linear(embedding_dim, latent_dim)

    def forward(self, x):
        x = self.linear(x)  # (batch_size, embed_dim)
        for layer in self.layers:
            x = layer(x)
        mu = self.fc_mu(x)
        logvar = self.fc_log_var(x)
        std = torch.exp(0.5 * logvar)
        return mu, std, logvar, x

class Decoder_T(nn.Module):
    def __init__(self, input_dim, latent_dim, embedding_dim, nhead, dim_feedforward=2048, dropout=0.1, num_layers=2):
        super().__init__()
        self.latent_to_decoder_input = nn.Linear(latent_dim, embedding_dim)
        self.layers = nn.ModuleList([
            DecoderBlock(embedding_dim, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.linear = nn.Linear(embedding_dim, input_dim)
        self.sigma = nn.Parameter(torch.ones(input_dim) * 0.1)

    def forward(self, z, memory=None):
        z = self.latent_to_decoder_input(z)  # (batch_size, embed_dim)
        for layer in self.layers:
            z = layer(z, memory)
        output = self.linear(z)  # (batch_size, input_dim)
        return output, self.sigma


class TTVAECSAG():
    """TTVAE with CSAG."""

    def __init__(
        self,
        l2scale=1e-5,
        batch_size=500,
        epochs=300,
        loss_factor=2,
        latent_dim =32,# Example latent dimension
        embedding_dim=128,# Transformer embedding dimension
        nhead=8,# Number of attention heads
        dim_feedforward=1028,# Feedforward layer dimension
        dropout=0.1,
        cuda=True,
        verbose=False,
        device='cuda'
    ):
        self.latent_dim=latent_dim
        self.embedding_dim = embedding_dim
        self.nhead=nhead
        self.dim_feedforward=dim_feedforward
        self.dropout=dropout
        self.l2scale = l2scale
        self.batch_size = batch_size
        self.loss_factor = loss_factor
        self.epochs = epochs
        self._device = torch.device(device)

    
    def save(self, save_path: str):
        """Save the TTVAE model to the given path."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self, save_path)


    # @random_state
    def fit(self, train_data, discrete_columns=(),save_path=''):
        self.transformer = DataTransformer()
        self.transformer.fit(train_data, discrete_columns)

        self.train_data = self.transformer.transform(train_data).astype('float32')

        # Prepare minority mask
        target_col = train_data.columns[-1]
        real_targets = train_data[target_col].values
        minority_class = np.argmin(np.bincount(real_targets))
        is_minority = (real_targets == minority_class).astype(np.float32)
        is_minority = torch.from_numpy(is_minority).to(self._device)

        dataset = TensorDataset(torch.from_numpy(self.train_data).to(self._device), is_minority)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        data_dim = self.transformer.output_dimensions

        print(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout)

        self.encoder = Encoder_T(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)
        self.decoder = Decoder_T(data_dim, self.latent_dim, self.embedding_dim, self.nhead, self.dim_feedforward, self.dropout).to(self._device)

        optimizer = Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), weight_decay=self.l2scale)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20, verbose=True)

        self.encoder.train()
        self.decoder.train()

        best_loss = float('inf')
        patience = 0
        start_time = time.time()

        for epoch in range(self.epochs):
        
            pbar = tqdm(loader, total=len(loader))
            pbar.set_description(f"Epoch {epoch+1}/{self.epochs}")

            batch_loss = 0.0
            len_input = 0

            # for id_, data in enumerate(pbar):
            for real_x, is_minority in pbar:
                real_x = real_x.to(self._device)
                is_minority = is_minority.to(self._device)

                # Tell each CSAG block about is_minority_batch
                for layer in self.encoder.layers:
                    if hasattr(layer, 'csag'):
                        layer.csag.set_minority_mask(is_minority)

                for layer in self.decoder.layers:
                    if hasattr(layer, 'csag'):
                        layer.csag.set_minority_mask(is_minority)
                
                optimizer.zero_grad()
                # real_x = data[0].to(self._device)
                mean, std, logvar, enc_output = self.encoder(real_x)
                z = reparameterize(mean, logvar)
                recon_x, sigmas = self.decoder(z,enc_output)
                loss = _loss_function_MMD(recon_x, real_x, sigmas, mean, logvar, self.transformer.output_info_list, self.loss_factor)

                batch_loss += loss.item() * len(real_x)
                len_input += len(real_x)

                loss.backward()
                optimizer.step()
                self.decoder.sigma.data.clamp_(0.01, 1.0)

                pbar.set_postfix({"Loss": loss.item()})

            curr_loss = batch_loss/len_input
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
              best_loss = loss.item()
              patience = 0
              torch.save(self, save_path+'/ttvae_csag.pt')
            else:
                patience += 1
                if patience == 500:
                    print('Early stopping')
                    break

                        
    # @random_state
    def sample(self, n_samples=100):
        """Sample data similar to the training data.

        """
        print("sampling beginning here")
        self.encoder.eval()
        with torch.no_grad():
            print("encoder part here")
            # Put all CSAG modules in sampling mode
            for layer in self.encoder.layers:
                if hasattr(layer, 'csag'):
                    layer.csag.set_sampling(True)

            for layer in self.decoder.layers:
                if hasattr(layer, 'csag'):
                    layer.csag.set_sampling(True)
            mean, std, logvar, enc_embed= self.encoder(torch.Tensor(self.train_data).to(self._device))

        print("encoder part done")
        embeddings = torch.normal(mean=mean, std=std).cpu().detach().numpy()
        print("embeddings done")
        synthetic_embeddings=z_gen(embeddings, n_to_sample=n_samples,metric='minkowski', interpolation_method='SMOTE')
        print("synthetic embeddings done")
        noise = torch.Tensor(synthetic_embeddings).to(self._device)
        print("noise done")

        self.decoder.eval()
        print("decoder part here")
        with torch.no_grad():
          print("Passing memory=None to decoder")
          fake, sigmas = self.decoder(noise, enc_embed)
          print("decoder part here done")
          fake = torch.tanh(fake).cpu().detach().numpy()
        
        print("decoder part done")
        return self.transformer.inverse_transform(fake)

    def set_device(self, device):
        """Set the `device` to be used ('GPU' or 'CPU)."""
        self._device = device
        self.decoder.to(self._device)