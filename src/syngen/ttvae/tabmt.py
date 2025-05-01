import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.syngen.ttvae.csag import CSAG


class OrderedEmbedding(nn.Module):
    def __init__(self, cluster_centers, dim):
        super().__init__()
        self.k = len(cluster_centers)
        occ = torch.tensor(cluster_centers, dtype=torch.float32)
        r = (occ - occ.min()) / (occ.max() - occ.min())
        self.register_buffer("r", r)

        self.E = nn.Parameter(torch.zeros(self.k, dim))
        self.l = nn.Parameter(torch.randn(dim) * 0.05)
        self.h = nn.Parameter(torch.randn(dim) * 0.05)

    @property
    def weight(self):
        return self.r.unsqueeze(1) * self.l + (1 - self.r).unsqueeze(1) * self.h + self.E

    def forward(self, idx):
        return self.weight[idx]


class DynamicLinear(nn.Module):
    def __init__(self, embedding: OrderedEmbedding):
        super().__init__()
        self.embedding = embedding
        self.temp = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(embedding.k))

    def forward(self, x):
        logits = x @ self.embedding.weight.T + self.bias
        scaled = logits / torch.sigmoid(self.temp)
        return scaled


class MaskedTransformer(nn.Module):
    def __init__(self, field_dims, d_model=64, nhead=4, num_layers=6):
        super().__init__()
        self.field_dims = field_dims
        self.n_fields = len(field_dims)

        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, d_model)  # +1 for mask token
            for vocab_size in field_dims
        ])

        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.05)
        self.pos_emb = nn.Parameter(torch.randn(self.n_fields, d_model) * 0.01)
        self.dropout = nn.Dropout(0.1)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_heads = nn.ModuleList([
            nn.Linear(d_model, vocab_size + 1)
            for vocab_size in field_dims
        ])
        self.training_history = []
        # self.csag = CSAG(input_dim=d_model)


    def forward(self, x, mask, is_minority=None):
        B, T = x.shape
        embeds = []
        for i in range(T):
            e = self.embeddings[i](x[:, i])
            mask_i = mask[:, i].unsqueeze(1)
            token = mask_i.float() * self.mask_token + (~mask_i).float() * e
            embeds.append(token)

        x_emb = torch.stack(embeds, dim=1) + self.pos_emb.unsqueeze(0)
        x_emb = self.dropout(x_emb)
        # if is_minority is not None:
        #     x_emb = self.csag(x_emb, is_minority)
            # pass
        x_out = self.encoder(x_emb)
        logits = [self.output_heads[i](x_out[:, i]) for i in range(T)]
        return logits
    

    def save(self, path):
        """Save model weights and config."""
        torch.save({
            'state_dict': self.state_dict(),
            'field_dims': self.field_dims  # optional: save config
        }, path)

    @classmethod
    def load(cls, path, d_model=64, nhead=4, num_layers=6):
        """Load model from file."""
        checkpoint = torch.load(path, map_location='cpu')
        model = cls(checkpoint['field_dims'], d_model=d_model, nhead=nhead, num_layers=num_layers)
        model.load_state_dict(checkpoint['state_dict'])
        return model


def training_step(model, batch, is_minority=None):
    B, T = batch.shape

    # Per-field masking (force min 1 per row)
    mask = torch.rand_like(batch, dtype=torch.float32) < 0.3
    for i in range(B):
        if not mask[i].any():
            rand_col = torch.randint(0, T, (1,))
            mask[i, rand_col] = True

    logits = model(batch, mask, is_minority)
    loss = 0
    total_masked = 0

    for i in range(T):
        target = batch[:, i]
        pred = logits[i]
        mask_i = mask[:, i]
        if mask_i.any():
            loss += F.cross_entropy(pred[mask_i], target[mask_i], label_smoothing=0.1) # prevents overconfidence by distributing some probability mass to non-target classes
            total_masked += mask_i.sum().item()

    # if total_masked > 0:
    #     loss = loss / total_masked
    return loss



def generate_batch(model, n, l, temps, fixed_targets=None):
    device = next(model.parameters()).device
    batch = torch.zeros(n, l, dtype=torch.long, device=device)
    mask = torch.ones_like(batch, dtype=torch.bool)

    # Set fixed target class
    if fixed_targets is not None:
        target_idx = l - 1 
        batch[:, target_idx] = fixed_targets
        mask[:, target_idx] = False 

    for i in torch.randperm(l):
        if fixed_targets is not None and i == target_idx:
            continue  # Skip target field

        logits = model(batch, mask)
        temp = temps[i].to(device)
        logits_i = logits[i]
        probs = F.softmax(logits_i / temp, dim=1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
        batch[:, i] = sampled
        mask[:, i] = False

    return batch


def generate_samples_in_chunks(model, total, batch_size, l, temps, fixed_targets=None):
    all_batches = []
    device = next(model.parameters()).device

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        n = end - start

        batch_targets = None
        if fixed_targets is not None:
            batch_targets = fixed_targets[start:end].to(device)

        samples = generate_batch(
            model=model,
            n=n,
            l=l,
            temps=temps,
            fixed_targets=batch_targets
        )
        all_batches.append(samples.cpu())

    return torch.cat(all_batches, dim=0)

