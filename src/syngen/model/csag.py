import torch
import torch.nn as nn
import torch.nn.functional as F


class CSAG(nn.Module):
    """
    Class-Specific Amplification Gate (CSAG)
    Amplifies representations of minority-class instances using instance-dependent gating.
    """
    def __init__(self, input_dim: int, hidden_dim: int = None, clamp_max: float = 1.0):
        """
        Args:
            input_dim (int): Dimensionality of the token embeddings.
            hidden_dim (int, optional): Dim for intermediate gate MLP. Defaults to input_dim.
            clamp_max (float): Max amplification factor (s ∈ [0, clamp_max]).
        """
        super(CSAG, self).__init__()
        hidden_dim = hidden_dim or input_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.clamp_max = clamp_max

    def forward(self, x: torch.Tensor, is_minority: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, T, D) - input token embeddings
            is_minority: Tensor of shape (B,) with 0 or 1 indicating minority class
        Returns:
            Amplified tensor of shape (B, T, D)
        """
        B, T, D = x.size()

        # Pool token-level embeddings to get instance summary (mean pooling)
        pooled = x.mean(dim=1)  # (B, D)

        # Compute gate values (B, 1)
        s = self.gate_mlp(pooled)  # (B, 1)
        s = s.squeeze(-1)          # (B,)

        # Optionally clamp to avoid exploding activations
        s = torch.clamp(s, min=0.0, max=self.clamp_max)

        # Compute alpha = s * is_minority (element-wise)
        alpha = s * is_minority.float()  # (B,)

        # Reshape to apply across time and feature dim
        alpha = alpha.view(B, 1, 1)  # (B, 1, 1)

        # Apply amplification
        x_amplified = x * (1 + alpha)

        return x_amplified
