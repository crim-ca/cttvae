import torch
import torch.nn as nn

class CSAG(nn.Module):
    """
    Class-Specific Amplification Gate (CSAG)
    Amplifies representations of minority-class instances using instance-dependent gating.
    """
    def __init__(self, input_dim: int, hidden_dim: int = None, clamp_max: float = 1.0):
        super(CSAG, self).__init__()
        hidden_dim = hidden_dim or input_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.clamp_max = clamp_max

        self.is_minority = None
        self.is_sampling = False

    def set_sampling(self, sampling: bool):
        self.is_sampling = sampling

    def set_minority_mask(self, is_minority: torch.Tensor):
        self.is_minority = is_minority

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, D)
        """
        if self.is_sampling:
            return x
        
        if self.is_minority is None:
            raise ValueError("Minority mask not set in CSAG before forward pass.")

        B, D = x.size()  # Only (B, D)

        pooled = x  # No pooling for now
        s = self.gate_mlp(pooled).squeeze(-1)  # (B,)
        s = torch.clamp(s, min=0.0, max=self.clamp_max)

        alpha = s * self.is_minority.float()  # (B,)
        alpha = alpha.view(B, 1)  # (B, 1)

        x_amplified = x * (1 + alpha)

        return x_amplified
