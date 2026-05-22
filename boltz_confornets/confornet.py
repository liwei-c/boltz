"""ConforNet module: a channel-wise affine transform for pair representations.

Directly adapted from ConforNets (Lee et al., 2025).  The transform
    z' = z @ W^T + b
is applied uniformly across all (i, j) spatial positions of the pair
representation z ∈ R^{B, N, N, c_z}.  Initialized to identity so that
the model starts as an unmodified Boltz2.
"""

import torch
import torch.nn as nn


class ConforNet(nn.Module):
    """Learnable affine transformation of pair-representation channels.

    Parameters
    ----------
    dim : int
        Channel dimension of the pair representation (token_z, typically 128).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.W = nn.Parameter(torch.eye(dim))     # (dim, dim)
        self.b = nn.Parameter(torch.zeros(dim))   # (dim,)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Apply affine transform: z @ W^T + b.

        Parameters
        ----------
        z : Tensor
            Pair representation of shape (B, N, N, dim).

        Returns
        -------
        Tensor
            Transformed pair representation, same shape.
        """
        return torch.matmul(z, self.W.t()) + self.b

    def reset_to_identity(self) -> None:
        """Reset W to identity and b to zero (no-op transform)."""
        with torch.no_grad():
            self.W.copy_(torch.eye(self.dim, device=self.W.device, dtype=self.W.dtype))
            self.b.zero_()
