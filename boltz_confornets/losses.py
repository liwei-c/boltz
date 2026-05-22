"""Loss functions for ConforNet diversity training on Boltz2.

Two objectives for unsupervised diversity:
  1. Distogram CDF MSE — maximizes pairwise distance-distribution divergence
     between k ConforNets (no diffusion rollout needed, very fast).
  2. Coordinate MSE — maximizes pairwise RMSD between predicted structures
     (requires 1-step diffusion mini-rollout, more expensive).
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def kabsch_align(mobile: Tensor, target: Tensor) -> Tensor:
    """Kabsch alignment of mobile onto target (both [N, 3])."""
    mob = mobile - mobile.mean(0, keepdim=True)
    tgt = target - target.mean(0, keepdim=True)
    H = mob.T @ tgt
    U, S, Vt = torch.linalg.svd(H)
    d = torch.det(Vt.T @ U.T)
    sign_mat = torch.diag(torch.tensor([1.0, 1.0, d.sign().item()], device=mobile.device, dtype=mobile.dtype))
    R = Vt.T @ sign_mat @ U.T
    aligned = mob @ R.T + target.mean(0, keepdim=True)
    return aligned


def pairwise_coord_mse(coords_all: Tensor) -> Tensor:
    """Negative mean pairwise aligned MSE between k structures.

    Parameters
    ----------
    coords_all : Tensor
        Shape (k, N_atoms, 3).

    Returns
    -------
    Tensor
        Scalar negative MSE (minimizing this maximizes diversity).
    """
    k = coords_all.shape[0]
    if k < 2:
        return torch.tensor(0.0, device=coords_all.device, dtype=coords_all.dtype)

    total = torch.tensor(0.0, device=coords_all.device, dtype=coords_all.dtype)
    n = 0
    for i in range(k):
        for j in range(i + 1, k):
            aligned = kabsch_align(coords_all[j], coords_all[i]).detach()
            total = total + F.mse_loss(coords_all[i], aligned)
            aligned2 = kabsch_align(coords_all[i], coords_all[j]).detach()
            total = total + F.mse_loss(coords_all[j], aligned2)
            n += 2
    return -total / n


def distogram_to_cdf(logits: Tensor) -> Tensor:
    """Softmax → cumsum along the bin axis → CDF."""
    return F.softmax(logits, dim=-1).cumsum(dim=-1)


def pairwise_distogram_cdf_mse(distogram_logits: Tensor) -> Tensor:
    """Negative mean pairwise CDF MSE between k distogram predictions.

    Parameters
    ----------
    distogram_logits : Tensor
        Shape (k, N, N, num_distograms, num_bins) or (k, N, N, num_bins).

    Returns
    -------
    Tensor
        Scalar negative MSE.
    """
    cdf = distogram_to_cdf(distogram_logits)
    k = cdf.shape[0]
    if k < 2:
        return torch.tensor(0.0, device=cdf.device, dtype=cdf.dtype)

    flat = cdf.reshape(k, -1)
    total = torch.tensor(0.0, device=cdf.device, dtype=cdf.dtype)
    n = 0
    for i in range(k):
        for j in range(i + 1, k):
            total = total + F.mse_loss(flat[i], flat[j])
            n += 1
    return -total / n
