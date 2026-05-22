"""Diversity training: jointly optimize k ConforNets to produce maximally
diverse protein-ligand structures from a frozen Boltz2 model.

Usage
-----
>>> from boltz_confornets.diversity import DiversityTrainer, DiversityConfig
>>> trainer = DiversityTrainer(model, device, DiversityConfig(k=2))
>>> trainer.train(feats)                 # optimize ConforNets
>>> results = trainer.generate(feats)    # full diffusion rollout per ConforNet
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from boltz_confornets.confornet import ConforNet
from boltz_confornets.losses import pairwise_coord_mse, pairwise_distogram_cdf_mse
from boltz_confornets.trunk import run_batched_trunk_k_confornets, run_trunk_with_confornet

logger = logging.getLogger(__name__)


class Objective(str, Enum):
    DIST_CDF_MSE = "dist_cdf_mse"
    COORD_MSE = "coord_mse"


@dataclass
class DiversityConfig:
    """Configuration for diversity training."""
    k: int = 2                          # number of ConforNets
    max_steps: int = 20                 # optimization steps
    lr: float = 1e-3                    # Adam learning rate
    lr_halve_every: int = 5             # halve LR every N steps
    grad_clip: float = 10.0             # gradient clipping norm
    init_noise_std: float = 0.01        # symmetry-breaking noise on W, b
    objective: Objective = Objective.DIST_CDF_MSE
    recycling_steps: int = 3            # Boltz2 recycling iterations
    # Full rollout settings
    num_samples_per_confornet: int = 5  # diffusion samples per ConforNet
    sampling_steps: int = 200           # diffusion denoising steps
    save_steps: list[int] = field(default_factory=lambda: [5, 10, 15, 20])


class KConforNetManager:
    """Manages k ConforNets with a shared optimizer."""

    def __init__(self, k: int, c_z: int, device: torch.device,
                 lr: float, grad_clip: float = 10.0,
                 init_noise_std: float = 0.01):
        self.k = k
        self.grad_clip = grad_clip
        self.confornets: list[ConforNet] = []

        for _ in range(k):
            cn = ConforNet(c_z).to(device)
            cn.reset_to_identity()
            # Break symmetry with small noise
            with torch.no_grad():
                cn.W.add_(torch.randn_like(cn.W) * init_noise_std)
                cn.b.add_(torch.randn_like(cn.b) * init_noise_std)
            for p in cn.parameters():
                p.requires_grad_(True)
            self.confornets.append(cn)

        all_params = [p for cn in self.confornets for p in cn.parameters()]
        self.optimizer = torch.optim.Adam(all_params, lr=lr)

    def step(self, loss: Tensor) -> None:
        self.optimizer.zero_grad()
        loss.backward()
        for cn in self.confornets:
            torch.nn.utils.clip_grad_norm_(cn.parameters(), self.grad_clip)
        self.optimizer.step()

    def halve_lr(self) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] /= 2.0

    @property
    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


class DiversityTrainer:
    """End-to-end diversity training + sampling for Boltz2 + ConforNets.

    Parameters
    ----------
    model : nn.Module
        A loaded Boltz2 model (frozen, eval mode).
    device : torch.device
        GPU device.
    config : DiversityConfig
        Training hyperparameters.
    """

    def __init__(self, model: nn.Module, device: torch.device,
                 config: DiversityConfig | None = None):
        self.model = model
        self.device = device
        self.config = config or DiversityConfig()

        # Freeze the base model
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        # token_z dimension from model
        self.c_z = model.z_init_1.out_features  # 128 for Boltz2

        self.manager: KConforNetManager | None = None
        self.loss_history: list[dict] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, feats: dict[str, Tensor]) -> list[dict]:
        """Run diversity optimization on a single input.

        Parameters
        ----------
        feats : dict
            Boltz2 feature dict (as produced by the data pipeline).

        Returns
        -------
        list[dict]
            Per-step metrics.
        """
        cfg = self.config
        self.manager = KConforNetManager(
            k=cfg.k, c_z=self.c_z, device=self.device,
            lr=cfg.lr, grad_clip=cfg.grad_clip,
            init_noise_std=cfg.init_noise_std,
        )
        self.loss_history = []

        for step in range(cfg.max_steps):
            loss_val, metrics = self._training_step(feats, step)

            if step > 0 and step % cfg.lr_halve_every == 0:
                self.manager.halve_lr()

            self.loss_history.append(metrics)

            if step % 5 == 0 or step == cfg.max_steps - 1:
                logger.info(
                    f"Step {step:3d} | loss={metrics['loss']:.6f} | "
                    f"diversity={metrics['diversity']:.6f} | lr={metrics['lr']:.2e}"
                )

        return self.loss_history

    def _training_step(self, feats: dict[str, Tensor], step: int) -> tuple[float, dict]:
        cfg = self.config
        mgr = self.manager

        # Run batched trunk with k ConforNets
        s_inputs, s, z, rel_pos = run_batched_trunk_k_confornets(
            self.model, feats, mgr.confornets, recycling_steps=cfg.recycling_steps
        )

        if cfg.objective == Objective.DIST_CDF_MSE:
            # Get distogram predictions from each ConforNet's z
            distogram_logits = self.model.distogram_module(z)  # (k, N, N, n_dg, n_bins)
            loss = pairwise_distogram_cdf_mse(distogram_logits)

        elif cfg.objective == Objective.COORD_MSE:
            # 1-step diffusion mini-rollout for coordinate-based diversity
            diff_cond = self.model.diffusion_conditioning(
                s_trunk=s, z_trunk=z,
                relative_position_encoding=rel_pos.expand(cfg.k, -1, -1, -1),
                feats=self._expand_feats(feats, cfg.k),
            )
            dc = {
                "q": diff_cond[0], "c": diff_cond[1], "to_keys": diff_cond[2],
                "atom_enc_bias": diff_cond[3], "atom_dec_bias": diff_cond[4],
                "token_trans_bias": diff_cond[5],
            }
            with torch.autocast("cuda", enabled=False):
                struct = self.model.structure_module.sample(
                    s_trunk=s.float(), s_inputs=s_inputs.float(),
                    feats=self._expand_feats(feats, cfg.k),
                    num_sampling_steps=1,
                    atom_mask=feats["atom_pad_mask"].float().expand(cfg.k, -1),
                    multiplicity=1,
                    diffusion_conditioning=dc,
                )
            coords = struct["sample_atom_coords"]  # (k, N_atoms, 3)
            loss = pairwise_coord_mse(coords)
        else:
            raise ValueError(f"Unknown objective: {cfg.objective}")

        mgr.step(loss)

        return loss.item(), {
            "step": step,
            "loss": loss.item(),
            "diversity": -loss.item(),
            "lr": mgr.lr,
        }

    # ------------------------------------------------------------------
    # Generation (full diffusion rollout)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        feats: dict[str, Tensor],
        sampling_steps: int | None = None,
        num_samples: int | None = None,
    ) -> list[dict]:
        """Generate diverse structures using each trained ConforNet.

        Parameters
        ----------
        feats : dict
            Boltz2 feature dict.
        sampling_steps : int, optional
            Diffusion steps (default from config).
        num_samples : int, optional
            Samples per ConforNet (default from config).

        Returns
        -------
        list[dict]
            One dict per ConforNet, each with keys:
              - "coords": Tensor (num_samples, N_atoms, 3)
              - "confornet_idx": int
              - "confornet_state": dict (state_dict)
        """
        cfg = self.config
        sampling_steps = sampling_steps or cfg.sampling_steps
        num_samples = num_samples or cfg.num_samples_per_confornet

        if self.manager is None:
            raise RuntimeError("Must call train() before generate()")

        results = []
        for idx, cn in enumerate(self.manager.confornets):
            logger.info(f"Generating {num_samples} samples for ConforNet {idx}...")

            s_inputs, s, z, rel_pos = run_trunk_with_confornet(
                self.model, feats, confornet=cn,
                recycling_steps=cfg.recycling_steps,
            )

            # Diffusion conditioning
            diff_cond = self.model.diffusion_conditioning(
                s_trunk=s, z_trunk=z,
                relative_position_encoding=rel_pos,
                feats=feats,
            )
            dc = {
                "q": diff_cond[0], "c": diff_cond[1], "to_keys": diff_cond[2],
                "atom_enc_bias": diff_cond[3], "atom_dec_bias": diff_cond[4],
                "token_trans_bias": diff_cond[5],
            }

            with torch.autocast("cuda", enabled=False):
                struct = self.model.structure_module.sample(
                    s_trunk=s.float(),
                    s_inputs=s_inputs.float(),
                    feats=feats,
                    num_sampling_steps=sampling_steps,
                    atom_mask=feats["atom_pad_mask"].float(),
                    multiplicity=num_samples,
                    diffusion_conditioning=dc,
                )

            results.append({
                "coords": struct["sample_atom_coords"],  # (num_samples, N_atoms, 3)
                "confornet_idx": idx,
                "confornet_state": cn.state_dict(),
            })

        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _expand_feats(feats: dict[str, Tensor], k: int) -> dict[str, Tensor]:
        """Expand batch-dim-1 features to batch size k."""
        expanded = {}
        for key, val in feats.items():
            if isinstance(val, Tensor) and val.dim() > 0 and val.shape[0] == 1:
                expanded[key] = val.expand(k, *[-1] * (val.dim() - 1))
            else:
                expanded[key] = val
        return expanded
