"""Trunk utilities: run the Boltz2 trunk with ConforNet injection.

The key idea (from ConforNets, Lee et al. 2025) is:
  1. Run all recycling iterations under torch.no_grad() *except* the last.
  2. In the last iteration, after computing z (post-MSA, pre-Pairformer),
     detach z and apply the ConforNet affine transform.
  3. Run the Pairformer with gradients flowing only through the ConforNet
     parameters → enables efficient optimization of 16 K params.

For Boltz2 the injection point is between lines 475 and 483 of boltz2.py:
  z = z + msa_module(...)          ← last additive contribution
  ──── ConforNet(z) injected here ────
  s, z = pairformer_module(s, z, ...)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from boltz_confornets.confornet import ConforNet


# ---------------------------------------------------------------------------
# Single ConforNet
# ---------------------------------------------------------------------------

def run_trunk_with_confornet(
    model: nn.Module,
    feats: dict[str, Tensor],
    confornet: ConforNet | None = None,
    recycling_steps: int = 3,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the Boltz2 trunk with a ConforNet injected before the Pairformer.

    All recycling iterations except the last run under no_grad.
    In the final iteration the ConforNet is applied to z, then the
    Pairformer runs with gradients (so we can back-prop into the ConforNet).

    Returns
    -------
    s_inputs, s, z, relative_position_encoding
    """
    # --- Input embeddings (shared, frozen) --------------------------------
    with torch.no_grad():
        s_inputs = model.input_embedder(feats)
        s_init = model.s_init(s_inputs)

        z_init = (
            model.z_init_1(s_inputs)[:, :, None]
            + model.z_init_2(s_inputs)[:, None, :]
        )
        relative_position_encoding = model.rel_pos(feats)
        z_init = z_init + relative_position_encoding
        z_init = z_init + model.token_bonds(feats["token_bonds"].float())
        if model.bond_type_feature:
            z_init = z_init + model.token_bonds_type(feats["type_bonds"].long())
        z_init = z_init + model.contact_conditioning(feats)

        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)

        # Determine compiled vs uncompiled modules
        def _pairformer(m):
            return m.pairformer_module._orig_mod if (m.is_pairformer_compiled and not m.training) else m.pairformer_module
        def _msa(m):
            return m.msa_module._orig_mod if (m.is_msa_compiled and not m.training) else m.msa_module
        def _template(m):
            return m.template_module._orig_mod if (m.is_template_compiled and not m.training) else m.template_module

        use_kernels = model.use_kernels

        # --- Recycling: all but last iteration (fully frozen) ----------------
        for i in range(recycling_steps):
            s = s_init + model.s_recycle(model.s_norm(s))
            z = z_init + model.z_recycle(model.z_norm(z))

            if model.use_templates:
                z = z + _template(model)(z, feats, pair_mask, use_kernels=use_kernels)

            z = z + _msa(model)(z, s_inputs, feats, use_kernels=use_kernels)

            s, z = _pairformer(model)(s, z, mask=mask, pair_mask=pair_mask, use_kernels=use_kernels)

        # --- Last iteration: pre-Pairformer (frozen) -------------------------
        s = s_init + model.s_recycle(model.s_norm(s))
        z = z_init + model.z_recycle(model.z_norm(z))

        if model.use_templates:
            z = z + _template(model)(z, feats, pair_mask, use_kernels=use_kernels)

        z = z + _msa(model)(z, s_inputs, feats, use_kernels=use_kernels)

    # --- Detach & apply ConforNet (with grad) --------------------------------
    s = s.detach()
    z = z.detach()
    s_inputs_detached = s_inputs.detach()

    if confornet is not None:
        z = confornet(z)

    # --- Pairformer (with gradients flowing through ConforNet) ----------------
    pairformer = _pairformer(model)
    s, z = pairformer(s, z, mask=mask, pair_mask=pair_mask, use_kernels=use_kernels)

    return s_inputs_detached, s, z, relative_position_encoding.detach()


# ---------------------------------------------------------------------------
# Batched k-ConforNet (all k share the same frozen trunk, differ at ConforNet)
# ---------------------------------------------------------------------------

def run_batched_trunk_k_confornets(
    model: nn.Module,
    feats: dict[str, Tensor],
    confornets: list[ConforNet],
    recycling_steps: int = 3,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the trunk once, apply k ConforNets, batch them through the Pairformer.

    Returns
    -------
    s_inputs : (k, N, token_s)
    s        : (k, N, token_s)
    z        : (k, N, N, token_z)
    rel_pos  : (1, N, N, token_z)  — shared
    """
    k = len(confornets)

    # Run shared trunk (frozen)
    with torch.no_grad():
        s_inputs = model.input_embedder(feats)
        s_init = model.s_init(s_inputs)

        z_init = (
            model.z_init_1(s_inputs)[:, :, None]
            + model.z_init_2(s_inputs)[:, None, :]
        )
        relative_position_encoding = model.rel_pos(feats)
        z_init = z_init + relative_position_encoding
        z_init = z_init + model.token_bonds(feats["token_bonds"].float())
        if model.bond_type_feature:
            z_init = z_init + model.token_bonds_type(feats["type_bonds"].long())
        z_init = z_init + model.contact_conditioning(feats)

        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)

        def _pairformer(m):
            return m.pairformer_module._orig_mod if (m.is_pairformer_compiled and not m.training) else m.pairformer_module
        def _msa(m):
            return m.msa_module._orig_mod if (m.is_msa_compiled and not m.training) else m.msa_module
        def _template(m):
            return m.template_module._orig_mod if (m.is_template_compiled and not m.training) else m.template_module

        use_kernels = model.use_kernels

        for i in range(recycling_steps):
            s = s_init + model.s_recycle(model.s_norm(s))
            z = z_init + model.z_recycle(model.z_norm(z))
            if model.use_templates:
                z = z + _template(model)(z, feats, pair_mask, use_kernels=use_kernels)
            z = z + _msa(model)(z, s_inputs, feats, use_kernels=use_kernels)
            s, z = _pairformer(model)(s, z, mask=mask, pair_mask=pair_mask, use_kernels=use_kernels)

        # Last recycle pre-Pairformer
        s = s_init + model.s_recycle(model.s_norm(s))
        z = z_init + model.z_recycle(model.z_norm(z))
        if model.use_templates:
            z = z + _template(model)(z, feats, pair_mask, use_kernels=use_kernels)
        z = z + _msa(model)(z, s_inputs, feats, use_kernels=use_kernels)

    z = z.detach()
    s = s.detach()
    s_inputs = s_inputs.detach()
    mask = mask.detach()
    pair_mask = pair_mask.detach()

    # Apply k ConforNets independently → stack along batch dim
    z_list = [cn(z) for cn in confornets]
    z_batched = torch.cat(z_list, dim=0)                   # (k, N, N, c_z)
    s_batched = s.expand(k, -1, -1)                        # (k, N, c_s)
    mask_batched = mask.expand(k, -1)
    pair_mask_batched = pair_mask.expand(k, -1, -1)

    # Batched Pairformer
    pairformer = _pairformer(model)
    s_batched, z_batched = pairformer(
        s_batched, z_batched,
        mask=mask_batched, pair_mask=pair_mask_batched,
        use_kernels=use_kernels,
    )

    s_inputs_batched = s_inputs.expand(k, -1, -1)
    return s_inputs_batched, s_batched, z_batched, relative_position_encoding.detach()
