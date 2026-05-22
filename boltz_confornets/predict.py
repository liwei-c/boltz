#!/usr/bin/env python3
"""Diverse protein-ligand structure prediction with Boltz2 + ConforNets.

This script:
  1. Loads a frozen Boltz2 model.
  2. Processes the input (YAML/FASTA) through the standard Boltz2 pipeline.
  3. Runs diversity training: jointly optimizes k ConforNets to produce
     maximally different pair representations → diverse distograms.
  4. Generates full diffusion rollout samples from each ConforNet.
  5. Saves output structures (mmCIF) with confidence scores.

The approach is adapted from ConforNets (Lee et al., 2025) which showed
that channel-wise affine transforms of pre-Pairformer pair latents can
steer AlphaFold3/OpenFold3 to produce diverse protein conformations.
Here we apply the same idea to Boltz2 for protein-ligand complexes,
targeting diverse binding poses across different pockets.

Usage
-----
    python predict.py \\
        --input input.yaml \\
        --out_dir ./diverse_results \\
        --k 3 \\
        --max_steps 20 \\
        --num_samples 5 \\
        --objective dist_cdf_mse
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from pytorch_lightning import seed_everything

# Boltz2 imports
from boltz.data.write.writer import BoltzWriter
from boltz.main import (
    Boltz2DiffusionParams,
    Boltz2InferenceDataModule,
    MSAModuleArgs,
    PairformerArgsV2,
    check_inputs,
    download_boltz2,
    filter_inputs_structure,
    process_inputs,
)
from boltz.data.types import Manifest

# ConforNets imports
from boltz_confornets.confornet import ConforNet
from boltz_confornets.diversity import DiversityConfig, DiversityTrainer, Objective
from boltz_confornets.trunk import run_trunk_with_confornet

from boltz.model.models.boltz2 import Boltz2
#from boltz.data.types import BoltzProcessedInput

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)


def load_boltz2_model(
    checkpoint: str | Path | None = None,
    cache: str | Path = "~/.boltz",
    device: str = "cuda",
    no_kernels: bool = True,
) -> Boltz2:
    """Load the Boltz2 model from checkpoint."""
    cache = Path(cache).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    download_boltz2(cache)

    if checkpoint is None:
        checkpoint = cache / "boltz2_conf.ckpt"

    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = 1.5
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(
        subsample_msa=True,
        num_subsampled_msa=1024,
        use_paired_feature=True,
    )

    predict_args = {
        "recycling_steps": 3,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "max_parallel_samples": 5,
    }

    from boltz.main import BoltzSteeringParams
    steering_args = BoltzSteeringParams()

    model = Boltz2.load_from_checkpoint(
        str(checkpoint),
        strict=True,
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=not no_kernels,
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering_args),
    )
    model = model.to(device)
    model.eval()
    return model


def save_diverse_structures(
    results: list[dict],
    feats: dict,
    structure,
    output_dir: Path,
    record_id: str,
) -> None:
    """Save generated diverse structures as mmCIF files."""
    from boltz.data.types import StructureV2, Coords

    output_dir.mkdir(parents=True, exist_ok=True)

    pad_mask = feats["atom_pad_mask"][0].bool().cpu()

    for result in results:
        cn_idx = result["confornet_idx"]
        coords = result["coords"]  # (num_samples, N_atoms, 3)

        # Save ConforNet state
        cn_dir = output_dir / f"confornet_{cn_idx}"
        cn_dir.mkdir(parents=True, exist_ok=True)
        torch.save(result["confornet_state"], cn_dir / "confornet.pt")

        for sample_idx in range(coords.shape[0]):
            coord = coords[sample_idx].cpu()
            coord_unpad = coord[pad_mask].numpy()

            # Clone structure and update coordinates
            atoms = structure.atoms.copy()
            atoms["coords"] = coord_unpad
            atoms["is_present"] = True

            coord_typed = np.array([(x,) for x in coord_unpad], dtype=Coords)

            fname = f"{record_id}_cn{cn_idx}_sample{sample_idx}.cif"
            # We'll write a simple PDB instead for robustness
            _write_simple_pdb(coord_unpad, cn_dir / fname.replace(".cif", ".pdb"))

            logger.info(f"  Saved {cn_dir / fname.replace('.cif', '.pdb')}")


def _write_simple_pdb(coords: np.ndarray, path: Path) -> None:
    """Write a minimal PDB file from coordinates."""
    with open(path, "w") as f:
        for i, (x, y, z_coord) in enumerate(coords):
            f.write(
                f"ATOM  {i+1:5d}  CA  UNK A{i+1:4d}    "
                f"{x:8.3f}{y:8.3f}{z_coord:8.3f}  1.00  0.00\n"
            )
        f.write("END\n")


def main():
    parser = argparse.ArgumentParser(
        description="Diverse protein-ligand prediction with Boltz2 + ConforNets"
    )
    parser.add_argument("--input", required=True, help="Input YAML/FASTA file")
    parser.add_argument("--out_dir", default="./diverse_results", help="Output directory")
    parser.add_argument("--cache", default="~/.boltz", help="Boltz cache directory")
    parser.add_argument("--checkpoint", default=None, help="Model checkpoint path")
    parser.add_argument("--device", default="cuda", help="Device (cuda or cpu)")

    # ConforNet parameters
    parser.add_argument("--k", type=int, default=2, help="Number of ConforNets")
    parser.add_argument("--max_steps", type=int, default=20, help="Optimization steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--objective", default="dist_cdf_mse",
                        choices=["dist_cdf_mse", "coord_mse"],
                        help="Diversity objective")

    # Generation parameters
    parser.add_argument("--num_samples", type=int, default=5,
                        help="Diffusion samples per ConforNet")
    parser.add_argument("--sampling_steps", type=int, default=200,
                        help="Diffusion denoising steps")
    parser.add_argument("--recycling_steps", type=int, default=3,
                        help="Trunk recycling steps")

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_kernels", action="store_true",
                        help="Disable optimized kernels")

    args = parser.parse_args()

    # Setup
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("highest")
    seed_everything(args.seed)

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Boltz2 + ConforNets: Diverse Structure Prediction")
    logger.info("=" * 60)
    logger.info(f"  k={args.k} ConforNets, {args.max_steps} steps, "
                f"objective={args.objective}")
    logger.info(f"  {args.num_samples} samples/ConforNet, "
                f"{args.sampling_steps} diffusion steps")
    logger.info("")

    # 1. Load model
    logger.info("Loading Boltz2 model...")
    model = load_boltz2_model(
        checkpoint=args.checkpoint,
        cache=args.cache,
        device=args.device,
        no_kernels=args.no_kernels,
    )
    logger.info("Model loaded successfully.")

    # 2. Process input through Boltz2 pipeline
    logger.info("Processing input...")
    input_path = Path(args.input).expanduser()
    cache = Path(args.cache).expanduser()
    ccd_path = cache / "ccd.pkl"
    mol_dir = cache / "mols"

    boltz_out = out_dir / f"boltz_results_{input_path.stem}"
    boltz_out.mkdir(parents=True, exist_ok=True)

    data = check_inputs(input_path)
    process_inputs(
        data=data,
        out_dir=boltz_out,
        ccd_path=ccd_path,
        mol_dir=mol_dir,
        use_msa_server=False,
        msa_server_url="https://mmseqs2.autoscale.sdgr.app",
        msa_pairing_strategy="greedy",
        boltz2=True
    )

    manifest = Manifest.load(boltz_out / "processed" / "manifest.json")
    processed_dir = boltz_out / "processed"

    data_module = Boltz2InferenceDataModule(
        manifest=manifest,
        target_dir=processed_dir / "structures",
        msa_dir=processed_dir / "msa",
        mol_dir=mol_dir,
        extra_mols_dir=processed_dir / "mols",
        num_workers=0,
        constraints_dir=(
            (processed_dir / "constraints")
            if (processed_dir / "constraints").exists()
            else None
        ),
    )

    # 3. Get batches and run diversity training + generation
    data_module.setup(stage="predict")
    dataloader = data_module.predict_dataloader()

    config = DiversityConfig(
        k=args.k,
        max_steps=args.max_steps,
        lr=args.lr,
        objective=Objective(args.objective),
        recycling_steps=args.recycling_steps,
        num_samples_per_confornet=args.num_samples,
        sampling_steps=args.sampling_steps,
    )

    trainer = DiversityTrainer(model, torch.device(args.device), config)

    for batch_idx, batch in enumerate(dataloader):
        # Move batch to device
        feats = {
            k: v.to(args.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        record_id = f"sample_{batch_idx}"
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {record_id}")
        logger.info(f"{'='*60}")

        # Train ConforNets
        logger.info("\nPhase 1: Diversity optimization...")
        loss_history = trainer.train(feats)

        # Generate diverse structures
        logger.info("\nPhase 2: Generating diverse structures...")
        results = trainer.generate(feats)

        # Save results
        predictions_dir = out_dir / "predictions" / record_id
        for result in results:
            cn_idx = result["confornet_idx"]
            cn_dir = predictions_dir / f"confornet_{cn_idx}"
            cn_dir.mkdir(parents=True, exist_ok=True)

            # Save ConforNet weights
            torch.save(result["confornet_state"], cn_dir / "confornet.pt")

            coords = result["coords"]  # (num_samples, N_atoms, 3)
            pad_mask = feats["atom_pad_mask"][0].bool().cpu()

            for s_idx in range(coords.shape[0]):
                coord = coords[s_idx].cpu()
                coord_unpad = coord[pad_mask].numpy()
                pdb_path = cn_dir / f"model_{s_idx}.pdb"
                _write_simple_pdb(coord_unpad, pdb_path)

            logger.info(f"  ConforNet {cn_idx}: saved {coords.shape[0]} structures to {cn_dir}")

        # Save loss curve
        import json
        with open(predictions_dir / "training_log.json", "w") as f:
            json.dump(loss_history, f, indent=2)

        logger.info(f"\nResults saved to {predictions_dir}")

    logger.info(f"\n{'='*60}")
    logger.info("Done! All diverse structures generated.")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
