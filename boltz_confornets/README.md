# Boltz2 + ConforNets: Diverse Protein-Ligand Structure Prediction

Adaptation of [ConforNets](https://arxiv.org/abs/2604.18559) (Lee et al., 2025)
for the [Boltz2](https://github.com/jwohlwend/boltz) structure prediction model,
targeting diverse protein-small molecule binding poses across different pockets.

## Core Idea

Structure prediction models like AlphaFold3/Boltz2 produce narrow conformational
diversity because they collapse onto the dominant mode in their pair representation.
ConforNets showed that a **channel-wise affine transform** `z' = z @ W^T + b`
applied to the **pre-Pairformer pair latents** (with only 16,512 trainable parameters)
can steer the model toward alternative conformations while the downstream Pairformer
and diffusion module guarantee physically valid outputs.

We apply this to Boltz2 for **protein-ligand complexes**, where diversity means:
- Different binding **poses** for the same ligand
- Binding in different **pockets** (cryptic sites, allosteric sites)
- Alternative protein **conformations** that expose new binding sites

## Architecture

```
Input → InputEmbedder → s_inputs (B, N, 384)
                       → z_init  (B, N, N, 128)  [outer sum + rel_pos + bonds]

Recycling loop (frozen, no_grad):
  z = z_init + z_recycle(z_norm(z))
  z = z + template_module(z, ...)
  z = z + msa_module(z, s_inputs, ...)

  ┌──────────────────────────────────────┐
  │  z = ConforNet_i(z)                  │  ← INJECTION POINT
  │  z' = z @ W_i^T + b_i               │     16,512 trainable params
  │  (identity-initialized + noise)      │     per ConforNet
  └──────────────────────────────────────┘

  s, z = Pairformer(s, z)  ← gradients flow through here

Distogram → diversity loss (CDF MSE or coord MSE)
Diffusion module → 3D coordinates
```

## Files

| File | Description |
|------|-------------|
| `confornet.py` | The ConforNet module (affine transform, 16,512 params) |
| `trunk.py` | Boltz2 trunk execution with ConforNet injection |
| `losses.py` | Diversity objectives (distogram CDF MSE, coordinate MSE) |
| `diversity.py` | `DiversityTrainer` — end-to-end training + generation |
| `predict.py` | CLI script for diverse prediction |

## Usage

### Quick Start (Python API)

```python
from boltz_confornets.predict import load_boltz2_model
from boltz_confornets.diversity import DiversityTrainer, DiversityConfig, Objective

# Load frozen Boltz2
model = load_boltz2_model(device="cuda")

# Configure diversity training
config = DiversityConfig(
    k=3,                                    # 3 ConforNets → 3 diverse states
    max_steps=20,                           # optimization steps (~40 GPU sec)
    lr=1e-3,                                # Adam LR, halved every 5 steps
    objective=Objective.DIST_CDF_MSE,       # fast, no diffusion needed
    num_samples_per_confornet=5,            # 5 samples per ConforNet
    sampling_steps=200,                     # full diffusion rollout
)

trainer = DiversityTrainer(model, torch.device("cuda"), config)

# feats = ... (from Boltz2 data pipeline)
loss_history = trainer.train(feats)         # ~40 GPU seconds
results = trainer.generate(feats)           # full rollout per ConforNet

# results[i]["coords"] → (5, N_atoms, 3) diverse structures
```

### Command Line

```bash
python boltz_confornets/predict.py \
    --input my_complex.yaml \
    --out_dir ./diverse_results \
    --k 3 \
    --max_steps 20 \
    --objective dist_cdf_mse \
    --num_samples 5 \
    --sampling_steps 200
```

### Input Format

Same as Boltz2 — YAML files with protein sequences and ligand SMILES:

```yaml
version: 1
sequences:
  - protein:
      id: A
      sequence: MKTLLLTLVVV...
  - ligand:
      id: B
      smiles: CC(=O)Oc1ccccc1C(=O)O
```

## Design Decisions

### Why pre-Pairformer pair latents?

The ConforNets paper tested four injection points and found that only the
pre-Pairformer pair representation (`z`) produces stable, diverse conformations.
Post-Pairformer injection or single-representation injection leads to instability.
The Pairformer acts as a "decoder" that maps perturbed latents onto the manifold
of valid protein geometries.

### Why distogram CDF MSE over coordinate MSE?

- **Distogram CDF MSE**: No diffusion rollout needed during training → ~10x faster.
  Maximizes divergence between predicted distance distributions.
- **Coordinate MSE**: Requires 1-step mini-rollout but captures 3D diversity directly.
  Better for localized changes (e.g., cryptic pockets).

For protein-ligand diversity, `dist_cdf_mse` is recommended as default since it
captures changes in inter-residue contacts including protein-ligand contacts.

### Parameter efficiency

Each ConforNet has only **16,512 parameters** (128² + 128), vs. Boltz2's ~600M+.
The base model is completely frozen. Training is essentially "test-time optimization"
of a tiny adapter — similar in spirit to LoRA but even more constrained.

## Relation to Original ConforNets

| Aspect | ConforNets (OF3) | This work (Boltz2) |
|--------|-----------------|-------------------|
| Base model | OpenFold3 | Boltz2 |
| Pair dim (c_z) | 128 | 128 |
| Params/ConforNet | 16,512 | 16,512 |
| Injection point | Pre-Pairformer z | Pre-Pairformer z |
| Objectives | Coord MSE, CDF MSE | Coord MSE, CDF MSE |
| Target | Protein conformations | Protein-ligand poses |
| Diffusion | DDIM | EDM (Karras) |
| Recycling | 10 cycles | 3 cycles (Boltz2 default) |

## References

- Lee, M. et al. (2025). ConforNets: Latents-Based Conformational Control in OpenFold3.
  [arXiv:2604.18559](https://arxiv.org/abs/2604.18559)
- Wohlwend, J. et al. (2025). Boltz-2: Exploring the Frontiers of Biomolecular Structure Prediction.
  [GitHub](https://github.com/jwohlwend/boltz)
