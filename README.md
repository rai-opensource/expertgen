# ExpertGen

Code for **[ExpertGen: Scalable Sim-to-Real Expert Policy Learning from Imperfect Behavior Priors](https://arxiv.org/abs/2603.15956)**.

ExpertGen learns a FastTD3 policy that selects the initial noise of a **frozen state-based diffusion policy**, using sparse task success rewards. This release contains the AutoMate assembly environments, the eight selected AnyTask environments, training and evaluation, and exported diffusion priors. Visuomotor training, DAgger, experimental baselines, and the IsaacLab source tree are excluded.

```text
expertgen/
  envs/automate/       AutoMate simulation and control
  envs/anytask/        Selected AnyTask simulation and task definitions
  rl/                 FastTD3 steering
  data/               Task configurations and assembly embeddings
  priors.py           PyTorch-only frozen diffusion inference
  run.py              Train, evaluate, and smoke-test
checkpoints/          Self-contained diffusion priors and export metadata
tools/                Export and validation utilities
```

## Installation

Use Linux, an NVIDIA GPU, **Isaac Sim 5.1**, and Python 3.11. IsaacLab is a separate, unmodified installation. The release is tested against the upstream IsaacLab 2.3.1 revision below; no ExpertGen files or patches belong inside it.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab checkout 5c2ec81cb17532d32f7922dd7fcaae40d123b71a
export ISAACLAB_PATH="$(cd ../IsaacLab && pwd)"
```

Install Isaac Sim using IsaacLab's installation instructions and configure its interpreter (`isaaclab.sh -p`). Then, from this repository:

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p -m pip install \
  -e "$ISAACLAB_PATH/source/isaaclab" \
  -e "$ISAACLAB_PATH/source/isaaclab_assets"
"$ISAACLAB_PATH/isaaclab.sh" -p -m pip install -e '.[test]'
```

The tested Python package versions are recorded in `requirements-tested.txt`. Install into the simulator's environment; this package does not install Isaac Sim itself.

## Assets and checkpoints

The two supplied priors, `checkpoints/anytask.pt` and `checkpoints/automate.pt`, include the encoder, normalization, deterministic DDIM sampler, and action unnormalization. They load with PyTorch alone. Training and evaluation do not access W&B or import the visuomotor repository. Their JSON sidecars record provenance and CPU/GPU export comparisons.

AutoMate uses the NVIDIA asset server configured by IsaacLab. To use a local mirror, set `EXPERTGEN_AUTOMATE_ASSETS` to the `AutoMate` directory containing `franka_mimic.usd`, `plug_grasps.json`, `disassembly_dist.json`, and the assembly subdirectories.

AnyTask's selected binary assets are included in `assets/anytask.tar.gz`. Extract the bundle before running AnyTask:

```bash
mkdir -p assets
tar -xzf assets/anytask.tar.gz -C assets
export EXPERTGEN_ASSET_ROOT="$(pwd)/assets"
```

The resulting layout is `assets/anytask/assets/{usd,ycb_fixed_v2,...}`. An existing AnyTask asset installation can also be used: set `EXPERTGEN_ASSET_ROOT` to the directory containing `anytask/`. Paths are resolved independently of the launch directory. To create the small bundle from the original assets:

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p tools/package_anytask_assets.py \
  --source /path/to/anytask/assets --output assets/anytask.tar.gz --headless
```

## Benchmarks

AnyTask uses the original task indices, which differ from the paper's table order:

| Index | Task |
|---|---|
| 0 | Lift banana |
| 1 | Lift brick |
| 2 | Open drawer |
| 3 | Stack banana on can |
| 4 | Lift peach |
| 5 | Put object in closed drawer |
| 6 | Push pear to center |
| 7 | Place strawberry in bowl |

The supplied AutoMate prior covers `00032`, `00081`, `00175`, `00308`, `00506`, `00581`, `00703`, and `00783`. These are the eight pairs present in the experiment code and checkpoint configuration. Other AutoMate IDs require matching assets and prior coverage.

## Train

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p -m expertgen.run \
  --benchmark anytask --task 0 --prior checkpoints/anytask.pt \
  --num-envs 1024 --iterations 100000 --headless --output outputs/anytask-0

"$ISAACLAB_PATH/isaaclab.sh" -p -m expertgen.run \
  --benchmark automate --task 00175 --prior checkpoints/automate.pt \
  --num-envs 256 --iterations 100000 --headless --output outputs/automate-00175
```

Both priors predict 16 controls; the default executes the first 8 before selecting new noise. Adjust with `--action-horizon` and `--skip-steps`. Replay capacity is in **vector environment steps**, so memory grows with `--num-envs`; reduce `--buffer-size` and `--batch-size` for smaller GPUs. `--no-compile` and `--no-amp` are useful for debugging. Logging is local by default; install `.[logging]` and pass `--wandb` to use your configured W&B account.

Checkpoints are written to `<output>/nn/`, including `final.pt` and an exported steering actor. `--checkpoint` loads an actor for evaluation, rather than claiming to restore replay and optimizer state for exact training continuation.

## Evaluate

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p -m expertgen.run \
  --benchmark anytask --task 0 --prior checkpoints/anytask.pt \
  --mode eval --checkpoint outputs/anytask-0/nn/final.pt \
  --num-envs 1024 --episodes 1024 --headless --output outputs/eval-anytask-0

"$ISAACLAB_PATH/isaaclab.sh" -p -m expertgen.run \
  --benchmark automate --task 00175 --prior checkpoints/automate.pt \
  --mode eval --base-policy --num-envs 256 --episodes 256 \
  --headless --output outputs/eval-automate-base
```

`--base-policy` evaluates the unsteered prior with Gaussian noise. Evaluation writes `result.json` with the exact episode count, successes, seed, and success rate. Episodes that reset partway through an action chunk stop accumulating that chunk's reward; success is captured before automatic reset. Timeout bootstrapping is disabled for the finite-horizon sparse benchmark runs.

## Validation and export

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$ISAACLAB_PATH/isaaclab.sh" -p -m pytest tests -q
"$ISAACLAB_PATH/isaaclab.sh" -p tools/smoke_benchmarks.py \
  --benchmark anytask --prior checkpoints/anytask.pt --headless
"$ISAACLAB_PATH/isaaclab.sh" -p tools/smoke_benchmarks.py \
  --benchmark automate --prior checkpoints/automate.pt --headless
```

To export another prior, run the following **once in its original visuomotor training environment**. This is an authoring tool, not a runtime dependency:

```bash
python tools/export_prior.py --checkpoint /path/to/model.ckpt \
  --output checkpoints/new-prior.pt --source 'checkpoint version or identifier'
```

The exporter checks multiple batch sizes against the original policy before saving. See `RELEASE.md` for the source comparison and validation record.

## Citation

```bibtex
@article{xu2026expertgen,
  title={ExpertGen: Scalable Sim-to-Real Expert Policy Learning from Imperfect Behavior Priors},
  author={Xu, Zifan and Gong, Ran and Minniti, Maria Vittoria and Sivakumar, Kausik
          and Gundogdu, Ahmet Salih and Rosen, Eric and Yan, Riedana and Kusnur, Tushar
          and Wang, Zixing and Deng, Di and Stone, Peter and Zhang, Xiaohan and Schmeckpeper, Karl},
  journal={arXiv preprint arXiv:2603.15956},
  year={2026}
}
```

Original third-party notices are retained; see `THIRD_PARTY.md`.
