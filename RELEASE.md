# Release provenance

Prepared on 2026-11-13 from the local `dppo-debug` branch and the remote working tree supplied for comparison.

| Source | Revision | Decision |
|---|---|---|
| Local | `f87eaef6a58587a7b490d90da69ccc8b8a5fca2e` | Newest committed source; extraction base |
| Remote `release/2.3.0` | `39d773cfe759eda104c3c6d9108fd3346a7d6fa0` | Ancestor of local; compared its uncommitted patch separately |
| Upstream IsaacLab | `5c2ec81cb17532d32f7922dd7fcaae40d123b71a` | Separate, unmodified runtime dependency |

The remote DPPO fixes were already present in the newer local commits. Its remaining changes concerned DPPO experiments, recording, and environment-specific ignores. FastTD3 and both benchmark environment implementations had no additional remote edits to merge. The remote supplied the missing eight AnyTask task definitions and binary assets. The inactive second peach task was removed; the eight active tasks retain their original ordering and success/randomization functions.

The release moves project code out of IsaacLab, removes baseline and visuomotor training paths, makes asset paths independent of the working directory, and replaces artifact-service loading with two local TorchScript priors. AnyTask's 24-second gripper event uses upstream interval semantics: released episodes are at most 40 seconds, so it still fires at most once per episode. No core EventManager patch is required.

The prior sidecars record immutable source checkpoint identifiers, SHA-256 hashes, inference shapes, and measured export parity. CPU outputs matched exactly for batches 1, 3 and 8. Maximum GPU absolute errors were `4.1e-6` for AnyTask and `1.2e-5` for AutoMate, with TF32 disabled during comparison.

The AutoMate release scope is the eight assembly pairs supported by the supplied experiment code and prior configuration: `00032`, `00081`, `00175`, `00308`, `00506`, `00581`, `00703`, and `00783`.

The selected AnyTask asset bundle contains 40 files (28.6 MB compressed). Two author-specific absolute drawer texture paths are rewritten to relative paths in the bundle. The original assets are unchanged. The drawer and bowl scenes were also tested from an extracted bundle at a new location.

Validation used Linux, NVIDIA A40 GPUs, Isaac Sim 5.1, the unmodified upstream IsaacLab revision above, and PyTorch 2.7.0+cu128:

| Check | Result |
|---|---|
| CPU release tests | 6 passed |
| AnyTask simulation with exported prior | All 8 tasks; 2 environments, 4 action chunks each |
| AutoMate simulation with exported prior | All 8 supplied pairs; 2 environments, 4 action chunks each |
| Relocated AnyTask asset bundle | Drawer and bowl scenes passed |
| AnyTask learner | 14 iterations, including actor/critic updates and checkpoint export |
| AutoMate learner | 14 iterations with compilation and mixed precision enabled; actor/critic updates and checkpoint export |
| AnyTask checkpoint evaluation | Completed exactly 3 full episodes with automatic resets |
| AutoMate checkpoint evaluation | Completed 2 full episodes; loaded a checkpoint trained with 2 environments into 1 environment |
| Prior inference from the built wheel | Both priors loaded and ran without the training repository |
| Exported steering actors | Both benchmarks; CPU/CUDA inference at batches 1 and 3; finite checkpoint tensors |

Release fixes capture success before automatic resets, reset only the requested AnyTask environments, and stop accumulating rewards after a reset within an action chunk. Evaluation freezes observation normalization. Timeout bootstrapping is disabled because IsaacLab returns post-reset observations rather than terminal observations. AutoMate disassembly collection and dense/imitation reward code are removed; the released reward remains sparse success.

AutoMate downloads use unique temporary directories, so concurrent assembly jobs cannot overwrite each other's `plug.obj` files.

Simulation smoke tests check scene loading, prior observations, action execution, and finite rewards. Short learner checks verify optimization and checkpoint generation. These checks do not constitute a rerun of the paper's full training sweeps or success-rate tables.
