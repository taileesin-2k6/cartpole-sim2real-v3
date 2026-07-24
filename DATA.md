# Data availability

## Included in this repository

- Selected low-pass filter contract and its artifact hashes.
- USB command-delay selection and held-out campaigns.
- Selected mass-conditioned actuator TorchScript model, scaler, base model,
  training metrics and manifest.
- Moving-mass and sealed-evaluation contracts.
- Kinematic source manifest and QC summaries.
- Estimator replay summaries.
- Sealed actuator base/candidate summaries and final gate report.
- Human-readable real PID and policy summaries.

These files are included because they are small enough for Git and materially
support the documented engineering claims.

## Not included in Git

- Multi-gigabyte raw actuator logs.
- Full kinematic and force `.npz` datasets.
- Full Isaac replay sample CSV files.
- RSL-RL training logs and TensorBoard events.
- Superseded checkpoints and candidate sweeps.
- Raw real-policy JSONL files that may include device/session metadata.

The omitted files remain part of the private working archive. Their original
paths and hashes, where available, are recorded in the included manifests.

## Publication-grade dataset release

Before making a formal paper claim, publish a separate immutable dataset
release, preferably using Zenodo or another DOI-backed repository:

1. preserve whole-run boundaries and regime labels;
2. include source firmware and acquisition-script hashes;
3. remove device IDs and unrelated personal metadata;
4. retain failed and rejected runs with rejection reasons;
5. publish SHA-256 checksums;
6. include supply condition and moving-mass assumptions;
7. keep the sealed evaluation set separate from training data;
8. assign a dataset-specific license.

Do not move large binaries into ordinary Git history. Use a dataset release or
Git LFS only after estimating bandwidth and storage requirements.

