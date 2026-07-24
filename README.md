# Cartpole Sim2Real V3 — Direct-PWM Control-Oriented Digital Twin

Measurement-driven cartpole sim-to-real pipeline for IsaacLab 2.3.2 and Isaac
Sim 5.1. A feed-forward PPO policy observes encoder-equivalent state and emits
signed 10-bit PWM commands for an ESP32-controlled real cartpole.

This repository is the curated V3 release. It intentionally excludes V0, V2,
V4, caches, multi-gigabyte raw campaigns, and superseded checkpoints.

## Research article

Read the public technical article in either language:

- [English — From Encoder Counts to Direct PWM](https://taileesin-2k6.github.io/)
- [Tiếng Việt — Từ encoder count đến direct PWM](https://taileesin-2k6.github.io/vi/)

## Research status

V3 is an engineering research prototype, not a claim of a perfect physical
replica or a new PPO algorithm.

- Observation estimator parity and discrete timing have executable tests and
  replay evidence.
- The selected mass-conditioned residual actuator improves sealed open-loop
  replay on most metrics.
- Its strict near-zero gate remains failed by `0.001317 N`; PPO use is covered
  by an explicit engineering waiver. The artifact is not described as formally
  promoted.
- `0.348 kg` is a rough moving-mass nominal. `[0.325, 0.360] kg` is an approved
  provisional training support, not a measured distribution.
- Existing real-policy runs are preliminary. A publication-grade repeated real
  evaluation campaign is still required.

Read the full evidence record:

- [V3 control-oriented digital twin research record](docs/research/cartpole_v3_control_oriented_digital_twin_vi.md)
- [Actuator network: real logs to PPO](docs/cartpole-v3-actuator-network-to-ppo-handoff-20260724.md)
- [PPO B-to-F training report](docs/v3_model_b_to_f_training_report_20260716.md)

## Frozen runtime contract

```text
policy action [-1,+1] at 50 Hz
  -> round(action * 910)
  -> signed integer PWM [-910,+910]
  -> discrete command delay at 500 Hz
  -> rail/watchdog safety override
  -> applied PWM
  -> asymmetric base force + bounded residual network
  -> final joint-force clamp [-3.25,+3.25] N
```

Policy observation:

```text
[cart_pos_m,
 pole_angle_rad,
 cart_vel_filtered_m_s,
 pole_vel_filtered_rad_s,
 last_pwm_applied / 1023]
```

Rates and filters:

| Contract | Value |
|---|---:|
| Physics/encoder/actuator rate | `500 Hz` |
| Policy rate | `50 Hz` |
| Physics timestep | `0.002 s` |
| Episode duration | `15 s` |
| Cart velocity filter | `tau = 0.001 s` |
| Pole velocity filter | `tau = 0.004 s` |
| Nominal command delay | provisional `2 ticks = 0.004 s` |
| Delay DR support | `{1,2}` ticks with weights `{0.3125,0.6875}` |

## Repository layout

```text
source/cartpole_sim2real_v3/     IsaacLab ManagerBasedRLEnv task
scripts/v3/                      measurement, dataset, actuator training/replay
scripts/eval_cartpole_v3.py      structured PPO evaluator
cartpole_direct_pwm_v3/          ESP32 firmware
pi/                              Raspberry Pi policy runtime
tests/                           V3 contract tests
artifacts/                       small selected contracts/model artifacts
logs/                            curated command-delay evidence only
runs/                            curated replay summaries only
docs/                            research record and handoffs
assets/cartpole/                 asset metadata; binary USD not redistributed
```

## Requirements

- Ubuntu 22.04 or a compatible Isaac Sim host
- NVIDIA GPU supported by Isaac Sim 5.1
- Isaac Sim 5.1
- IsaacLab 2.3.2
- Python environment supplied by IsaacLab
- Arduino CLI and ESP32 board support for firmware deployment
- Raspberry Pi with Python, PyTorch and `pyserial` for real deployment

Analysis dependencies are listed in
[`requirements-analysis.txt`](requirements-analysis.txt). IsaacLab, Isaac Sim
and their PyTorch build must be installed using their upstream instructions;
they are deliberately not pinned as PyPI dependencies here.

## Setup

Clone beside an IsaacLab checkout, then point the wrapper at it:

```bash
git clone https://github.com/taileesin-2k6/cartpole-sim2real-v3.git
cd cartpole-sim2real-v3

export ISAACLAB_ROOT=/absolute/path/to/IsaacLab
```

The cartpole USD is not redistributed under this project's MIT license. Build
the local asset from the upstream NVIDIA source recorded in
[`assets/cartpole/cartpole.metadata.json`](assets/cartpole/cartpole.metadata.json):

```bash
./isaaclab.sh -p tools/build_local_cartpole_asset.py
```

The generated USD and dependency files are ignored by Git.

Optionally install the local Python package in the active IsaacLab environment:

```bash
./isaaclab.sh -p -m pip install -e .
```

## Selected actuator

The selected simulator-only actuator artifact is:

```text
artifacts/v3_actuator_mass_conditioned_0325_0360/
  window21_k5_limit1p8_weight3/seed_20260801
```

Enable it explicitly:

```bash
export CARTPOLE_V3_ACTUATOR_DIR="$PWD/artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801"
export CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1
export CARTPOLE_V3_ENABLE_COMBINED_DR=1
```

The second variable is intentionally explicit because
`artifact_manifest.json` records `accepted_for_ppo: false`.

## Train PPO

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Cartpole-Sim2Real-v3 \
  --num_envs 10000 \
  --headless
```

Historical experiments also used reward/reset environment variables. For exact
reproduction, use the saved configuration and provenance described in the
research record rather than relying on defaults.

## Evaluate

Inspect evaluator options:

```bash
./isaaclab.sh -p scripts/eval_cartpole_v3.py --help
```

Report broad random evaluation, hard combinations, moving-mass endpoints and
nominal/two-point delay separately. Do not rank checkpoints by reward alone.
The selection order is safety/success, regulation, then smoothness.

## Build and upload ESP32 firmware

Firmware:

```text
cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino
```

Example:

```bash
PORT=$(ls /dev/serial/by-id/* | head -n1)
arduino-cli compile -b esp32:esp32:esp32 cartpole_direct_pwm_v3
arduino-cli upload -b esp32:esp32:esp32 \
  -p "$PORT" cartpole_direct_pwm_v3
```

Verify the board identifier, port and motor direction at low power before
enabling automated motion.

## Run a policy on Raspberry Pi

```bash
python3 pi/real_pwm_policy_runner_v3.py \
  --artifact /path/to/exported_policy_bundle \
  --arm \
  --manual-enable-key \
  --duration-s 60 \
  --max-abs-pwm 910 \
  --start-angle-deg 5 \
  --kill-angle-deg 30 \
  --cart-limit-m 0.18 \
  --raw-log \
  --log-file runs/real/v3_policy.jsonl
```

Real motor tests are hazardous. Keep a physical emergency-stop path available,
remain at the apparatus and verify rail/pole limits before arming.

## Rebuild the actuator dataset and network

The complete protocol, run ranges and commands are documented in
[the actuator handoff](docs/cartpole-v3-actuator-network-to-ppo-handoff-20260724.md).
The short sequence is:

1. commission firmware and logging at PWM zero;
2. collect deadzone, balanced-random, reversal, coast and policy-50Hz regimes;
3. reject faulty/guard-truncated runs;
4. split by whole run;
5. create encoder kinematics and generalized-force labels;
6. train mass-conditioned residual candidates;
7. select using diagnostics;
8. evaluate once on a fresh sealed campaign using exact 500Hz applied-PWM
   replay in Isaac.

Never train on a sealed campaign and continue calling it sealed.

## Tests

Run in the IsaacLab environment:

```bash
./isaaclab.sh -p -m pytest -q tests
```

The release-preparation audit ran the core V3 subset with `115 passed`. The
Pi serial-reader test additionally requires `pyserial`.

## Data availability

This code repository contains small contracts, manifests, selected actuator
artifacts, command-delay logs and replay summaries. The multi-gigabyte raw
actuator/PPO logs are not committed to Git.

See [DATA.md](DATA.md) for included/excluded data and the requirements for a
separate versioned dataset release.

## Citation

Use [`CITATION.cff`](CITATION.cff). Replace the provisional repository citation
with a DOI if a Zenodo release is created.

## License and third-party material

Project-authored code and documentation are licensed under the
[MIT License](LICENSE).

The license does not relicense Isaac Lab, Isaac Sim, NVIDIA assets, ESP32
libraries, PyTorch, RSL-RL or any other third-party dependency. The cartpole
binary USD is deliberately omitted; users generate it from the upstream source.
