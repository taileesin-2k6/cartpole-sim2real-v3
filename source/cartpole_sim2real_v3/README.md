# Cartpole Sim2Real v3 — direct PWM actuator

Task ID: `Isaac-Cartpole-Sim2Real-v3`

V3 replaces the target-velocity/ESP32-PI action path with direct signed PWM. It
does not modify v0 or v2.

The v3 package is code-independent from v0/v2: it owns its scene, actions,
observations, reset events, frozen `eureka_best` rewards, terminations, and MDP
helpers. Changes to either older package cannot silently alter v3 behavior.

## Frozen contract

```text
policy action [-1,+1] at 50 Hz
  -> round(action * directional safe maximum)
  -> signed integer PWM [-910,+910]
  -> hold for ten 2 ms ticks
  -> command delay measured from sequence/timestamps
  -> rail safety override
  -> asymmetric deadzone/base force/residual MLP at 500 Hz
  -> explicit cart joint effort
```

ESP32 driver mapping:

| Logical command | RPWM | LPWM | Meaning |
|---:|---:|---:|---|
| `+u` | hardware-dependent after `MOTOR_SIGN` | 0 | cart right |
| `-u` | 0 | hardware-dependent after `MOTOR_SIGN` | cart left |
| `0` | 0 | 0 | coast |

Every physical PWM channel remains a 10-bit integer in `0..1023`. V3 deliberately
uses the symmetric `+/-910` contract so equal-magnitude policy actions produce
equal electrical duty magnitudes. The current real firmware, acquisition
campaigns and selected actuator artifact all use `+/-910`. Mechanical asymmetry
is identified by the base/residual actuator model, not hidden in action scaling.

## What is implemented now

- `PwmActionTerm`: integer quantization, zero-order hold, delay buffer, outward
  rail override, 33-sample histories, transparent base force, optional bounded
  TorchScript residual, asymmetric force clamp.
- Encoder-style policy observations: cart position, pole angle, filtered cart
  and pole velocity, and `last_pwm_applied/1023`.
- Feed-forward PPO MLP baseline. PPO is not an actuator acceptance test.
- A standalone direct-PWM ESP32 firmware/logger.
- Deterministic acquisition sequences, dataset preparation, base-model fitting,
  residual training, and held-out pre-validation.

The default force model remains a transparent provisional bootstrap. The
selected residual actuator improves sealed replay but retains a strict
near-zero gate failure and is used for exploratory PPO through an explicit
engineering waiver. Do not describe it as formally promoted.

The encoder velocity filters are real-data tuned and shared by firmware/sim:

```text
cart velocity tau = 1 ms
pole velocity tau = 4 ms
```

The canonical evidence-backed contract is
`artifacts/v3_lowpass/filter_contract.json`. Do not change one side without
updating the contract and passing its consistency test.

## Real measurement setup

1. Keep the pole attached and freely hanging downward; the final force label includes its measured motion.
2. Use `0.348 kg` only as the current nominal moving-mass estimate.
3. Start the cart at the rail center. Confirm the cart encoder reads zero.
4. Keep a physical emergency-stop path available.
5. Use one repeatable nominal battery state. V3.0 has no fabricated voltage
   input because battery voltage is not measured.
6. Flash `cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino`.
7. Verify `MOTOR_SIGN`, cart-positive-right, encoder signs, and `PWM=0` coast at
   low PWM before any automatic sequence.
8. The acquisition script requires an explicit motion-risk flag and always
   sends `STOP` in its cleanup path. ESP32 remains the final rail/watchdog guard.

The freely hanging downward pole is outside the normal upright enable gate, so
the guarded acquisition runner enables `ACTUATOR_TEST`. Use that mode only for
this attended identification campaign, with the cart centered, rail clear, and
a physical emergency-stop path available.

`0.348 kg` is only the current rough nominal moving-mass estimate. It is not an
accurate measurement. Moving mass is the first v3 domain-randomization priority,
and its uncertainty remains coupled to actuator force-label scale. The approved
provisional training support is `[0.325, 0.360] kg`; it is not a measured
distribution and must not be widened without new explicit hardware evidence and
approval.

## Raw log schema

Firmware produces `RAW` at 500 Hz:

```text
run_id,sample_us,sequence_id,rx_us,write_us,
pwm_command,pwm_applied,driver_pwm,
cart_count,cart_pos_m,cart_vel_m_s,
pole_count,pole_angle_rad,pole_vel_rad_s,
enabled,soft_override,hard_fault,loop_count,dropped_samples
```

Use `pwm_applied`, not `pwm_command`, to identify the actuator. `driver_pwm`
exists only to audit `MOTOR_SIGN`. `rx_us` and `write_us` separate communication
arrival from the next 500 Hz actuator write. A run with dropped samples, a hard
fault, or a rail override is rejected from identification.

## Exact acquisition procedure

Install `pyserial`, connect at 1000000 baud, then run one experiment at a time:

```bash
python scripts/v3/collect_direct_pwm.py \
  --port /dev/ttyUSB0 \
  --kind deadzone \
  --run-id 1 \
  --output logs/v3/run_001_deadzone.log \
  --i-understand-motion-risk
```

Before any motion run, commission the firmware and logging path with PWM fixed
at zero:

```bash
python scripts/v3/collect_direct_pwm.py \
  --port /dev/ttyUSB0 \
  --kind policy50 \
  --run-id 1 \
  --output logs/v3/commission_zero.log \
  --dry-run-zero-only
```

The collector rejects a firmware/schema/rate mismatch before `ENABLE`, writes
the raw log atomically, and always sends `STOP`, `RAW_LOG,0`, and
`ACTUATOR_TEST,0` during cleanup.

Recommended campaign:

| Runs | Sequence | Purpose |
|---:|---|---|
| 3–5 | `deadzone` | Raw stiction/deadzone repeatability |
| 20–30 | `random --seed <unique>` | Acceleration, coast, mixed initial velocity |
| 6–10 | `reversal` | Rapid sign changes at 20/40/80 ms |
| 3–5 | `coast` | Explicit PWM-to-zero transitions at several speeds |
| 8+ | `policy50` | Exact 20 ms policy hold with zero/sub-breakaway/medium/high PWM coverage |

Inspect/recenter between every run. Stop immediately for abnormal sound,
heating, belt slip, encoder sign errors, dropped samples, or safety flags.

The random sequence limits same-sign bursts, while the ESP32 blocks outward PWM
at `|x| >= 0.20 m` and latches off at `|x| >= 0.22 m`. The operator still owns
physical safety; software guards do not make unattended testing acceptable.

## Build actuator artifacts from logs

Prepare run-level splits, smooth both encoders offline, and form the free-pole
horizontal generalized-force label. The transparent base remains locked at
`3.15/3.09 N`; it is not refit from these logs:

```text
F_effective = moving_mass*x_ddot
            + pole_mass*l_com*(theta_ddot*cos(theta) - theta_dot^2*sin(theta))
```

```bash
python scripts/v3/prepare_actuator_dataset.py \
  logs/v3/run_*.log \
  --output-dir artifacts/v3_actuator \
  --moving-mass-kg 0.348 \
  --pole-mass-kg 0.153 \
  --pole-com-length-m 0.170 \
  --base-force-right-n 3.15 \
  --base-force-left-n 3.09
```

`0.348 kg` remains a rough provisional nominal, not an accurate measurement.

At least seven distinct run IDs are required so samples from one trajectory
cannot leak across train/validation/test. The feature order is fixed:

```text
duty history at [0,1,2,4,8,16,24,32] physics ticks
velocity history at the same ticks
current cart position
```

There is no `Vbat` feature in v3.0.

Train the bounded residual with sample-force loss:

```bash
python scripts/v3/train_actuator_residual.py \
  --dataset artifacts/v3_actuator/actuator_dataset.npz \
  --base-model artifacts/v3_actuator/base_model.json \
  --output-dir artifacts/v3_actuator
```

The trainer also supports `--network-output-mode total_force` for the required
control candidate. Each candidate must use a separate output directory. The
default point-mass rollout phase is disabled; candidate promotion must use the
true Isaac held-out replay. Training and pre-validation reports include base vs
candidate force error, network-output saturation, and final-force clamp
saturation.

Run the standalone held-out pre-gate:

```bash
python scripts/v3/validate_actuator_artifact.py \
  --dataset artifacts/v3_actuator/actuator_dataset.npz \
  --base-model artifacts/v3_actuator/base_model.json \
  --network artifacts/v3_actuator/actuator_residual.pt \
  --scaler artifacts/v3_actuator/actuator_scaler.pt \
  --training-metrics artifacts/v3_actuator/training_metrics.json \
  --manifest artifacts/v3_actuator/artifact_manifest.json \
  --output artifacts/v3_actuator/pre_gate.json
```

This pre-gate does not authorize PPO. The final gate must replay untouched PWM
sequences in Isaac with the same initial state and compare `x_sim/v_sim` with
`x_real/v_real`:

- 0.5 s position RMSE no more than 1–2 cm;
- velocity MAE no more than 10–15% of the held-out velocity span;
- reversal timing error no more than 20 ms;
- correct deadzone, coast, direction, and no near-zero phantom force.

Run base-only and each network candidate in separate Isaac processes so the
simulator and action-term history are clean between modes:

```bash
./isaaclab.sh -p scripts/v3/replay_actuator_in_isaac.py \
  --mode base_only \
  --replay-input-contract applied_pwm_500hz \
  --artifact-dir artifacts/v3_actuator_candidate \
  --output-dir runs/v3_actuator_replay/base_only --headless

./isaaclab.sh -p scripts/v3/replay_actuator_in_isaac.py \
  --mode base_plus_network \
  --replay-input-contract applied_pwm_500hz \
  --artifact-dir artifacts/v3_actuator_candidate \
  --output-dir runs/v3_actuator_replay/candidate --headless
```

The promotion replay injects the recorded firmware `pwm_applied` at every 500 Hz
physics tick. This input is already after real delay and safety, so the audit path
bypasses policy quantization, the runtime delay buffer, and a second rail override.
Promotion requires 100% `pwm_sim == pwm_real`; force and trajectory errors are not
accepted when the two systems received different PWM traces. The force-label
Savitzky--Golay window/order are read from `artifact_manifest.json`, never hard-coded.

Keep a second, non-promotion end-to-end diagnostic for the deployed two-rate action
lifecycle:

```bash
./isaaclab.sh -p scripts/v3/replay_actuator_in_isaac.py \
  --mode base_plus_network \
  --replay-input-contract policy_command_50hz \
  --artifact-dir artifacts/v3_actuator_candidate \
  --output-dir runs/v3_actuator_replay/end_to_end --headless
```

This mode processes reconstructed commands once at 50 Hz and applies actions at
500 Hz with the nominal two-tick delay. Its PWM mismatch is reported as an
end-to-end scheduling diagnostic and cannot promote an actuator artifact.

After separate base and candidate replays, run the final timing/phantom-force
gate:

```bash
python scripts/v3/evaluate_actuator_final_gates.py \
  --base-csv runs/v3_actuator_replay/base_only/replay_samples.csv \
  --candidate-csv runs/v3_actuator_replay/candidate/replay_samples.csv \
  --output runs/v3_actuator_replay/final_gate_report.json
```

The final evaluator requires all of the following: exact 500 Hz PWM alignment,
coverage of deadzone/random/reversal/coast/policy50, overall force improvement over
base-only, bounded per-regime force regression, bounded cart/pole trajectory
regression, reversal timing, no near-zero phantom-force/MAE regression, and no more
than 5% residual or final-clamp saturation. Any failed gate leaves
`accepted_for_ppo=false`.

## Load a validated artifact

V3 defaults to bootstrap force with fixed rough nominal moving mass `0.348 kg`.
It does not silently load an actuator artifact or enable moving-mass DR. An official
PPO run may load only a manifest with `accepted_for_ppo=true`:

```bash
export CARTPOLE_V3_ACTUATOR_DIR="$PWD/artifacts/v3_actuator"
export CARTPOLE_V3_ENABLE_COMBINED_DR=1
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Cartpole-Sim2Real-v3
```

The currently selected seed remains diagnostic (`accepted_for_ppo=false`). To run
an explicitly named exploratory PPO comparison before sealed promotion, all three
opt-ins are required:

```bash
export CARTPOLE_V3_ACTUATOR_DIR="$PWD/artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801"
export CARTPOLE_V3_ENABLE_COMBINED_DR=1
export CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1
```

Mass-conditioned artifacts add one internal actuator feature,
`z=(moving_mass_kg-0.3425)/0.0175`, while the policy observation remains unchanged.
The approved provisional support is `0.325–0.360 kg`; `0.348 kg` is still only a
rough nominal estimate. Enable the coupled once-per-episode randomization only
with a matching mass-conditioned artifact.

The reset event uses the exact same value for the Isaac cart-body mass
(`moving_mass - pole_mass`) and the actuator feature. No separate `0.005 kg`
belt offset is added or subtracted. With DR disabled it fixes moving mass at
`0.348 kg` (cart body `0.195 kg`); with DR enabled it samples `0.325–0.360 kg`.
Randomization fails fast if the loaded artifact is not mass-conditioned. DR and
the actuator directory are deliberately off by default. Loading an unpromoted
artifact without `CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1` also fails fast.

Every loaded artifact directory must contain `artifact_manifest.json`. Runtime
fails fast unless its command delay, physics tick, delay definition, and
`input_pwm_field=pwm_applied` exactly match the active V3 configuration.

## V3 checkpoint evaluation

Evaluate a selected checkpoint with deterministic actor-mean actions:

```bash
python.sh scripts/eval_cartpole_v3.py \
  --checkpoint logs/rsl_rl/cartpole_sim2real_v3/<run>/model_190.pt \
  --metrics-out logs/rsl_rl/cartpole_sim2real_v3/v3_eval/metrics.json \
  --job-output-dir logs/rsl_rl/cartpole_sim2real_v3/v3_eval \
  --mode broad --seed 1 --num-envs 30000 --max-steps 750 --headless
```

Use `--mode hard_combo --seed 2` for the deterministic 32-row endpoint covering
bank and hard pole reset. The evaluator writes separate endpoint, delay, reset
quadrant, termination, PWM, force, and residual-saturation summaries; it does
not tune the policy from evaluation results.

The latest mixed-reset saturation run uses 20,000 environments with 60% nominal
resets and 40% hard resets restricted to `(angle+, velocity+)` and
`(angle-, velocity-)`. Its selected checkpoint and evaluation reports are stored
under `logs/rsl_rl/cartpole_sim2real_v3/2026-07-15_17-46-26_v3_hardmix20k_seed42_20260715/`
and `logs/rsl_rl/cartpole_sim2real_v3/v3_hardmix20k_model290_evaluation_summary.json`.

## Source-of-truth API references

The action term follows the IsaacLab 2.3.2 two-rate action lifecycle documented
in `isaaclab_api_md/07-isaaclab.managers.md`: processing once per environment
step and applying once per simulation step. Joint effort is written through the
articulation buffer described in `isaaclab_api_md/03-isaaclab.assets.md`.
