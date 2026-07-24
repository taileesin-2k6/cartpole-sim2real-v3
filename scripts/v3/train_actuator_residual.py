#!/usr/bin/env python3
"""Train and export the bounded residual actuator MLP."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from actuator_training_weights import (
    high_to_low_reversal_multipliers,
    reversal_transition_multipliers,
)


class ResidualActuatorNet(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def compose_network_force(
    raw_output: torch.Tensor,
    base_force: torch.Tensor,
    *,
    network_output_mode: str,
    residual_limit_n: float,
    force_limit_right_n: float,
    force_limit_left_n: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    bounded = torch.tanh(raw_output)
    if network_output_mode == "residual_correction":
        component = residual_limit_n * bounded
        force = base_force + component
        force = torch.clamp(force, min=-force_limit_left_n, max=force_limit_right_n)
        return force, component
    if network_output_mode == "total_force":
        force = torch.where(bounded >= 0.0, force_limit_right_n * bounded, force_limit_left_n * bounded)
        return force, force
    raise ValueError(f"Unknown network output mode: {network_output_mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs-force", type=int, default=80)
    parser.add_argument("--early-stop-patience", type=int, default=12)
    parser.add_argument("--epochs-rollout", type=int, default=0, help="Optional point-mass diagnostic phase; disabled by default")
    parser.add_argument("--rollout-steps", type=int, default=25, help="25 steps = 50 ms at 500 Hz")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--residual-limit-n", type=float, default=0.95)
    parser.add_argument(
        "--reversal-transition-weight",
        type=float,
        default=1.0,
        help="Extra sample weight from 20 ms before through 80 ms after signed reversal.",
    )
    parser.add_argument(
        "--high-to-low-transition-weight",
        type=float,
        default=1.0,
        help=(
            "Additional weight from 120 ms before through 120 ms after moving "
            "high-authority to opposite low-authority reversals."
        ),
    )
    parser.add_argument(
        "--network-output-mode",
        choices=("residual_correction", "total_force"),
        default="residual_correction",
    )
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--mass-conditioned", action="store_true")
    parser.add_argument("--moving-mass-min-kg", type=float, default=0.325)
    parser.add_argument("--moving-mass-nominal-kg", type=float, default=0.348)
    parser.add_argument("--moving-mass-max-kg", type=float, default=0.360)
    parser.add_argument("--moving-mass-bins", type=int, default=5)
    parser.add_argument(
        "--moving-mass-contract",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "artifacts/v3_actuator_mass_contract_20260715_conditioned_0325_0360/moving_mass_contract.json",
    )
    return parser.parse_args()


def stratified_mass_by_run(
    run_ids: np.ndarray,
    *,
    minimum_kg: float,
    maximum_kg: float,
    bins: int,
    seed: int,
    epoch: int,
) -> np.ndarray:
    """Assign one random mass to every complete run, balanced across equal-width bins."""
    if not minimum_kg < maximum_kg or bins < 1:
        raise ValueError("mass support must be ordered and bins must be positive")
    unique_runs, inverse = np.unique(np.asarray(run_ids), return_inverse=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    bin_ids = np.arange(len(unique_runs), dtype=np.int64) % bins
    rng.shuffle(bin_ids)
    width = (maximum_kg - minimum_kg) / bins
    run_masses = minimum_kg + width * (bin_ids + rng.random(len(unique_runs)))
    return run_masses[inverse].astype(np.float32).reshape(-1, 1)


def validation_mass_grid(
    minimum_kg: float, nominal_kg: float, maximum_kg: float, bins: int
) -> tuple[float, ...]:
    """Return all equal-bin boundaries plus the explicit rough nominal."""
    edges = np.linspace(minimum_kg, maximum_kg, bins + 1).tolist()
    return tuple(sorted({round(value, 12) for value in (*edges, nominal_kg)}))


def effective_command(duty: torch.Tensor) -> torch.Tensor:
    pos_dead, neg_dead = 198.0 / 1023.0, 170.0 / 1023.0
    pos_max, neg_max = 910.0 / 1023.0, 910.0 / 1023.0
    positive = torch.where(duty > pos_dead, (duty - pos_dead) / (pos_max - pos_dead), torch.zeros_like(duty))
    negative = torch.where(duty < -neg_dead, (duty + neg_dead) / (neg_max - neg_dead), torch.zeros_like(duty))
    return torch.clamp(positive + negative, -1.0, 1.0)


def contiguous_starts(run_ids: torch.Tensor, sample_indices: torch.Tensor, horizon: int) -> torch.Tensor:
    if len(run_ids) <= horizon:
        return torch.empty(0, dtype=torch.long, device=run_ids.device)
    starts = torch.arange(0, len(run_ids) - horizon, device=run_ids.device)
    same_run = run_ids[starts] == run_ids[starts + horizon]
    no_gap = sample_indices[starts + horizon] - sample_indices[starts] == horizon
    return starts[same_run & no_gap]


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(args.dataset)
    base_cfg = json.loads(args.base_model.read_text(encoding="utf-8"))
    manifest_path = args.base_model.parent / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing actuator timing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("input_pwm_field") != "pwm_applied":
        raise ValueError("Actuator dataset must be aligned to pwm_applied")
    if args.mass_conditioned:
        if not args.moving_mass_min_kg < args.moving_mass_nominal_kg < args.moving_mass_max_kg:
            raise ValueError("moving mass nominal must be strictly inside the approved support")
        if not np.isclose(float(base_cfg["moving_mass_kg"]), args.moving_mass_nominal_kg):
            raise ValueError("base model moving mass must match mass-conditioning nominal")
        if args.epochs_rollout > 0:
            raise ValueError("mass-conditioned rollout phase is not implemented; keep --epochs-rollout 0")
        mass_contract = json.loads(args.moving_mass_contract.read_text(encoding="utf-8"))
        requested_contract = (
            float(mass_contract["moving_mass_min_kg"]),
            float(mass_contract["moving_mass_nominal_kg"]),
            float(mass_contract["moving_mass_max_kg"]),
        )
        requested_args = (
            args.moving_mass_min_kg,
            args.moving_mass_nominal_kg,
            args.moving_mass_max_kg,
        )
        if not np.allclose(requested_contract, requested_args, rtol=0.0, atol=1.0e-12):
            raise ValueError("training mass arguments do not match the approved mass contract")

    x_train = torch.as_tensor(data["train_features"], dtype=torch.float32, device=device)
    y_train = torch.as_tensor(data["train_force"], dtype=torch.float32, device=device)
    acceleration_train = torch.as_tensor(
        data["train_acceleration"], dtype=torch.float32, device=device
    ).reshape(-1, 1)
    base_train = torch.as_tensor(data["train_base_force"], dtype=torch.float32, device=device)
    weight_train = torch.as_tensor(
        data["train_weight"] if "train_weight" in data.files else np.ones(len(x_train)),
        dtype=torch.float32,
        device=device,
    ).reshape(-1, 1)
    transition_train = reversal_transition_multipliers(
        data["train_regime"],
        data["train_run_id"],
        data["train_sample_index"],
        data["train_duty"],
        transition_weight=args.reversal_transition_weight,
    )
    weight_train *= torch.as_tensor(
        transition_train, dtype=torch.float32, device=device
    ).reshape(-1, 1)
    high_to_low_train = high_to_low_reversal_multipliers(
        data["train_regime"],
        data["train_run_id"],
        data["train_sample_index"],
        data["train_duty"],
        data["train_velocity"],
        transition_weight=args.high_to_low_transition_weight,
    )
    weight_train *= torch.as_tensor(
        high_to_low_train, dtype=torch.float32, device=device
    ).reshape(-1, 1)
    run_train = torch.as_tensor(data["train_run_id"], dtype=torch.long, device=device)
    sample_train = torch.as_tensor(data["train_sample_index"], dtype=torch.long, device=device)
    x_val = torch.as_tensor(data["validation_features"], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(data["validation_force"], dtype=torch.float32, device=device)
    acceleration_val = torch.as_tensor(
        data["validation_acceleration"], dtype=torch.float32, device=device
    ).reshape(-1, 1)
    base_val = torch.as_tensor(data["validation_base_force"], dtype=torch.float32, device=device)
    regime_val = np.asarray(data["validation_regime"] if "validation_regime" in data.files else np.zeros(len(x_val)))
    transition_val = reversal_transition_multipliers(
        regime_val,
        data["validation_run_id"],
        data["validation_sample_index"],
        data["validation_duty"],
        transition_weight=args.reversal_transition_weight,
    )
    weight_val = torch.as_tensor(
        transition_val, dtype=torch.float32, device=device
    ).reshape(-1, 1)
    high_to_low_val = high_to_low_reversal_multipliers(
        regime_val,
        data["validation_run_id"],
        data["validation_sample_index"],
        data["validation_duty"],
        data["validation_velocity"],
        transition_weight=args.high_to_low_transition_weight,
    )
    weight_val *= torch.as_tensor(
        high_to_low_val, dtype=torch.float32, device=device
    ).reshape(-1, 1)
    force_limit_right = float(base_cfg.get("force_limit_right_n", 3.25))
    force_limit_left = float(base_cfg.get("force_limit_left_n", 3.25))

    feature_mean = x_train.mean(dim=0, keepdim=True)
    feature_std = x_train.std(dim=0, keepdim=True).clamp_min(1.0e-6)
    input_dim = x_train.shape[1]
    mass_normalization_center = 0.5 * (
        args.moving_mass_min_kg + args.moving_mass_max_kg
    )
    mass_normalization_scale = 0.5 * (
        args.moving_mass_max_kg - args.moving_mass_min_kg
    )
    mass_grid = validation_mass_grid(
        args.moving_mass_min_kg,
        args.moving_mass_nominal_kg,
        args.moving_mass_max_kg,
        args.moving_mass_bins,
    )
    if args.mass_conditioned:
        # The mass channel is already normalized to [-1, 1], so preserve it exactly.
        feature_mean = torch.cat((feature_mean, torch.zeros((1, 1), device=device)), dim=1)
        feature_std = torch.cat((feature_std, torch.ones((1, 1), device=device)), dim=1)
        input_dim += 1
    model = ResidualActuatorNet(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    def predict(features: torch.Tensor, base_force: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_output = model((features - feature_mean) / feature_std)
        return compose_network_force(
            raw_output,
            base_force,
            network_output_mode=args.network_output_mode,
            residual_limit_n=args.residual_limit_n,
            force_limit_right_n=force_limit_right,
            force_limit_left_n=force_limit_left,
        )

    def predict_mass_conditioned(
        features: torch.Tensor,
        base_force: torch.Tensor,
        nominal_force: torch.Tensor,
        acceleration: torch.Tensor,
        moving_mass_kg: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass = torch.as_tensor(moving_mass_kg, device=device, dtype=torch.float32)
        if mass.ndim == 0:
            mass = mass.expand((len(features), 1))
        else:
            mass = mass.reshape(-1, 1)
        target = nominal_force + (mass - args.moving_mass_nominal_kg) * acceleration
        z = torch.clamp(
            (mass - mass_normalization_center) / mass_normalization_scale, -1.0, 1.0
        )
        predicted, component = predict(torch.cat((features, z), dim=1), base_force)
        return predicted, component, target

    generator = torch.Generator(device=device).manual_seed(args.seed)
    best_validation_mse = float("inf")
    best_epoch = -1
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    epochs_completed = 0
    for epoch in range(args.epochs_force):
        if args.mass_conditioned:
            epoch_mass = torch.as_tensor(
                stratified_mass_by_run(
                    data["train_run_id"],
                    minimum_kg=args.moving_mass_min_kg,
                    maximum_kg=args.moving_mass_max_kg,
                    bins=args.moving_mass_bins,
                    seed=args.seed,
                    epoch=epoch,
                ),
                dtype=torch.float32,
                device=device,
            )
            epoch_features = torch.cat(
                (
                    x_train,
                    torch.clamp(
                        (epoch_mass - mass_normalization_center) / mass_normalization_scale,
                        -1.0,
                        1.0,
                    ),
                ),
                dim=1,
            )
            epoch_target = y_train + (epoch_mass - args.moving_mass_nominal_kg) * acceleration_train
        else:
            epoch_features = x_train
            epoch_target = y_train
        order = torch.randperm(len(x_train), generator=generator, device=device)
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            predicted_force, _ = predict(epoch_features[indices], base_train[indices])
            squared_error = torch.square(predicted_force - epoch_target[indices])
            loss = torch.sum(squared_error * weight_train[indices]) / torch.sum(weight_train[indices])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        epochs_completed = epoch + 1
        model.eval()
        with torch.no_grad():
            if args.mass_conditioned:
                grid_mse = []
                for mass_kg in mass_grid:
                    validation_force, _, validation_target = predict_mass_conditioned(
                        x_val, base_val, y_val, acceleration_val, mass_kg
                    )
                    validation_error = torch.square(validation_force - validation_target)
                    grid_mse.append(torch.sum(validation_error * weight_val) / torch.sum(weight_val))
                validation_mse = torch.mean(torch.stack(grid_mse)).item()
            else:
                validation_force, _ = predict(x_val, base_val)
                validation_error = torch.square(validation_force - y_val)
                validation_mse = (
                    torch.sum(validation_error * weight_val) / torch.sum(weight_val)
                ).item()
        model.train()
        if validation_mse < best_validation_mse - 1.0e-8:
            best_validation_mse = validation_mse
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stop_patience:
                break
    model.load_state_dict(best_state)

    starts = contiguous_starts(run_train, sample_train, args.rollout_steps)
    if args.epochs_rollout > 0 and len(starts) == 0:
        raise ValueError("No contiguous training windows available for rollout phase")
    k_right = float(base_cfg["force_right_n"])
    k_left = float(base_cfg["force_left_n"])
    k_velocity = float(base_cfg["velocity_gain_n_s_m"])
    mass = float(base_cfg["moving_mass_kg"])
    dt = 0.002

    # Short-horizon state loss. Duty history remains measured; current x/v are
    # rolled forward, which targets the drift that sample-wise force MSE misses.
    for epoch in range(args.epochs_rollout):
        chosen = starts[torch.randint(len(starts), (min(args.batch_size, len(starts)),), generator=generator, device=device)]
        predicted_x = x_train[chosen, 16:17].clone()
        predicted_v = x_train[chosen, 8:9].clone()
        rollout_loss = torch.zeros((), device=device)
        for offset in range(args.rollout_steps):
            rows = x_train[chosen + offset].clone()
            rows[:, 8:9] = predicted_v
            rows[:, 16:17] = predicted_x
            duty = rows[:, 0:1]
            u_eff = effective_command(duty)
            base_force = (
                k_right * torch.clamp(u_eff, min=0.0)
                + k_left * torch.clamp(u_eff, max=0.0)
                - k_velocity * predicted_v
            )
            force, _ = predict(rows, base_force)
            predicted_v = predicted_v + force * (dt / mass)
            predicted_x = predicted_x + predicted_v * dt
            target = x_train[chosen + offset + 1]
            rollout_loss = rollout_loss + nn.functional.mse_loss(predicted_v, target[:, 8:9])
            rollout_loss = rollout_loss + 100.0 * nn.functional.mse_loss(predicted_x, target[:, 16:17])
        rollout_loss = rollout_loss / args.rollout_steps
        optimizer.zero_grad(); rollout_loss.backward(); optimizer.step()

    model.eval()
    with torch.no_grad():
        if args.mass_conditioned:
            val_pred, val_component, _ = predict_mass_conditioned(
                x_val, base_val, y_val, acceleration_val, args.moving_mass_nominal_kg
            )
        else:
            val_pred, val_component = predict(x_val, base_val)
        val_mae = torch.mean(torch.abs(val_pred - y_val)).item()
        val_rmse = torch.sqrt(torch.mean((val_pred - y_val) ** 2)).item()
        base_val_mae = torch.mean(torch.abs(base_val - y_val)).item()
        if args.network_output_mode == "residual_correction":
            component_limit = args.residual_limit_n
        else:
            component_limit = max(force_limit_right, force_limit_left)
        component_saturation = torch.mean((torch.abs(val_component) >= 0.98 * component_limit).float()).item()
        final_clamp_saturation = torch.mean(
            ((val_pred >= force_limit_right) | (val_pred <= -force_limit_left)).float()
        ).item()
        mass_grid_metrics: dict[str, dict[str, float]] = {}
        if args.mass_conditioned:
            for mass_kg in mass_grid:
                pred, component, target = predict_mass_conditioned(
                    x_val, base_val, y_val, acceleration_val, mass_kg
                )
                mass_grid_metrics[f"{mass_kg:.3f}"] = {
                    "force_mae_n": torch.mean(torch.abs(pred - target)).item(),
                    "force_rmse_n": torch.sqrt(torch.mean(torch.square(pred - target))).item(),
                    "component_saturation_fraction": torch.mean(
                        (torch.abs(component) >= 0.98 * component_limit).float()
                    ).item(),
                }

    validation_by_regime: dict[str, dict[str, float | int]] = {}
    val_pred_np = val_pred.detach().cpu().numpy().reshape(-1)
    val_component_np = val_component.detach().cpu().numpy().reshape(-1)
    y_val_np = y_val.detach().cpu().numpy().reshape(-1)
    base_val_np = base_val.detach().cpu().numpy().reshape(-1)
    for regime in np.unique(regime_val):
        mask = regime_val == regime
        candidate_error = np.abs(val_pred_np[mask] - y_val_np[mask])
        base_error = np.abs(base_val_np[mask] - y_val_np[mask])
        validation_by_regime[str(int(regime))] = {
            "samples": int(np.count_nonzero(mask)),
            "candidate_force_mae_n": float(np.mean(candidate_error)),
            "candidate_force_rmse_n": float(np.sqrt(np.mean(np.square(candidate_error)))),
            "base_force_mae_n": float(np.mean(base_error)),
            "component_saturation_fraction": float(np.mean(
                np.abs(val_component_np[mask]) >= 0.98 * component_limit
            )),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = model.cpu().eval()
    example = torch.zeros(1, input_dim)
    network_filename = "actuator_network.pt"
    torch.jit.trace(cpu_model, example).save(str(args.output_dir / network_filename))
    if args.network_output_mode == "residual_correction":
        shutil.copy2(args.output_dir / network_filename, args.output_dir / "actuator_residual.pt")
    torch.save(
        {"feature_mean": feature_mean.cpu().flatten(), "feature_std": feature_std.cpu().flatten()},
        args.output_dir / "actuator_scaler.pt",
    )
    if args.mass_conditioned:
        output_base_cfg = dict(base_cfg)
        output_base_cfg.update({
            "moving_mass_kg": args.moving_mass_nominal_kg,
            "moving_mass_status": "rough_provisional_nominal_not_direct_metrology",
            "approved_mass_support_kg": [args.moving_mass_min_kg, args.moving_mass_max_kg],
            "approved_mass_support_type": "continuous_episode_constant",
            "feature_order": ["duty_lags_8", "velocity_lags_8", "cart_position_m", "moving_mass_z"],
        })
        (args.output_dir / "base_model.json").write_text(
            json.dumps(output_base_cfg, indent=2) + "\n", encoding="utf-8"
        )
    elif args.base_model.resolve() != (args.output_dir / "base_model.json").resolve():
        shutil.copy2(args.base_model, args.output_dir / "base_model.json")
    metrics = {
        "validation_force_mae_n": val_mae,
        "validation_force_rmse_n": val_rmse,
        "validation_base_force_mae_n": base_val_mae,
        "validation_force_mae_improvement_n": base_val_mae - val_mae,
        "network_output_mode": args.network_output_mode,
        "residual_limit_n": args.residual_limit_n,
        "component_saturation_threshold_fraction": 0.98,
        "validation_component_saturation_fraction": component_saturation,
        "validation_final_force_clamp_saturation_fraction": final_clamp_saturation,
        "force_epochs": args.epochs_force,
        "force_epochs_completed": epochs_completed,
        "best_validation_epoch": best_epoch,
        "best_validation_mse_n2": best_validation_mse,
        "early_stop_patience": args.early_stop_patience,
        "train_loss_weighting": "inverse_regime_frequency" if "train_weight" in data.files else "uniform",
        "reversal_transition_weight": args.reversal_transition_weight,
        "reversal_transition_window_steps": {"before": 10, "after": 40},
        "train_reversal_transition_samples": int(np.count_nonzero(transition_train > 1.0)),
        "validation_reversal_transition_samples": int(np.count_nonzero(transition_val > 1.0)),
        "high_to_low_transition_weight": args.high_to_low_transition_weight,
        "high_to_low_transition_window_steps": {"before": 60, "after": 60},
        "high_to_low_minimum_incoming_velocity_m_s": 0.025,
        "train_high_to_low_transition_samples": int(np.count_nonzero(high_to_low_train > 1.0)),
        "validation_high_to_low_transition_samples": int(np.count_nonzero(high_to_low_val > 1.0)),
        "validation_by_regime": validation_by_regime,
        "rollout_epochs": args.epochs_rollout,
        "rollout_steps": args.rollout_steps,
        "note": "Force metrics are not the acceptance gate; run held-out Isaac replay before PPO.",
    }
    if args.mass_conditioned:
        metrics["mass_conditioned"] = True
        metrics["moving_mass_feature"] = {
            "min_kg": args.moving_mass_min_kg,
            "nominal_kg": args.moving_mass_nominal_kg,
            "max_kg": args.moving_mass_max_kg,
            "normalization_center_kg": mass_normalization_center,
            "normalization_scale_kg": mass_normalization_scale,
            "normalization": "z=(moving_mass_kg-normalization_center_kg)/normalization_scale_kg",
            "sampling": f"one value per complete run; {args.moving_mass_bins} equal bins per epoch",
        }
        metrics["validation_by_moving_mass_kg"] = mass_grid_metrics
    output_manifest = dict(manifest)
    output_manifest.update({
        "network_output_mode": args.network_output_mode,
        "network_file": network_filename,
        "scaler_file": "actuator_scaler.pt",
        "residual_limit_n": args.residual_limit_n if args.network_output_mode == "residual_correction" else None,
        "accepted_for_ppo": False,
    })
    if args.mass_conditioned:
        mass_contract_sha256 = hashlib.sha256(args.moving_mass_contract.read_bytes()).hexdigest()
        output_manifest.update({
            "mass_conditioned": True,
            "moving_mass_kg": args.moving_mass_nominal_kg,
            "moving_mass_feature": metrics["moving_mass_feature"],
            "input_feature_count": input_dim,
            "policy_observes_moving_mass": False,
            "moving_mass_support_kg": [args.moving_mass_min_kg, args.moving_mass_max_kg],
            "moving_mass_support_type": "continuous_episode_constant",
            "moving_mass_contract": str(args.moving_mass_contract.resolve()),
            "moving_mass_contract_sha256": mass_contract_sha256,
        })
    (args.output_dir / "artifact_manifest.json").write_text(
        json.dumps(output_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
