"""Direct-PWM action term for Cartpole Sim2Real v3."""

from __future__ import annotations

from pathlib import Path
import json
from collections.abc import Sequence

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .command_delay import (
    ResetSafeDelayBuffer,
    apply_outward_rail_safety,
    validate_actuator_delay_contract,
    validate_fixed_delay_config,
)

from .pwm import (
    PWM_DEAD_LEFT,
    PWM_DEAD_RIGHT,
    PWM_SAFE_LEFT,
    PWM_SAFE_RIGHT,
    asymmetric_deadzone_transform,
    compute_bootstrap_net_force,
    normalized_action_to_signed_pwm,
    signed_pwm_to_duty,
)


HISTORY_LAGS = (0, 1, 2, 4, 8, 16, 24, 32)
CART_COUNTS_PER_METER = 60000.0
POLE_COUNTS_PER_REV = 1600.0
POLE_RAD_PER_COUNT = 2.0 * torch.pi / POLE_COUNTS_PER_REV


def validate_artifact_promotion(
    manifest: dict[str, object], *, allow_unaccepted: bool
) -> None:
    """Prevent a diagnostic artifact from silently entering official PPO."""
    if manifest.get("accepted_for_ppo") is not True and not allow_unaccepted:
        raise ValueError(
            "actuator artifact has accepted_for_ppo=false; "
            "set CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1 only for an explicit exploratory run"
        )


@configclass
class PwmActionTermCfg(ActionTermCfg):
    """Configuration for :class:`PwmActionTerm`."""

    class_type: type = None
    joint_names: list[str] = ["slider_to_cart"]
    pole_joint_names: list[str] = ["cart_to_pole"]
    pwm_right: int = PWM_SAFE_RIGHT
    pwm_left: int = PWM_SAFE_LEFT
    deadzone_right: int = PWM_DEAD_RIGHT
    deadzone_left: int = PWM_DEAD_LEFT
    physics_dt_s: float = 0.002
    # Provisional USB-only nominal selected from the concurrency-hardened v6 campaigns:
    # logs/v3_command_delay_usb_final/v6_usb_selection_20260713_001244 and
    # logs/v3_command_delay_usb_final/v6_usb_heldout_20260713_001253.
    # Exact 2 ms vs 4 ms remains unresolved without an independent hardware marker.
    command_delay_s: float = 0.004
    command_delay_allowed_steps: tuple[int, ...] = (1, 2)
    command_delay_probabilities: tuple[float, ...] = (0.3125, 0.6875)
    soft_limit_m: float = 0.20
    cart_velocity_filter_tau_s: float = 0.001
    pole_velocity_filter_tau_s: float = 0.004
    # USD positive rotation leans toward world -Y while cart-positive/right is +Y.
    # Negate only at the USD-joint -> canonical encoder observation boundary.
    pole_observation_sign: float = -1.0

    # Provisional nominal full-command effective forces from the +/-910 PWM
    # impulse campaign. They remain replaceable by the fitted actuator artifact.
    base_force_right_n: float = 3.15
    base_force_left_n: float = 3.09
    base_velocity_gain_n_s_m: float = 0.0
    base_model_file: str = ""
    artifact_manifest_file: str = ""
    # Provisional symmetric effective-force envelope measured with +/-910 PWM.
    # Keep this clamp separate from the directional bootstrap gains above.
    force_limit_right_n: float = 3.25
    force_limit_left_n: float = 3.25

    residual_network_file: str = ""
    residual_scaler_file: str = ""
    residual_limit_n: float = 0.95
    allow_unaccepted_artifact: bool = False
    # Internal actuator condition. The policy observation never exposes this value.
    moving_mass_condition_kg: float = 0.348

    def __post_init__(self) -> None:
        validate_fixed_delay_config(self.command_delay_s, self.physics_dt_s)
        if not self.command_delay_allowed_steps:
            raise ValueError("command_delay_allowed_steps cannot be empty")
        if any(step < 0 for step in self.command_delay_allowed_steps):
            raise ValueError("command_delay_allowed_steps cannot contain negative ticks")
        if len(self.command_delay_allowed_steps) != len(self.command_delay_probabilities):
            raise ValueError("command delay choices and probabilities must have the same length")
        if abs(sum(self.command_delay_probabilities) - 1.0) > 1.0e-9:
            raise ValueError("command delay probabilities must sum to one")
        self.class_type = PwmActionTerm


class PwmActionTerm(ActionTerm):
    """Quantize policy actions at 50 Hz and apply PWM-derived force at 500 Hz."""

    cfg: PwmActionTermCfg

    def __init__(self, cfg: PwmActionTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._asset = env.scene[cfg.asset_name]
        self._joint_ids, _ = self._asset.find_joints(cfg.joint_names)
        if len(self._joint_ids) != 1:
            raise ValueError(f"PwmActionTerm requires exactly one cart joint, found {self._joint_ids}")
        self._pole_joint_ids, _ = self._asset.find_joints(cfg.pole_joint_names)
        if len(self._pole_joint_ids) != 1:
            raise ValueError(f"PwmActionTerm requires exactly one pole joint, found {self._pole_joint_ids}")

        shape = (self.num_envs, 1)
        self._raw_actions = torch.zeros(shape, device=self.device)
        self._pwm_command = torch.zeros(shape, device=self.device)
        self._pwm_applied = torch.zeros(shape, device=self.device)
        self._duty_applied = torch.zeros(shape, device=self.device)
        self._applied_force = torch.zeros(shape, device=self.device)
        self._network_component = torch.zeros(shape, device=self.device)
        self._force_preclamp = torch.zeros(shape, device=self.device)
        self._encoder_cart_pos = torch.zeros(shape, device=self.device)
        self._encoder_pole_angle = torch.zeros(shape, device=self.device)
        self._encoder_cart_vel = torch.zeros(shape, device=self.device)
        self._encoder_pole_vel = torch.zeros(shape, device=self.device)
        self._previous_encoder_cart_pos = torch.zeros(shape, device=self.device)
        self._previous_encoder_pole_angle = torch.zeros(shape, device=self.device)
        self._sensor_initialized = torch.zeros(shape, device=self.device, dtype=torch.bool)
        self._needs_encoder_initialization = True

        self._delay_steps = validate_fixed_delay_config(cfg.command_delay_s, cfg.physics_dt_s)
        if self._delay_steps not in cfg.command_delay_allowed_steps:
            raise ValueError("nominal command delay must be included in command_delay_allowed_steps")
        self._command_delay_allowed_steps = tuple(int(step) for step in cfg.command_delay_allowed_steps)
        self._command_delay_probabilities = torch.tensor(
            cfg.command_delay_probabilities, device=self.device, dtype=torch.float32
        )
        self._delay = ResetSafeDelayBuffer(
            self._delay_steps, self.num_envs, device=self.device
        )

        self._history_length = max(HISTORY_LAGS) + 1
        self._duty_history = torch.zeros((self.num_envs, self._history_length), device=self.device)
        self._velocity_history = torch.zeros_like(self._duty_history)
        self._history_lags = torch.tensor(HISTORY_LAGS, device=self.device, dtype=torch.long)

        self._residual_network = None
        self._network_output_mode = "residual_correction"
        self._residual_limit_n = cfg.residual_limit_n
        self._feature_mean = None
        self._feature_std = None
        self._mass_conditioned = False
        self._moving_mass_nominal_kg = 0.348
        self._moving_mass_min_kg = 0.348
        self._moving_mass_max_kg = 0.348
        self._moving_mass_normalization_center_kg = 0.348
        self._moving_mass_normalization_scale_kg = 1.0
        self._moving_mass_condition_kg = torch.full(
            shape, float(cfg.moving_mass_condition_kg), device=self.device
        )
        self._base_force_right_n = cfg.base_force_right_n
        self._base_force_left_n = cfg.base_force_left_n
        self._base_velocity_gain_n_s_m = cfg.base_velocity_gain_n_s_m
        has_actuator_artifact = bool(
            cfg.base_model_file or cfg.residual_network_file or cfg.residual_scaler_file
        )
        if has_actuator_artifact:
            if not cfg.artifact_manifest_file:
                raise ValueError("artifact_manifest_file is required for every actuator artifact")
            manifest_path = Path(cfg.artifact_manifest_file).expanduser()
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing actuator artifact manifest: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validate_artifact_promotion(
                manifest, allow_unaccepted=cfg.allow_unaccepted_artifact
            )
            validate_actuator_delay_contract(
                manifest,
                runtime_command_delay_s=cfg.command_delay_s,
                runtime_physics_dt_s=cfg.physics_dt_s,
                runtime_allowed_steps=cfg.command_delay_allowed_steps,
            )
            self._network_output_mode = str(manifest.get("network_output_mode", "residual_correction"))
            if self._network_output_mode not in {"residual_correction", "total_force"}:
                raise ValueError(f"Unsupported actuator network_output_mode: {self._network_output_mode}")
            if self._network_output_mode == "residual_correction":
                self._residual_limit_n = float(manifest.get("residual_limit_n", cfg.residual_limit_n))
                if self._residual_limit_n <= 0.0:
                    raise ValueError("Residual actuator artifact must have a positive residual_limit_n")
            self._mass_conditioned = bool(manifest.get("mass_conditioned", False))
            if self._mass_conditioned:
                mass_feature = manifest.get("moving_mass_feature", {})
                self._moving_mass_nominal_kg = float(mass_feature["nominal_kg"])
                self._moving_mass_min_kg = float(mass_feature["min_kg"])
                self._moving_mass_max_kg = float(mass_feature["max_kg"])
                if not self._moving_mass_min_kg < self._moving_mass_nominal_kg < self._moving_mass_max_kg:
                    raise ValueError("Invalid mass-conditioned actuator support")
                self._moving_mass_normalization_center_kg = float(
                    mass_feature.get(
                        "normalization_center_kg",
                        0.5 * (self._moving_mass_min_kg + self._moving_mass_max_kg),
                    )
                )
                self._moving_mass_normalization_scale_kg = float(
                    mass_feature.get(
                        "normalization_scale_kg",
                        0.5 * (self._moving_mass_max_kg - self._moving_mass_min_kg),
                    )
                )
                if self._moving_mass_normalization_scale_kg <= 0.0:
                    raise ValueError("Mass feature normalization scale must be positive")
                self.set_moving_mass_condition(float(cfg.moving_mass_condition_kg))
        if cfg.base_model_file:
            base_path = Path(cfg.base_model_file).expanduser()
            if not base_path.is_file():
                raise FileNotFoundError(f"Missing base actuator artifact: {base_path}")
            base = json.loads(base_path.read_text(encoding="utf-8"))
            self._base_force_right_n = float(base["force_right_n"])
            self._base_force_left_n = float(base["force_left_n"])
            self._base_velocity_gain_n_s_m = float(base["velocity_gain_n_s_m"])
        if cfg.residual_network_file or cfg.residual_scaler_file:
            if not cfg.residual_network_file or not cfg.residual_scaler_file:
                raise ValueError("Both residual_network_file and residual_scaler_file are required")
            network_path = Path(cfg.residual_network_file).expanduser()
            scaler_path = Path(cfg.residual_scaler_file).expanduser()
            if not network_path.is_file() or not scaler_path.is_file():
                raise FileNotFoundError(f"Missing actuator artifact: {network_path} / {scaler_path}")
            self._residual_network = torch.jit.load(str(network_path), map_location=self.device).eval()
            scaler = torch.load(str(scaler_path), map_location=self.device, weights_only=True)
            self._feature_mean = scaler["feature_mean"].to(self.device).reshape(1, -1)
            self._feature_std = scaler["feature_std"].to(self.device).reshape(1, -1).clamp_min(1.0e-6)
            expected_features = 18 if self._mass_conditioned else 17
            if self._feature_mean.shape[1] != expected_features:
                raise ValueError(
                    f"Actuator scaler has {self._feature_mean.shape[1]} features; "
                    f"expected {expected_features}"
                )

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return signed_pwm_to_duty(self._pwm_applied)

    @property
    def pwm_command(self) -> torch.Tensor:
        return self._pwm_command

    @property
    def pwm_applied(self) -> torch.Tensor:
        return self._pwm_applied

    @property
    def applied_force(self) -> torch.Tensor:
        return self._applied_force

    @property
    def network_component(self) -> torch.Tensor:
        """Latest residual correction, or total-force network output, before clamping."""
        return self._network_component

    @property
    def force_preclamp(self) -> torch.Tensor:
        """Latest actuator force before the physical force-envelope clamp."""
        return self._force_preclamp

    @property
    def mass_conditioned(self) -> bool:
        return self._mass_conditioned

    @property
    def moving_mass_condition_kg(self) -> torch.Tensor:
        return self._moving_mass_condition_kg

    def set_moving_mass_condition(
        self, moving_mass_kg: float | torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        """Set the per-environment mass used only by a conditioned actuator artifact."""
        if env_ids is None:
            env_ids = slice(None)
        values = torch.as_tensor(
            moving_mass_kg, device=self._moving_mass_condition_kg.device, dtype=torch.float32
        )
        if values.ndim == 0:
            values = values.expand(self._moving_mass_condition_kg[env_ids].shape)
        else:
            values = values.reshape(self._moving_mass_condition_kg[env_ids].shape)
        if self._mass_conditioned and (
            torch.any(values < self._moving_mass_min_kg)
            or torch.any(values > self._moving_mass_max_kg)
        ):
            raise ValueError(
                "moving mass is outside actuator support "
                f"[{self._moving_mass_min_kg}, {self._moving_mass_max_kg}] kg"
            )
        self._moving_mass_condition_kg[env_ids] = values

    @property
    def command_delay_steps(self) -> torch.Tensor:
        """Current total command delay in physics ticks for every environment."""
        return self._delay.delay_steps_by_env

    def set_command_delay_steps(
        self, delay_steps: int | torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        """Set reset-safe per-environment command delay for selected environments."""
        if env_ids is None:
            target_count = self.num_envs
        else:
            target_count = int(env_ids.numel())
        values = torch.as_tensor(delay_steps, device=self.device, dtype=torch.long)
        if values.ndim == 0:
            values = values.expand(target_count)
        elif values.shape != (target_count,):
            raise ValueError(f"delay_steps must be scalar or shape ({target_count},)")
        if torch.any(~torch.isin(values, torch.tensor(self._command_delay_allowed_steps, device=self.device))):
            raise ValueError(
                "command delay is outside the configured support "
                f"{self._command_delay_allowed_steps}"
            )
        self._delay.set_delay_steps(values, env_ids)

    def sample_command_delay_steps(
        self,
        env_ids: torch.Tensor | None = None,
        *,
        choices: Sequence[int] | None = None,
        probabilities: Sequence[float] | None = None,
    ) -> torch.Tensor:
        """Sample one categorical delay per selected environment."""
        choices = tuple(self._command_delay_allowed_steps if choices is None else choices)
        probabilities_tensor = self._command_delay_probabilities if probabilities is None else torch.tensor(
            probabilities, device=self.device, dtype=torch.float32
        )
        if len(choices) != len(probabilities_tensor) or abs(float(probabilities_tensor.sum()) - 1.0) > 1.0e-6:
            raise ValueError("command delay choices and probabilities must form a categorical distribution")
        target_count = self.num_envs if env_ids is None else int(env_ids.numel())
        sampled_indices = torch.multinomial(probabilities_tensor, target_count, replacement=True)
        sampled = torch.tensor(choices, device=self.device, dtype=torch.long)[sampled_indices]
        self.set_command_delay_steps(sampled, env_ids)
        return sampled

    @property
    def encoder_cart_pos(self) -> torch.Tensor:
        return self._encoder_cart_pos

    @property
    def encoder_pole_angle(self) -> torch.Tensor:
        return self._encoder_pole_angle

    @property
    def encoder_cart_vel(self) -> torch.Tensor:
        return self._encoder_cart_vel

    @property
    def encoder_pole_vel(self) -> torch.Tensor:
        return self._encoder_pole_vel

    def ensure_encoder_initialized(self) -> None:
        """Initialize post-reset encoder positions before the first policy observation."""
        if not self._needs_encoder_initialization:
            return
        cart_pos = self._asset.data.joint_pos[:, self._joint_ids]
        pole_pos = self._asset.data.joint_pos[:, self._pole_joint_ids]
        encoder_cart_pos, encoder_pole_angle = self._quantize_joint_positions(cart_pos, pole_pos)
        pending = ~self._sensor_initialized
        self._encoder_cart_pos[:] = torch.where(pending, encoder_cart_pos, self._encoder_cart_pos)
        self._encoder_pole_angle[:] = torch.where(pending, encoder_pole_angle, self._encoder_pole_angle)
        self._previous_encoder_cart_pos[:] = torch.where(pending, encoder_cart_pos, self._previous_encoder_cart_pos)
        self._previous_encoder_pole_angle[:] = torch.where(pending, encoder_pole_angle, self._previous_encoder_pole_angle)
        self._encoder_cart_vel[:] = torch.where(pending, torch.zeros_like(self._encoder_cart_vel), self._encoder_cart_vel)
        self._encoder_pole_vel[:] = torch.where(pending, torch.zeros_like(self._encoder_pole_vel), self._encoder_pole_vel)
        self._sensor_initialized[:] = True
        self._needs_encoder_initialization = False

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = torch.clamp(actions, -1.0, 1.0)
        self._pwm_command[:] = normalized_action_to_signed_pwm(
            self._raw_actions,
            pwm_right=self.cfg.pwm_right,
            pwm_left=self.cfg.pwm_left,
        )

    def apply_actions(self) -> None:
        delayed_pwm = self._delay.compute(self._pwm_command)
        self._apply_pwm(delayed_pwm, enforce_rail_safety=True)

    def apply_replayed_pwm(self, pwm_applied: torch.Tensor) -> None:
        """Apply an already-realized 500 Hz PWM sample for actuator-only replay.

        The input is the real firmware's ``pwm_applied`` after delay and safety,
        so this audit path deliberately bypasses policy quantization, the command
        delay buffer, and a second rail-safety override.
        """
        pwm = torch.as_tensor(
            pwm_applied, device=self._pwm_applied.device, dtype=self._pwm_applied.dtype
        ).reshape(self._pwm_applied.shape)
        if torch.any(pwm != torch.round(pwm)):
            raise ValueError("replayed pwm_applied must contain integer PWM values")
        if torch.any(pwm > self.cfg.pwm_right) or torch.any(pwm < -self.cfg.pwm_left):
            raise ValueError("replayed pwm_applied exceeds the configured safe PWM range")
        self._apply_pwm(pwm, enforce_rail_safety=False)

    def _apply_pwm(self, pwm: torch.Tensor, *, enforce_rail_safety: bool) -> None:
        cart_pos = self._asset.data.joint_pos[:, self._joint_ids]
        pole_pos = self._asset.data.joint_pos[:, self._pole_joint_ids]
        self._update_encoder_estimator(cart_pos, pole_pos)
        cart_feature_pos = self._encoder_cart_pos
        cart_feature_vel = self._encoder_cart_vel

        if enforce_rail_safety:
            safe_pwm, _ = apply_outward_rail_safety(
                pwm, self._encoder_cart_pos, self.cfg.soft_limit_m
            )
        else:
            safe_pwm = pwm
        self._pwm_applied[:] = safe_pwm
        self._duty_applied[:] = signed_pwm_to_duty(self._pwm_applied)

        self._duty_history = torch.roll(self._duty_history, shifts=1, dims=1)
        self._velocity_history = torch.roll(self._velocity_history, shifts=1, dims=1)
        self._duty_history[:, 0] = self._duty_applied[:, 0]
        self._velocity_history[:, 0] = cart_feature_vel[:, 0]

        effective_command = asymmetric_deadzone_transform(
            self._duty_applied,
            dead_right=self.cfg.deadzone_right,
            dead_left=self.cfg.deadzone_left,
            max_right=self.cfg.pwm_right,
            max_left=self.cfg.pwm_left,
        )
        base_force = compute_bootstrap_net_force(
            effective_command,
            cart_feature_vel,
            force_right_n=self._base_force_right_n,
            force_left_n=self._base_force_left_n,
            velocity_gain_n_s_m=self._base_velocity_gain_n_s_m,
        )

        network_component = torch.zeros_like(base_force)
        if self._residual_network is not None:
            features = torch.cat(
                (
                    self._duty_history[:, self._history_lags],
                    self._velocity_history[:, self._history_lags],
                    cart_feature_pos,
                ),
                dim=1,
            )
            if self._mass_conditioned:
                normalized_mass = (
                    self._moving_mass_condition_kg - self._moving_mass_normalization_center_kg
                ) / self._moving_mass_normalization_scale_kg
                normalized_mass = torch.clamp(normalized_mass, -1.0, 1.0)
                features = torch.cat((features, normalized_mass), dim=1)
            normalized = (features - self._feature_mean) / self._feature_std
            bounded_output = torch.tanh(self._residual_network(normalized))
            if self._network_output_mode == "residual_correction":
                network_component = self._residual_limit_n * bounded_output
                force = base_force + network_component
            else:
                force = torch.where(
                    bounded_output >= 0.0,
                    self.cfg.force_limit_right_n * bounded_output,
                    self.cfg.force_limit_left_n * bounded_output,
                )
                network_component = force
        else:
            force = base_force
        self._network_component[:] = network_component
        self._force_preclamp[:] = force
        force = torch.minimum(force, torch.full_like(force, self.cfg.force_limit_right_n))
        force = torch.maximum(force, torch.full_like(force, -self.cfg.force_limit_left_n))
        self._applied_force[:] = force
        self._asset.set_joint_effort_target(force, joint_ids=self._joint_ids)

    def replay_encoder_counts(self, cart_counts: torch.Tensor, pole_counts: torch.Tensor) -> None:
        """Advance the policy estimator from externally recorded encoder counts.

        This is a passive audit entry point. It shares the exact quantization and
        fixed-step recurrence used by :meth:`apply_actions` without applying force.
        """
        cart_pos = cart_counts.to(dtype=self._encoder_cart_pos.dtype) / CART_COUNTS_PER_METER
        pole_unwrapped = pole_counts.to(dtype=self._encoder_pole_angle.dtype) * POLE_RAD_PER_COUNT
        pole_pos = torch.atan2(torch.sin(pole_unwrapped), torch.cos(pole_unwrapped))
        self._update_encoder_estimator_from_encoder_positions(cart_pos, pole_pos)

    def _quantize_joint_positions(
        self, cart_pos: torch.Tensor, pole_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cart_counts = torch.round(cart_pos * CART_COUNTS_PER_METER)
        encoder_cart_pos = cart_counts / CART_COUNTS_PER_METER
        canonical_pole = self.cfg.pole_observation_sign * pole_pos
        wrapped_pole = torch.atan2(torch.sin(canonical_pole), torch.cos(canonical_pole))
        pole_counts = torch.round(wrapped_pole / POLE_RAD_PER_COUNT)
        encoder_pole_angle = torch.atan2(
            torch.sin(pole_counts * POLE_RAD_PER_COUNT),
            torch.cos(pole_counts * POLE_RAD_PER_COUNT),
        )
        return encoder_cart_pos, encoder_pole_angle

    def _update_encoder_estimator(self, cart_pos: torch.Tensor, pole_pos: torch.Tensor) -> None:
        """Mirror the ESP32 500 Hz count differentiation and first-order filters."""
        encoder_cart_pos, encoder_pole_angle = self._quantize_joint_positions(cart_pos, pole_pos)
        self._update_encoder_estimator_from_encoder_positions(encoder_cart_pos, encoder_pole_angle)

    def _update_encoder_estimator_from_encoder_positions(
        self, encoder_cart_pos: torch.Tensor, encoder_pole_angle: torch.Tensor
    ) -> None:
        """Advance the fixed-step causal filters from canonical quantized positions."""

        raw_cart_vel = (encoder_cart_pos - self._previous_encoder_cart_pos) / self.cfg.physics_dt_s
        pole_delta = torch.atan2(
            torch.sin(encoder_pole_angle - self._previous_encoder_pole_angle),
            torch.cos(encoder_pole_angle - self._previous_encoder_pole_angle),
        )
        raw_pole_vel = pole_delta / self.cfg.physics_dt_s
        raw_cart_vel = torch.where(self._sensor_initialized, raw_cart_vel, torch.zeros_like(raw_cart_vel))
        raw_pole_vel = torch.where(self._sensor_initialized, raw_pole_vel, torch.zeros_like(raw_pole_vel))

        cart_alpha = self.cfg.physics_dt_s / (self.cfg.cart_velocity_filter_tau_s + self.cfg.physics_dt_s)
        pole_alpha = self.cfg.physics_dt_s / (self.cfg.pole_velocity_filter_tau_s + self.cfg.physics_dt_s)
        self._encoder_cart_vel += cart_alpha * (raw_cart_vel - self._encoder_cart_vel)
        self._encoder_pole_vel += pole_alpha * (raw_pole_vel - self._encoder_pole_vel)
        self._encoder_cart_pos[:] = encoder_cart_pos
        self._encoder_pole_angle[:] = encoder_pole_angle
        self._previous_encoder_cart_pos[:] = encoder_cart_pos
        self._previous_encoder_pole_angle[:] = encoder_pole_angle
        self._sensor_initialized[:] = True
        self._needs_encoder_initialization = False

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._pwm_command[env_ids] = 0.0
        self._pwm_applied[env_ids] = 0.0
        self._duty_applied[env_ids] = 0.0
        self._applied_force[env_ids] = 0.0
        self._network_component[env_ids] = 0.0
        self._force_preclamp[env_ids] = 0.0
        self._encoder_cart_pos[env_ids] = 0.0
        self._encoder_pole_angle[env_ids] = 0.0
        self._encoder_cart_vel[env_ids] = 0.0
        self._encoder_pole_vel[env_ids] = 0.0
        self._previous_encoder_cart_pos[env_ids] = 0.0
        self._previous_encoder_pole_angle[env_ids] = 0.0
        self._sensor_initialized[env_ids] = False
        self._needs_encoder_initialization = True
        self._duty_history[env_ids] = 0.0
        self._velocity_history[env_ids] = 0.0
        self._delay.reset(env_ids)
