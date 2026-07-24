"""MDP helpers owned by the direct-PWM v3 task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg
else:
    ManagerBasedRLEnv = Any
    SceneEntityCfg = Any


def _single_joint_data(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, field: str) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    data = getattr(asset.data, field)
    return data[:, asset_cfg.joint_ids]


def last_applied_pwm_duty(env: ManagerBasedRLEnv, action_term_name: str = "cart_pwm") -> torch.Tensor:
    """Return signed physical 10-bit duty after delay and safety overrides."""
    return env.action_manager.get_term(action_term_name).processed_actions


def encoder_cart_pos_500hz(env: ManagerBasedRLEnv, action_term_name: str = "cart_pwm") -> torch.Tensor:
    term = env.action_manager.get_term(action_term_name)
    term.ensure_encoder_initialized()
    return term.encoder_cart_pos


def encoder_pole_angle_500hz(env: ManagerBasedRLEnv, action_term_name: str = "cart_pwm") -> torch.Tensor:
    return env.action_manager.get_term(action_term_name).encoder_pole_angle


def encoder_cart_vel_500hz(env: ManagerBasedRLEnv, action_term_name: str = "cart_pwm") -> torch.Tensor:
    return env.action_manager.get_term(action_term_name).encoder_cart_vel


def encoder_pole_vel_500hz(env: ManagerBasedRLEnv, action_term_name: str = "cart_pwm") -> torch.Tensor:
    return env.action_manager.get_term(action_term_name).encoder_pole_vel


def applied_pwm_integer(env: ManagerBasedRLEnv, action_term_name: str = "cart_pwm") -> torch.Tensor:
    """Expose integer signed PWM for logging/debug, not policy normalization."""
    return env.action_manager.get_term(action_term_name).pwm_applied


def randomize_cart_and_actuator_moving_mass(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    moving_mass_range_kg: tuple[float, float],
    pole_mass_kg: float,
    asset_cfg: SceneEntityCfg,
    action_term_name: str = "cart_pwm",
) -> None:
    """Sample one moving mass per episode and apply it to physics and actuator together."""
    lower, upper = moving_mass_range_kg
    if not 0.0 < lower <= upper or lower <= pole_mass_kg:
        raise ValueError("moving mass range must be positive, ordered, and exceed pole mass")

    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids_device = torch.arange(env.scene.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids_device = env_ids.to(device=env.device, dtype=torch.long)
    env_ids_cpu = env_ids_device.cpu()

    body_ids = asset_cfg.body_ids
    if body_ids == slice(None):
        raise ValueError("moving-mass event requires exactly one named cart body")
    if len(body_ids) != 1:
        raise ValueError(f"moving-mass event requires one cart body, got {body_ids}")
    body_ids_cpu = torch.as_tensor(body_ids, device="cpu", dtype=torch.long)

    moving_mass = torch.empty((len(env_ids_cpu), 1), device="cpu").uniform_(lower, upper)
    cart_body_mass = moving_mass - pole_mass_kg
    masses = asset.root_physx_view.get_masses()
    masses[env_ids_cpu[:, None], body_ids_cpu] = cart_body_mass
    asset.root_physx_view.set_masses(masses, env_ids_cpu)

    ratios = cart_body_mass / asset.data.default_mass[env_ids_cpu[:, None], body_ids_cpu]
    inertias = asset.root_physx_view.get_inertias()
    inertias[env_ids_cpu[:, None], body_ids_cpu] = (
        asset.data.default_inertia[env_ids_cpu[:, None], body_ids_cpu] * ratios[..., None]
    )
    asset.root_physx_view.set_inertias(inertias, env_ids_cpu)

    action_term = env.action_manager.get_term(action_term_name)
    is_randomized = upper > lower
    if is_randomized and not action_term.mass_conditioned:
        raise RuntimeError("moving-mass randomization requires a mass-conditioned actuator artifact")
    action_term.set_moving_mass_condition(moving_mass.to(env.device), env_ids_device)


def reset_pole_joints_mixed_hard_quadrants(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    nominal_position_range: tuple[float, float],
    nominal_velocity_range: tuple[float, float],
    hard_position_range: tuple[float, float],
    hard_velocity_range: tuple[float, float],
    hard_env_fraction: float = 0.40,
) -> None:
    """Reset 60% nominal pole states and 40% hard ``++``/``--`` states.

    The hard cases use matching angle/velocity signs: positive angle with
    positive velocity, or negative angle with negative velocity. This targets
    the two weakest hard-combo quadrants without changing the normal reset
    distribution for the remaining environments.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids.numel() == 0:
        return
    if isinstance(asset_cfg.joint_ids, slice) or len(asset_cfg.joint_ids) != 1:
        raise ValueError("mixed hard pole reset requires exactly one explicit joint")

    device = asset.device
    env_ids = env_ids.to(device=device, dtype=torch.long)
    count = int(env_ids.numel())
    joint_ids = asset_cfg.joint_ids
    position = asset.data.default_joint_pos[env_ids[:, None], joint_ids].clone()
    velocity = asset.data.default_joint_vel[env_ids[:, None], joint_ids].clone()
    position += torch.empty_like(position).uniform_(*nominal_position_range)
    velocity += torch.empty_like(velocity).uniform_(*nominal_velocity_range)

    hard_fraction = min(max(float(hard_env_fraction), 0.0), 1.0)
    hard_count = int(round(count * hard_fraction))
    hard_mask = torch.zeros(count, device=device, dtype=torch.bool)
    if hard_count:
        hard_mask[torch.randperm(count, device=device)[:hard_count]] = True
        magnitudes_position = torch.empty(hard_count, device=device).uniform_(*hard_position_range)
        magnitudes_velocity = torch.empty(hard_count, device=device).uniform_(*hard_velocity_range)
        signs = torch.where(
            torch.arange(hard_count, device=device) % 2 == 0,
            torch.ones(hard_count, device=device),
            -torch.ones(hard_count, device=device),
        )
        position[hard_mask, 0] = signs * magnitudes_position
        velocity[hard_mask, 0] = signs * magnitudes_velocity

    position_limits = asset.data.soft_joint_pos_limits[env_ids[:, None], joint_ids]
    velocity_limits = asset.data.soft_joint_vel_limits[env_ids[:, None], joint_ids]
    position = position.clamp(position_limits[..., 0], position_limits[..., 1])
    velocity = velocity.clamp(-velocity_limits, velocity_limits)
    asset.write_joint_state_to_sim(position, velocity, joint_ids=joint_ids, env_ids=env_ids)

    state = getattr(env, "_v3_mixed_reset_state", None)
    if state is None or state["hard"].shape[0] != env.scene.num_envs:
        state = {
            "hard": torch.zeros(env.scene.num_envs, device=device, dtype=torch.bool),
            "quadrant": torch.full((env.scene.num_envs,), -1, device=device, dtype=torch.long),
        }
        setattr(env, "_v3_mixed_reset_state", state)
    selected_quadrants = torch.where(position[:, 0] >= 0.0, torch.zeros(count, device=device, dtype=torch.long), torch.full((count,), 3, device=device, dtype=torch.long))
    state["hard"][env_ids] = hard_mask
    state["quadrant"][env_ids] = torch.where(hard_mask, selected_quadrants, torch.full_like(selected_quadrants, -1))


def sample_real_recovery_offsets(
    count: int,
    *,
    device: torch.device,
    recovery_fraction: float = 0.30,
) -> dict[str, torch.Tensor]:
    """Sample nominal resets plus a bounded envelope derived from real startup traces."""
    if count < 0:
        raise ValueError("count must be non-negative")
    fraction = min(max(float(recovery_fraction), 0.0), 1.0)
    cart_pos = torch.empty(count, device=device).uniform_(-0.08, 0.08)
    cart_vel = torch.empty(count, device=device).uniform_(-0.05, 0.05)
    pole_angle = torch.empty(count, device=device).uniform_(-math.radians(6.0), math.radians(6.0))
    pole_vel = torch.empty(count, device=device).uniform_(-0.25, 0.25)
    recovery = torch.zeros(count, device=device, dtype=torch.bool)
    pole_quadrant = torch.full((count,), -1, device=device, dtype=torch.long)

    recovery_count = int(round(count * fraction))
    if recovery_count:
        selected = torch.randperm(count, device=device)[:recovery_count]
        recovery[selected] = True
        quadrant = torch.arange(recovery_count, device=device, dtype=torch.long).remainder(4)
        pole_quadrant[selected] = quadrant
        angle_sign = torch.where(quadrant < 2, 1.0, -1.0)
        velocity_sign = torch.where((quadrant == 0) | (quadrant == 2), 1.0, -1.0)
        cart_velocity_sign = torch.where(quadrant.remainder(2) == 0, 1.0, -1.0)
        cart_pos[selected] = torch.empty(recovery_count, device=device).uniform_(-0.12, 0.12)
        cart_vel[selected] = cart_velocity_sign * torch.empty(recovery_count, device=device).uniform_(0.25, 0.55)
        pole_angle[selected] = angle_sign * torch.empty(recovery_count, device=device).uniform_(
            math.radians(0.5), math.radians(7.0)
        )
        pole_vel[selected] = velocity_sign * torch.empty(recovery_count, device=device).uniform_(0.8, 2.0)

    return {
        "cart_pos_m": cart_pos,
        "cart_vel_m_s": cart_vel,
        "pole_angle_rad": pole_angle,
        "pole_vel_rad_s": pole_vel,
        "recovery": recovery,
        "pole_quadrant": pole_quadrant,
    }


def reset_cartpole_joints_mixed_real_recovery(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    cart_asset_cfg: SceneEntityCfg,
    pole_asset_cfg: SceneEntityCfg,
    recovery_fraction: float = 0.30,
) -> None:
    """Reset both joints atomically with nominal and real-derived recovery states."""
    if env_ids.numel() == 0:
        return
    if cart_asset_cfg.name != pole_asset_cfg.name:
        raise ValueError("real recovery reset requires one cartpole articulation")
    asset = env.scene[cart_asset_cfg.name]
    env_ids = env_ids.to(device=asset.device, dtype=torch.long)
    cart_joint_id = _one_joint_id(cart_asset_cfg, "cart")
    pole_joint_id = _one_joint_id(pole_asset_cfg, "pole")
    sampled = sample_real_recovery_offsets(
        int(env_ids.numel()), device=asset.device, recovery_fraction=recovery_fraction
    )
    joint_ids = [cart_joint_id, pole_joint_id]
    position = asset.data.default_joint_pos[env_ids][:, joint_ids].clone()
    velocity = asset.data.default_joint_vel[env_ids][:, joint_ids].clone()
    position[:, 0] += sampled["cart_pos_m"]
    position[:, 1] += sampled["pole_angle_rad"]
    velocity[:, 0] += sampled["cart_vel_m_s"]
    velocity[:, 1] += sampled["pole_vel_rad_s"]
    position_limits = asset.data.soft_joint_pos_limits[env_ids][:, joint_ids]
    velocity_limits = asset.data.soft_joint_vel_limits[env_ids][:, joint_ids]
    position = position.clamp(position_limits[..., 0], position_limits[..., 1])
    velocity = velocity.clamp(-velocity_limits, velocity_limits)
    asset.write_joint_state_to_sim(position, velocity, joint_ids=joint_ids, env_ids=env_ids)

    state = getattr(env, "_v3_real_recovery_reset_state", None)
    if state is None or state["recovery"].shape[0] != env.scene.num_envs:
        state = {
            "recovery": torch.zeros(env.scene.num_envs, device=asset.device, dtype=torch.bool),
            "pole_quadrant": torch.full((env.scene.num_envs,), -1, device=asset.device, dtype=torch.long),
        }
        setattr(env, "_v3_real_recovery_reset_state", state)
    state["recovery"][env_ids] = sampled["recovery"]
    state["pole_quadrant"][env_ids] = sampled["pole_quadrant"]


def _validate_uniform_range(name: str, value: tuple[float, float], *, positive: bool = False) -> None:
    lower, upper = value
    if lower > upper or (positive and lower <= 0.0):
        raise ValueError(f"{name} must be ordered{', positive' if positive else ''}")


def _one_body_id(asset_cfg: SceneEntityCfg, label: str) -> torch.Tensor:
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        raise ValueError(f"{label} randomization requires one named body")
    body_ids = torch.as_tensor(body_ids, dtype=torch.long, device="cpu").reshape(-1)
    if body_ids.numel() != 1:
        raise ValueError(f"{label} randomization requires exactly one body, got {body_ids.tolist()}")
    return body_ids


def _one_joint_id(asset_cfg: SceneEntityCfg, label: str) -> int:
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        raise ValueError(f"{label} randomization requires one named joint")
    joint_ids = torch.as_tensor(joint_ids, dtype=torch.long, device="cpu").reshape(-1)
    if joint_ids.numel() != 1:
        raise ValueError(f"{label} randomization requires exactly one joint, got {joint_ids.tolist()}")
    return int(joint_ids.item())


def _selected_env_ids(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    if env_ids is None:
        device_ids = torch.arange(env.scene.num_envs, device=env.device, dtype=torch.long)
    else:
        device_ids = env_ids.to(device=env.device, dtype=torch.long).reshape(-1)
    return device_ids, device_ids.cpu()


def randomize_combined_cartpole_dr(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    moving_mass_range_kg: tuple[float, float],
    pole_mass_range_kg: tuple[float, float],
    pole_length_tip_range_m: tuple[float, float],
    pole_com_length_range_m: tuple[float, float],
    pole_com_x_range_m: tuple[float, float],
    pole_com_y_range_m: tuple[float, float],
    pole_inertia_scale_range: tuple[float, float],
    pole_izz_range_kg_m2: tuple[float, float],
    pole_joint_damping_range: tuple[float, float],
    pole_joint_friction_range: tuple[float, float],
    pole_joint_armature_range: tuple[float, float],
    cart_asset_cfg: SceneEntityCfg,
    pole_asset_cfg: SceneEntityCfg,
    pole_joint_cfg: SceneEntityCfg,
    action_term_name: str = "cart_pwm",
    nominal_pole_length_tip_m: float = 0.373,
    nominal_pole_ixx_com_kg_m2: float = 0.003,
    nominal_pole_iyy_com_kg_m2: float = 0.0015,
    nominal_pole_izz_com_kg_m2: float = 3.9e-6,
    command_delay_randomization: bool = False,
    command_delay_nominal_steps: int = 2,
    command_delay_choices: tuple[int, ...] = (1, 2),
    command_delay_probabilities: tuple[float, ...] = (0.3125, 0.6875),
) -> None:
    """Atomically sample and apply the approved V3 episode physics contract.

    The USD pole body uses local ``z`` for both its center-of-mass offset and
    its length direction.  COM is therefore written as ``(x, y, z)`` directly.
    Per-environment geometry scaling is not safe for this replicated
    articulation, so tip length is represented by its physically correlated
    length-squared inertia effect; the collider mesh itself remains nominal.
    """
    ranges = {
        "moving_mass_range_kg": moving_mass_range_kg,
        "pole_mass_range_kg": pole_mass_range_kg,
        "pole_length_tip_range_m": pole_length_tip_range_m,
        "pole_com_length_range_m": pole_com_length_range_m,
        "pole_com_x_range_m": pole_com_x_range_m,
        "pole_com_y_range_m": pole_com_y_range_m,
        "pole_inertia_scale_range": pole_inertia_scale_range,
        "pole_izz_range_kg_m2": pole_izz_range_kg_m2,
        "pole_joint_damping_range": pole_joint_damping_range,
        "pole_joint_friction_range": pole_joint_friction_range,
        "pole_joint_armature_range": pole_joint_armature_range,
    }
    for name, value in ranges.items():
        _validate_uniform_range(name, value, positive=name != "pole_com_x_range_m" and name != "pole_com_y_range_m")
    if len(command_delay_choices) != len(command_delay_probabilities):
        raise ValueError("command delay choices and probabilities must have the same length")
    if abs(sum(command_delay_probabilities) - 1.0) > 1.0e-9:
        raise ValueError("command delay probabilities must sum to one")
    if nominal_pole_length_tip_m <= 0.0:
        raise ValueError("nominal_pole_length_tip_m must be positive")

    asset = env.scene[cart_asset_cfg.name]
    if pole_asset_cfg.name != cart_asset_cfg.name or pole_joint_cfg.name != cart_asset_cfg.name:
        raise ValueError("combined cartpole DR requires one articulation asset")
    cart_body_id = _one_body_id(cart_asset_cfg, "cart")
    pole_body_id = _one_body_id(pole_asset_cfg, "pole")
    pole_joint_id = _one_joint_id(pole_joint_cfg, "pole joint")
    env_ids_device, env_ids_cpu = _selected_env_ids(env, env_ids)
    sample_count = len(env_ids_cpu)

    # Evaluation can install a deterministic endpoint covering bank before reset.
    # Training and broad evaluation leave this unset and use ordinary episode draws.
    override = getattr(env, "_v3_combined_dr_override", None)

    def sample_or_override(name: str, value_range: tuple[float, float], device: torch.device) -> torch.Tensor:
        if override is not None and name in override:
            values = torch.as_tensor(override[name], device=device, dtype=torch.float32).reshape(-1)
            if values.shape[0] != env.scene.num_envs:
                raise ValueError(f"{name} override must have one value per environment")
            return values[env_ids_device.to(device=device)]
        return torch.empty(sample_count, device=device).uniform_(*value_range)

    moving_mass = sample_or_override("moving_mass_total_kg", moving_mass_range_kg, torch.device("cpu"))
    pole_mass = sample_or_override("pole_mass_kg", pole_mass_range_kg, torch.device("cpu"))
    cart_mass = moving_mass - pole_mass
    if torch.any(cart_mass <= 0.0):
        raise ValueError("combined mass ranges produce a non-positive cart mass")
    pole_tip_length = sample_or_override("pole_length_tip_m", pole_length_tip_range_m, torch.device("cpu"))
    pole_com_length = sample_or_override("pole_com_length_m", pole_com_length_range_m, torch.device("cpu"))
    if torch.any(pole_com_length <= 0.0) or torch.any(pole_com_length >= pole_tip_length):
        raise ValueError("every sampled pole COM length must satisfy 0 < COM length < tip length")
    pole_com_x = sample_or_override("pole_com_x_m", pole_com_x_range_m, torch.device("cpu"))
    pole_com_y = sample_or_override("pole_com_y_m", pole_com_y_range_m, torch.device("cpu"))
    pole_inertia_scale = sample_or_override("pole_inertia_scale", pole_inertia_scale_range, torch.device("cpu"))
    pole_izz = sample_or_override("pole_izz_com_kg_m2", pole_izz_range_kg_m2, torch.device("cpu"))
    pole_damping = sample_or_override("pole_joint_damping", pole_joint_damping_range, env.device)
    pole_friction = sample_or_override("pole_joint_friction", pole_joint_friction_range, env.device)
    pole_armature = sample_or_override("pole_joint_armature", pole_joint_armature_range, env.device)

    masses = asset.root_physx_view.get_masses()
    masses[env_ids_cpu[:, None], cart_body_id] = cart_mass[:, None]
    masses[env_ids_cpu[:, None], pole_body_id] = pole_mass[:, None]
    asset.root_physx_view.set_masses(masses, env_ids_cpu)

    inertias = asset.root_physx_view.get_inertias()
    default_inertia = asset.data.default_inertia.to(device="cpu")
    cart_default_mass = asset.data.default_mass.to(device="cpu")[env_ids_cpu[:, None], cart_body_id]
    cart_ratios = cart_mass[:, None] / cart_default_mass
    inertias[env_ids_cpu[:, None], cart_body_id] = (
        default_inertia[env_ids_cpu[:, None], cart_body_id] * cart_ratios[..., None]
    )
    pole_inertia = default_inertia[env_ids_cpu[:, None], pole_body_id].clone()
    length_scale_sq = (pole_tip_length / nominal_pole_length_tip_m) ** 2
    shared_scale = pole_inertia_scale * length_scale_sq
    pole_inertia[..., 0] = (nominal_pole_ixx_com_kg_m2 * shared_scale)[:, None]
    pole_inertia[..., 4] = (nominal_pole_iyy_com_kg_m2 * shared_scale)[:, None]
    pole_inertia[..., 8] = pole_izz[:, None]
    inertias[env_ids_cpu[:, None], pole_body_id] = pole_inertia
    asset.root_physx_view.set_inertias(inertias, env_ids_cpu)

    default_coms = getattr(asset, "_v3_default_coms", None)
    current_coms = asset.root_physx_view.get_coms()
    if default_coms is None or default_coms.shape != current_coms.shape:
        default_coms = current_coms.clone()
        setattr(asset, "_v3_default_coms", default_coms)
    coms = default_coms.clone()
    coms[env_ids_cpu, pole_body_id, 0] = pole_com_x
    coms[env_ids_cpu, pole_body_id, 1] = pole_com_y
    # USD pole length and COM are along local z. Keep the quaternion unchanged.
    coms[env_ids_cpu, pole_body_id, 2] = pole_com_length
    asset.root_physx_view.set_coms(coms, env_ids_cpu)

    joint_ids = [pole_joint_id]
    asset.write_joint_damping_to_sim(pole_damping[:, None], joint_ids=joint_ids, env_ids=env_ids_device)
    asset.write_joint_friction_coefficient_to_sim(
        pole_friction[:, None], joint_ids=joint_ids, env_ids=env_ids_device
    )
    asset.write_joint_armature_to_sim(pole_armature[:, None], joint_ids=joint_ids, env_ids=env_ids_device)

    action_term = env.action_manager.get_term(action_term_name)
    if moving_mass_range_kg[0] < moving_mass_range_kg[1] and not action_term.mass_conditioned:
        raise RuntimeError("moving-mass randomization requires a mass-conditioned actuator artifact")
    action_term.set_moving_mass_condition(moving_mass[:, None].to(env.device), env_ids_device)
    if command_delay_randomization and override is not None and "command_delay_steps" in override:
        delay_steps = torch.as_tensor(
            override["command_delay_steps"], device=env.device, dtype=torch.long
        ).reshape(-1)[env_ids_device]
        action_term.set_command_delay_steps(delay_steps, env_ids_device)
    elif command_delay_randomization:
        action_term.sample_command_delay_steps(
            env_ids_device,
            choices=command_delay_choices,
            probabilities=command_delay_probabilities,
        )
    else:
        action_term.set_command_delay_steps(command_delay_nominal_steps, env_ids_device)

    state = getattr(env, "_v3_combined_dr_state", None)
    if state is None or any(value.shape[0] != env.scene.num_envs for value in state.values()):
        state = {
            "moving_mass_total_kg": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_mass_kg": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "cart_mass_kg": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_length_tip_m": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_com_length_m": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_com_x_m": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_com_y_m": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_inertia_scale": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_izz_com_kg_m2": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_joint_damping": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_joint_friction": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "pole_joint_armature": torch.full((env.scene.num_envs,), float("nan"), device=env.device),
            "command_delay_steps": torch.full((env.scene.num_envs,), command_delay_nominal_steps, device=env.device, dtype=torch.long),
        }
        setattr(env, "_v3_combined_dr_state", state)
    state_values = {
        "moving_mass_total_kg": moving_mass,
        "pole_mass_kg": pole_mass,
        "cart_mass_kg": cart_mass,
        "pole_length_tip_m": pole_tip_length,
        "pole_com_length_m": pole_com_length,
        "pole_com_x_m": pole_com_x,
        "pole_com_y_m": pole_com_y,
        "pole_inertia_scale": pole_inertia_scale,
        "pole_izz_com_kg_m2": pole_izz,
        "pole_joint_damping": pole_damping,
        "pole_joint_friction": pole_friction,
        "pole_joint_armature": pole_armature,
        "command_delay_steps": action_term.command_delay_steps[env_ids_device],
    }
    for key, value in state_values.items():
        state[key][env_ids_device] = value.to(env.device)


def eureka_190019_survival_bonus(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    cart_pos = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return torch.ones_like(cart_pos)


def eureka_190019_pole_upright_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    temperature: float = 0.2,
) -> torch.Tensor:
    pole_angle = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return torch.exp(-torch.abs(pole_angle) / temperature)


def eureka_190019_cart_center_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    temperature: float = 0.08,
) -> torch.Tensor:
    cart_pos = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return torch.exp(-torch.abs(cart_pos) / temperature)


def eureka_190019_pole_boundary_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    fail_threshold_rad: float = 0.628,
) -> torch.Tensor:
    pole_angle = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return (torch.abs(pole_angle) / fail_threshold_rad) ** 2


def eureka_190019_cart_boundary_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    fail_threshold_m: float = 0.22,
) -> torch.Tensor:
    cart_pos = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return (torch.abs(cart_pos) / fail_threshold_m) ** 2


def cart_tare_deadband_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    deadband_m: float = 0.01,
    scale_m: float = 0.10,
) -> torch.Tensor:
    """Penalize cart displacement outside a small tare-centered deadband."""
    if deadband_m < 0.0 or scale_m <= 0.0:
        raise ValueError("tare deadband must be non-negative and scale must be positive")
    cart_pos = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return (torch.relu(cart_pos.abs() - deadband_m) / scale_m) ** 2


def cart_real_rail_barrier_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    start_m: float = 0.12,
    limit_m: float = 0.20,
) -> torch.Tensor:
    """Apply a zero-in-center barrier that reaches one at the real safety limit."""
    if not 0.0 <= start_m < limit_m:
        raise ValueError("rail barrier requires 0 <= start_m < limit_m")
    cart_pos = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    return (torch.relu(cart_pos.abs() - start_m) / (limit_m - start_m)) ** 2


def outward_cart_velocity_near_rail_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    start_m: float = 0.10,
    limit_m: float = 0.20,
    velocity_scale_m_s: float = 0.50,
) -> torch.Tensor:
    """Penalize only outward cart motion, increasingly as the real rail nears."""
    if not 0.0 <= start_m < limit_m or velocity_scale_m_s <= 0.0:
        raise ValueError("outward velocity cost requires ordered rail bounds and positive velocity scale")
    cart_pos = _single_joint_data(env, asset_cfg, "joint_pos").squeeze(-1)
    cart_vel = _single_joint_data(env, asset_cfg, "joint_vel").squeeze(-1)
    rail_gate = torch.relu(cart_pos.abs() - start_m) / (limit_m - start_m)
    outward_velocity = torch.relu(torch.sign(cart_pos) * cart_vel) / velocity_scale_m_s
    return rail_gate * outward_velocity**2


def eureka_190019_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    scale: float = 0.005,
) -> torch.Tensor:
    joint_vel = _single_joint_data(env, asset_cfg, "joint_vel").squeeze(-1)
    return scale * joint_vel**2


def eureka_190019_action_smoothness_l2(
    env: ManagerBasedRLEnv,
    scale: float = 0.001,
) -> torch.Tensor:
    action_diff = env.action_manager.action - env.action_manager.prev_action
    return scale * torch.sum(action_diff**2, dim=-1)


def pwm_magnitude_l2(
    env: ManagerBasedRLEnv,
    action_term_name: str = "cart_pwm",
) -> torch.Tensor:
    """Return squared normalized logical PWM command for each environment."""
    action = env.action_manager.get_term(action_term_name).raw_actions
    return torch.sum(torch.clamp(action, -1.0, 1.0) ** 2, dim=-1)


def pwm_delta_l2(
    env: ManagerBasedRLEnv,
    action_term_name: str = "cart_pwm",
) -> torch.Tensor:
    """Return squared change between current and previous normalized commands."""
    action = env.action_manager.get_term(action_term_name).raw_actions
    current = torch.clamp(action, -1.0, 1.0)
    previous = torch.clamp(env.action_manager.prev_action, -1.0, 1.0)
    return torch.sum((current - previous) ** 2, dim=-1)


def high_magnitude_reversal(
    env: ManagerBasedRLEnv,
    action_term_name: str = "cart_pwm",
) -> torch.Tensor:
    """Penalize opposite-sign commands in proportion to both magnitudes."""
    action = env.action_manager.get_term(action_term_name).raw_actions
    current = torch.clamp(action, -1.0, 1.0)
    previous = torch.clamp(env.action_manager.prev_action, -1.0, 1.0)
    return torch.sum(torch.relu(-current * previous), dim=-1)


def calm_pwm_excess_l2(
    env: ManagerBasedRLEnv,
    action_term_name: str = "cart_pwm",
    pwm_envelope: float = 500.0,
    pwm_limit: float = 910.0,
    pole_angle_limit_rad: float = math.radians(5.0),
    pole_velocity_limit_rad_s: float = 0.8,
    cart_position_limit_m: float = 0.10,
    cart_velocity_limit_m_s: float = 0.15,
) -> torch.Tensor:
    """Penalize command magnitude above the real-PID envelope in calm states."""
    term = env.action_manager.get_term(action_term_name)
    calm = (
        (term.encoder_pole_angle.abs() <= pole_angle_limit_rad)
        & (term.encoder_pole_vel.abs() <= pole_velocity_limit_rad_s)
        & (term.encoder_cart_pos.abs() <= cart_position_limit_m)
        & (term.encoder_cart_vel.abs() <= cart_velocity_limit_m_s)
    )
    excess = torch.relu((term.pwm_command.abs() - pwm_envelope) / (pwm_limit - pwm_envelope))
    return torch.sum(calm.to(excess.dtype) * excess**2, dim=-1)


def cart_tare_return_velocity_l2(
    env: ManagerBasedRLEnv,
    action_term_name: str = "cart_pwm",
    return_rate_s_inv: float = 2.0,
    max_return_velocity_m_s: float = 0.25,
    velocity_scale_m_s: float = 0.25,
    pole_angle_limit_rad: float = math.radians(6.0),
    pole_velocity_limit_rad_s: float = 1.5,
) -> torch.Tensor:
    """Track a damped cart velocity target toward tare while the pole is recoverable."""
    if return_rate_s_inv <= 0.0 or max_return_velocity_m_s <= 0.0 or velocity_scale_m_s <= 0.0:
        raise ValueError("tare return rates and velocity scales must be positive")
    term = env.action_manager.get_term(action_term_name)
    desired_velocity = torch.clamp(
        -return_rate_s_inv * term.encoder_cart_pos,
        -max_return_velocity_m_s,
        max_return_velocity_m_s,
    )
    pole_recoverable = (
        (term.encoder_pole_angle.abs() <= pole_angle_limit_rad)
        & (term.encoder_pole_vel.abs() <= pole_velocity_limit_rad_s)
    )
    velocity_error = (term.encoder_cart_vel - desired_velocity) / velocity_scale_m_s
    return torch.sum(pole_recoverable.to(velocity_error.dtype) * velocity_error**2, dim=-1)


def joint_pos_at_or_outside_manual_limit(
    env: ManagerBasedRLEnv,
    bounds: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    joint_pos = _single_joint_data(env, asset_cfg, "joint_pos")
    above_or_at_upper = torch.any(joint_pos >= bounds[1], dim=1)
    below_or_at_lower = torch.any(joint_pos <= bounds[0], dim=1)
    return torch.logical_or(above_or_at_upper, below_or_at_lower)
