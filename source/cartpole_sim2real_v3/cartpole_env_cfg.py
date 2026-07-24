"""Isaac-Cartpole-Sim2Real-v3 direct-PWM environment configuration."""

from __future__ import annotations

import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

import isaaclab.envs.mdp as mdp

from . import mdp as sim2real_mdp
from .actions import PwmActionTermCfg
from .cartpole import CARTPOLE_CFG
from .reward_candidates import apply_reward_candidate


DEFAULT_V3_ACTUATOR_DIR = (
    Path(__file__).resolve().parents[2]
    / "artifacts/v3_actuator_mass_conditioned_0325_0360"
    / "window21_k5_limit1p8_weight3/seed_20260801"
)


@configclass
class CartpoleSim2RealV3SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    robot: ArticulationCfg = CARTPOLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


@configclass
class CartpoleSim2RealV3ActionsCfg:
    cart_pwm = PwmActionTermCfg(
        asset_name="robot",
        joint_names=["slider_to_cart"],
        pole_joint_names=["cart_to_pole"],
    )


@configclass
class CartpoleSim2RealV3ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        cart_pos = ObsTerm(
            func=sim2real_mdp.encoder_cart_pos_500hz,
            params={"action_term_name": "cart_pwm"},
        )
        pole_angle = ObsTerm(
            func=sim2real_mdp.encoder_pole_angle_500hz,
            params={"action_term_name": "cart_pwm"},
        )
        cart_vel = ObsTerm(
            func=sim2real_mdp.encoder_cart_vel_500hz,
            params={"action_term_name": "cart_pwm"},
        )
        pole_vel = ObsTerm(
            func=sim2real_mdp.encoder_pole_vel_500hz,
            params={"action_term_name": "cart_pwm"},
        )
        last_pwm_applied = ObsTerm(
            func=sim2real_mdp.last_applied_pwm_duty,
            params={"action_term_name": "cart_pwm"},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class CartpoleSim2RealV3EventCfg:
    """Balance-only initial-state distribution owned by v3."""

    reset_cart_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "position_range": (-0.08, 0.08),
            "velocity_range": (-0.05, 0.05),
        },
    )
    reset_pole_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "position_range": (-math.radians(6.0), math.radians(6.0)),
            "velocity_range": (-0.25, 0.25),
        },
    )
    randomize_moving_mass = EventTerm(
        func=sim2real_mdp.randomize_combined_cartpole_dr,
        mode="reset",
        params={
            "moving_mass_range_kg": (0.325, 0.360),
            "pole_mass_range_kg": (0.146, 0.160),
            "pole_length_tip_range_m": (0.365, 0.383),
            "pole_com_length_range_m": (0.160, 0.170),
            "pole_com_x_range_m": (-0.001, 0.001),
            "pole_com_y_range_m": (-0.002, 0.002),
            "pole_inertia_scale_range": (0.9, 1.1),
            "pole_izz_range_kg_m2": (2.0e-6, 6.0e-6),
            "pole_joint_damping_range": (2.1285e-6, 2.2715e-6),
            "pole_joint_friction_range": (4.75e-7, 5.25e-7),
            "pole_joint_armature_range": (0.001845, 0.002755),
            "cart_asset_cfg": SceneEntityCfg("robot", body_names=["cart"]),
            "pole_asset_cfg": SceneEntityCfg("robot", body_names=["pole"]),
            "pole_joint_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "action_term_name": "cart_pwm",
            "nominal_pole_length_tip_m": 0.373,
            "nominal_pole_ixx_com_kg_m2": 0.003,
            "nominal_pole_iyy_com_kg_m2": 0.0015,
            "nominal_pole_izz_com_kg_m2": 3.9e-6,
            "command_delay_randomization": False,
            "command_delay_nominal_steps": 2,
            "command_delay_choices": (1, 2),
            "command_delay_probabilities": (0.3125, 0.6875),
        },
    )


@configclass
class CartpoleSim2RealV3RewardsCfg:
    """V3-owned copy of the frozen eureka_best balance objective."""

    eureka_190019_survival = RewTerm(
        func=sim2real_mdp.eureka_190019_survival_bonus,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"])},
    )
    eureka_190019_pole_upright = RewTerm(
        func=sim2real_mdp.eureka_190019_pole_upright_exp,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "temperature": 0.2,
        },
    )
    eureka_190019_cart_center = RewTerm(
        func=sim2real_mdp.eureka_190019_cart_center_exp,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "temperature": 0.08,
        },
    )
    eureka_190019_pole_boundary = RewTerm(
        func=sim2real_mdp.eureka_190019_pole_boundary_l2,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "fail_threshold_rad": 0.628,
        },
    )
    eureka_190019_cart_boundary = RewTerm(
        func=sim2real_mdp.eureka_190019_cart_boundary_l2,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "fail_threshold_m": 0.22,
        },
    )
    eureka_190019_pole_vel = RewTerm(
        func=sim2real_mdp.eureka_190019_joint_vel_l2,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "scale": 0.005,
        },
    )
    eureka_190019_cart_vel = RewTerm(
        func=sim2real_mdp.eureka_190019_joint_vel_l2,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "scale": 0.005,
        },
    )
    eureka_190019_action_smoothness = RewTerm(
        func=sim2real_mdp.eureka_190019_action_smoothness_l2,
        weight=-0.01,
        params={"scale": 0.001},
    )
    pwm_magnitude_l2 = RewTerm(
        func=sim2real_mdp.pwm_magnitude_l2,
        weight=0.0,
        params={"action_term_name": "cart_pwm"},
    )
    pwm_delta_l2 = RewTerm(
        func=sim2real_mdp.pwm_delta_l2,
        weight=0.0,
        params={"action_term_name": "cart_pwm"},
    )
    high_magnitude_reversal = RewTerm(
        func=sim2real_mdp.high_magnitude_reversal,
        weight=0.0,
        params={"action_term_name": "cart_pwm"},
    )
    calm_pwm_excess_l2 = RewTerm(
        func=sim2real_mdp.calm_pwm_excess_l2,
        weight=0.0,
        params={
            "action_term_name": "cart_pwm",
            "pwm_envelope": 500.0,
            "pwm_limit": 910.0,
            "pole_angle_limit_rad": math.radians(5.0),
            "pole_velocity_limit_rad_s": 0.8,
            "cart_position_limit_m": 0.10,
            "cart_velocity_limit_m_s": 0.15,
        },
    )
    cart_tare_deadband_l2 = RewTerm(
        func=sim2real_mdp.cart_tare_deadband_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "deadband_m": 0.01,
            "scale_m": 0.10,
        },
    )
    cart_real_rail_barrier_l2 = RewTerm(
        func=sim2real_mdp.cart_real_rail_barrier_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "start_m": 0.12,
            "limit_m": 0.20,
        },
    )
    outward_cart_velocity_l2 = RewTerm(
        func=sim2real_mdp.outward_cart_velocity_near_rail_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "start_m": 0.10,
            "limit_m": 0.20,
            "velocity_scale_m_s": 0.50,
        },
    )
    cart_tare_return_velocity_l2 = RewTerm(
        func=sim2real_mdp.cart_tare_return_velocity_l2,
        weight=0.0,
        params={
            "action_term_name": "cart_pwm",
            "return_rate_s_inv": 2.0,
            "max_return_velocity_m_s": 0.25,
            "velocity_scale_m_s": 0.25,
            "pole_angle_limit_rad": math.radians(6.0),
            "pole_velocity_limit_rad_s": 1.5,
        },
    )


@configclass
class CartpoleSim2RealV3TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    cart_out_of_bounds = DoneTerm(
        func=sim2real_mdp.joint_pos_at_or_outside_manual_limit,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
            "bounds": (-0.22, 0.22),
        },
    )
    pole_out_of_bounds = DoneTerm(
        func=sim2real_mdp.joint_pos_at_or_outside_manual_limit,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "bounds": (-math.radians(36.0), math.radians(36.0)),
        },
    )


@configclass
class CartpoleSim2RealV3EnvCfg(ManagerBasedRLEnvCfg):
    scene: CartpoleSim2RealV3SceneCfg = CartpoleSim2RealV3SceneCfg(num_envs=4096, env_spacing=4.0)
    observations: CartpoleSim2RealV3ObservationsCfg = CartpoleSim2RealV3ObservationsCfg()
    actions: CartpoleSim2RealV3ActionsCfg = CartpoleSim2RealV3ActionsCfg()
    events: CartpoleSim2RealV3EventCfg = CartpoleSim2RealV3EventCfg()
    rewards: CartpoleSim2RealV3RewardsCfg = CartpoleSim2RealV3RewardsCfg()
    terminations: CartpoleSim2RealV3TerminationsCfg = CartpoleSim2RealV3TerminationsCfg()
    reward_candidate: str = "baseline"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 10
        self.episode_length_s = float(os.environ.get("CARTPOLE_SIM2REAL_EPISODE_LENGTH_S", "15"))
        self.viewer.eye = (8.0, 0.0, 5.0)
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        reward_candidate = os.environ.get("CARTPOLE_V3_REWARD_CANDIDATE", "").strip().upper()
        if reward_candidate:
            apply_reward_candidate(self.rewards, reward_candidate)
            self.reward_candidate = reward_candidate
        # Combined DR is explicit. The legacy moving-mass flag remains a narrow
        # compatibility mode and does not enable the other randomizations.
        combined_dr_enabled = os.environ.get(
            "CARTPOLE_V3_ENABLE_COMBINED_DR", "0"
        ).strip().lower() in {"1", "true", "yes"}
        moving_mass_dr_enabled = os.environ.get(
            "CARTPOLE_V3_ENABLE_MOVING_MASS_DR", "0"
        ).strip().lower() in {"1", "true", "yes"}
        params = self.events.randomize_moving_mass.params
        if combined_dr_enabled:
            params.update(
                {
                    "moving_mass_range_kg": (0.325, 0.360),
                    "pole_mass_range_kg": (0.146, 0.160),
                    "pole_length_tip_range_m": (0.365, 0.383),
                    "pole_com_length_range_m": (0.160, 0.170),
                    "pole_com_x_range_m": (-0.001, 0.001),
                    "pole_com_y_range_m": (-0.002, 0.002),
                    "pole_inertia_scale_range": (0.9, 1.1),
                    "pole_izz_range_kg_m2": (2.0e-6, 6.0e-6),
                    "pole_joint_damping_range": (2.1285e-6, 2.2715e-6),
                    "pole_joint_friction_range": (4.75e-7, 5.25e-7),
                    "pole_joint_armature_range": (0.001845, 0.002755),
                    "command_delay_randomization": True,
                }
            )
        else:
            params.update(
                {
                    "moving_mass_range_kg": (0.325, 0.360)
                    if moving_mass_dr_enabled
                    else (0.348, 0.348),
                    "pole_mass_range_kg": (0.153, 0.153),
                    "pole_length_tip_range_m": (0.373, 0.373),
                    "pole_com_length_range_m": (0.170, 0.170),
                    "pole_com_x_range_m": (0.0, 0.0),
                    "pole_com_y_range_m": (0.0, 0.0),
                    "pole_inertia_scale_range": (1.0, 1.0),
                    "pole_izz_range_kg_m2": (3.9e-6, 3.9e-6),
                    "pole_joint_damping_range": (2.2e-6, 2.2e-6),
                    "pole_joint_friction_range": (5.0e-7, 5.0e-7),
                    "pole_joint_armature_range": (0.0023, 0.0023),
                    "command_delay_randomization": False,
                }
            )
        mixed_hard_reset_enabled = os.environ.get(
            "CARTPOLE_V3_MIXED_HARD_RESET", "0"
        ).strip().lower() in {"1", "true", "yes"}
        if mixed_hard_reset_enabled:
            self.events.reset_pole_position.func = sim2real_mdp.reset_pole_joints_mixed_hard_quadrants
            self.events.reset_pole_position.params.pop("position_range", None)
            self.events.reset_pole_position.params.pop("velocity_range", None)
            self.events.reset_pole_position.params.update(
                {
                    "nominal_position_range": (-math.radians(6.0), math.radians(6.0)),
                    "nominal_velocity_range": (-0.25, 0.25),
                    "hard_position_range": (math.radians(5.0), math.radians(6.0)),
                    "hard_velocity_range": (0.22, 0.25),
                    "hard_env_fraction": 0.40,
                }
            )
        real_recovery_tune_enabled = os.environ.get(
            "CARTPOLE_V3_REAL_RECOVERY_TUNE", "0"
        ).strip().lower() in {"1", "true", "yes"}
        if real_recovery_tune_enabled:
            self.events.reset_cart_position.func = sim2real_mdp.reset_cartpole_joints_mixed_real_recovery
            self.events.reset_cart_position.params = {
                "cart_asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]),
                "pole_asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
                "recovery_fraction": 0.30,
            }
            self.events.reset_pole_position = None
            self.rewards.eureka_190019_cart_boundary.params["fail_threshold_m"] = 0.20
            self.terminations.cart_out_of_bounds.params["bounds"] = (-0.20, 0.20)
        artifact_dir = os.environ.get("CARTPOLE_V3_ACTUATOR_DIR", "").strip()
        if artifact_dir:
            self.actions.cart_pwm.allow_unaccepted_artifact = os.environ.get(
                "CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR", "0"
            ).strip().lower() in {"1", "true", "yes"}
            self.actions.cart_pwm.artifact_manifest_file = os.path.join(artifact_dir, "artifact_manifest.json")
            self.actions.cart_pwm.base_model_file = os.path.join(artifact_dir, "base_model.json")
            generic_network = os.path.join(artifact_dir, "actuator_network.pt")
            legacy_residual = os.path.join(artifact_dir, "actuator_residual.pt")
            self.actions.cart_pwm.residual_network_file = (
                generic_network if os.path.isfile(generic_network) else legacy_residual
            )
            self.actions.cart_pwm.residual_scaler_file = os.path.join(artifact_dir, "actuator_scaler.pt")
        if os.environ.get("CARTPOLE_SIM2REAL_LOW_GPU_BUFFERS", "0").strip().lower() in {"1", "true", "yes"}:
            self.sim.physx.gpu_max_rigid_contact_count = 2**20
            self.sim.physx.gpu_max_rigid_patch_count = 2**14
            self.sim.physx.gpu_found_lost_pairs_capacity = 2**18
            self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
            self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**18
            self.sim.physx.gpu_collision_stack_size = 2**23
            self.sim.physx.gpu_heap_capacity = 2**24
            self.sim.physx.gpu_temp_buffer_capacity = 2**22
            self.sim.physx.gpu_max_soft_body_contacts = 2**16
            self.sim.physx.gpu_max_particle_contacts = 2**16
