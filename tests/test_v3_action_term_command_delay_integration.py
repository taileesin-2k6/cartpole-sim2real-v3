from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
import gymnasium as gym

from isaaclab.app import AppLauncher


simulation_app = AppLauncher(headless=True).app

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from cartpole_sim2real_v3.actions import (  # noqa: E402
    HISTORY_LAGS,
    PwmActionTerm,
    validate_artifact_promotion,
)
from cartpole_sim2real_v3.command_delay import ResetSafeDelayBuffer  # noqa: E402
from cartpole_sim2real_v3.cartpole_env_cfg import CartpoleSim2RealV3EnvCfg  # noqa: E402
from cartpole_sim2real_v3 import mdp as sim2real_mdp  # noqa: E402
import cartpole_sim2real_v3  # noqa: E402,F401


class FakeAsset:
    def __init__(self, num_envs: int) -> None:
        self.data = SimpleNamespace(
            joint_pos=torch.zeros((num_envs, 2)),
            joint_vel=torch.zeros((num_envs, 2)),
        )
        self.last_force = torch.zeros((num_envs, 1))

    def set_joint_effort_target(self, force: torch.Tensor, joint_ids) -> None:
        self.last_force = force.clone()


class FakeRootPhysxView:
    def __init__(self, num_envs: int) -> None:
        self.masses = torch.full((num_envs, 1), 0.195)
        self.inertias = torch.ones((num_envs, 1, 9))

    def get_masses(self) -> torch.Tensor:
        return self.masses.clone()

    def set_masses(self, masses: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.masses[env_ids] = masses[env_ids]

    def get_inertias(self) -> torch.Tensor:
        return self.inertias.clone()

    def set_inertias(self, inertias: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.inertias[env_ids] = inertias[env_ids]


def make_action_term(delay_steps: int, num_envs: int = 1) -> PwmActionTerm:
    term = object.__new__(PwmActionTerm)
    term.cfg = SimpleNamespace(
        pwm_right=910,
        pwm_left=910,
        deadzone_right=198,
        deadzone_left=-170,
        soft_limit_m=0.20,
        physics_dt_s=0.002,
        cart_velocity_filter_tau_s=0.001,
        pole_velocity_filter_tau_s=0.004,
        pole_observation_sign=-1.0,
        force_limit_right_n=3.25,
        force_limit_left_n=3.25,
        residual_limit_n=0.95,
    )
    term._debug_vis_handle = None
    term._asset = FakeAsset(num_envs)
    term._joint_ids = [0]
    term._pole_joint_ids = [1]
    shape = (num_envs, 1)
    term._raw_actions = torch.zeros(shape)
    term._pwm_command = torch.zeros(shape)
    term._pwm_applied = torch.zeros(shape)
    term._duty_applied = torch.zeros(shape)
    term._applied_force = torch.zeros(shape)
    term._network_component = torch.zeros(shape)
    term._force_preclamp = torch.zeros(shape)
    term._encoder_cart_pos = torch.zeros(shape)
    term._encoder_pole_angle = torch.zeros(shape)
    term._encoder_cart_vel = torch.zeros(shape)
    term._encoder_pole_vel = torch.zeros(shape)
    term._previous_encoder_cart_pos = torch.zeros(shape)
    term._previous_encoder_pole_angle = torch.zeros(shape)
    term._sensor_initialized = torch.zeros(shape, dtype=torch.bool)
    term._needs_encoder_initialization = True
    term._delay_steps = delay_steps
    term._delay = ResetSafeDelayBuffer(delay_steps, num_envs, device="cpu")
    history_length = max(HISTORY_LAGS) + 1
    term._duty_history = torch.zeros((num_envs, history_length))
    term._velocity_history = torch.zeros_like(term._duty_history)
    term._history_lags = torch.tensor(HISTORY_LAGS, dtype=torch.long)
    term._residual_network = None
    term._network_output_mode = "residual_correction"
    term._residual_limit_n = 0.95
    term._feature_mean = None
    term._feature_std = None
    term._mass_conditioned = False
    term._moving_mass_nominal_kg = 0.348
    term._moving_mass_min_kg = 0.325
    term._moving_mass_max_kg = 0.360
    term._moving_mass_normalization_center_kg = 0.3425
    term._moving_mass_normalization_scale_kg = 0.0175
    term._moving_mass_condition_kg = torch.full(shape, 0.348)
    term._base_force_right_n = 3.15
    term._base_force_left_n = 3.09
    term._base_velocity_gain_n_s_m = 0.0
    return term


class ZeroNetwork(torch.nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.zeros((features.shape[0], 1), dtype=features.dtype, device=features.device)


class RecordingZeroNetwork(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_features = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        self.last_features = features.detach().clone()
        return torch.zeros((features.shape[0], 1), dtype=features.dtype, device=features.device)


def test_total_force_network_replaces_base_force_in_action_term() -> None:
    term = make_action_term(delay_steps=0)
    term._residual_network = ZeroNetwork()
    term._network_output_mode = "total_force"
    term._feature_mean = torch.zeros((1, 17))
    term._feature_std = torch.ones((1, 17))

    term.process_actions(torch.tensor([[1.0]]))
    term.apply_actions()

    assert term.pwm_applied.item() == 910.0
    assert term.applied_force.item() == 0.0
    assert term.network_component.item() == 0.0
    assert term.force_preclamp.item() == 0.0


def test_network_features_use_encoder_position_and_velocity_not_raw_physx_state() -> None:
    term = make_action_term(delay_steps=0)
    network = RecordingZeroNetwork()
    term._residual_network = network
    term._feature_mean = torch.zeros((1, 17))
    term._feature_std = torch.ones((1, 17))
    term.process_actions(torch.tensor([[0.0]]))

    term.apply_actions()
    term._asset.data.joint_pos[0, 0] = 6.4 / 60_000.0
    term._asset.data.joint_vel[0, 0] = 99.0
    term.apply_actions()

    assert network.last_features is not None
    expected_position = 6.0 / 60_000.0
    raw_encoder_velocity = expected_position / 0.002
    expected_velocity = (0.002 / (0.001 + 0.002)) * raw_encoder_velocity
    assert network.last_features[0, 8].item() == pytest.approx(expected_velocity)
    assert network.last_features[0, 16].item() == pytest.approx(expected_position)
    assert network.last_features[0, 8].item() != pytest.approx(99.0)


def test_mass_conditioned_network_receives_internal_normalized_mass_not_policy_input() -> None:
    term = make_action_term(delay_steps=0, num_envs=2)
    network = RecordingZeroNetwork()
    term._residual_network = network
    term._mass_conditioned = True
    term._feature_mean = torch.zeros((1, 18))
    term._feature_std = torch.ones((1, 18))
    term.set_moving_mass_condition(torch.tensor([[0.325], [0.360]]))
    term.process_actions(torch.zeros((2, 1)))

    term.apply_actions()

    assert network.last_features is not None
    assert network.last_features.shape == (2, 18)
    assert network.last_features[:, 17].tolist() == pytest.approx([-1.0, 1.0])


def test_mass_condition_rejects_value_outside_artifact_support() -> None:
    term = make_action_term(delay_steps=0)
    term._mass_conditioned = True
    with pytest.raises(ValueError, match="outside actuator support"):
        term.set_moving_mass_condition(0.361)


def test_mass_randomization_uses_exact_same_sample_for_physics_and_actuator() -> None:
    num_envs = 3
    asset = SimpleNamespace(
        root_physx_view=FakeRootPhysxView(num_envs),
        data=SimpleNamespace(
            default_mass=torch.full((num_envs, 1), 0.195),
            default_inertia=torch.ones((num_envs, 1, 9)),
        ),
    )
    action_term = make_action_term(delay_steps=0, num_envs=num_envs)
    action_term._mass_conditioned = True
    env = SimpleNamespace(
        scene=SimpleNamespace(num_envs=num_envs),
        device="cpu",
        action_manager=SimpleNamespace(get_term=lambda _name: action_term),
    )
    env.scene.__getitem__ = lambda _name: asset
    # SimpleNamespace special methods are resolved on the class, so use a tiny mapping wrapper.
    class Scene(dict):
        num_envs = 3
    env.scene = Scene(robot=asset)

    selected = torch.tensor([0, 2])
    sim2real_mdp.randomize_cart_and_actuator_moving_mass(
        env,
        selected,
        moving_mass_range_kg=(0.325, 0.360),
        pole_mass_kg=0.153,
        asset_cfg=SimpleNamespace(name="robot", body_ids=[0]),
    )

    physics_moving_mass = asset.root_physx_view.masses[selected, 0] + 0.153
    assert physics_moving_mass.tolist() == pytest.approx(
        action_term.moving_mass_condition_kg[selected, 0].tolist()
    )
    assert torch.all((physics_moving_mass >= 0.325) & (physics_moving_mass <= 0.360))
    assert asset.root_physx_view.masses[1, 0].item() == pytest.approx(0.195)


def test_fixed_nominal_mass_sync_does_not_require_conditioned_network() -> None:
    asset = SimpleNamespace(
        root_physx_view=FakeRootPhysxView(1),
        data=SimpleNamespace(
            default_mass=torch.full((1, 1), 0.190),
            default_inertia=torch.ones((1, 1, 9)),
        ),
    )
    action_term = make_action_term(delay_steps=0)
    assert not action_term.mass_conditioned

    class Scene(dict):
        num_envs = 1
    env = SimpleNamespace(
        scene=Scene(robot=asset),
        device="cpu",
        action_manager=SimpleNamespace(get_term=lambda _name: action_term),
    )
    sim2real_mdp.randomize_cart_and_actuator_moving_mass(
        env,
        None,
        moving_mass_range_kg=(0.348, 0.348),
        pole_mass_kg=0.153,
        asset_cfg=SimpleNamespace(name="robot", body_ids=[0]),
    )

    assert asset.root_physx_view.masses[0, 0].item() == pytest.approx(0.195)
    assert action_term.moving_mass_condition_kg[0, 0].item() == pytest.approx(0.348)


@pytest.mark.parametrize("delay_steps", [0, 1, 2])
def test_process_then_apply_observes_exact_fixed_step_transition(delay_steps: int) -> None:
    term = make_action_term(delay_steps)
    term.process_actions(torch.tensor([[1.0]]))

    observed = []
    for _ in range(delay_steps + 2):
        term.apply_actions()
        observed.append(term.pwm_applied.item())

    assert observed[:delay_steps] == [0.0] * delay_steps
    assert observed[delay_steps:] == [910.0, 910.0]


def test_one_50hz_policy_command_is_held_across_ten_500hz_physics_steps() -> None:
    term = make_action_term(delay_steps=1)
    term.process_actions(torch.tensor([[1.0]]))

    observed = []
    for _ in range(10):
        term.apply_actions()
        observed.append(term.pwm_applied.item())

    assert observed == [0.0] + [910.0] * 9


def test_actuator_only_replay_injects_exact_applied_pwm_at_500hz() -> None:
    term = make_action_term(delay_steps=2)

    observed = []
    for pwm in (173, 241, -167, -510, 0):
        term.apply_replayed_pwm(torch.tensor([[pwm]], dtype=torch.float32))
        observed.append(term.pwm_applied.item())

    assert observed == [173.0, 241.0, -167.0, -510.0, 0.0]


def test_unpromoted_artifact_requires_explicit_exploratory_override() -> None:
    with pytest.raises(ValueError, match="accepted_for_ppo=false"):
        validate_artifact_promotion({"accepted_for_ppo": False}, allow_unaccepted=False)

    validate_artifact_promotion({"accepted_for_ppo": False}, allow_unaccepted=True)
    validate_artifact_promotion({"accepted_for_ppo": True}, allow_unaccepted=False)


def test_action_term_partial_reset_preserves_other_environment_delay_history() -> None:
    term = make_action_term(delay_steps=1, num_envs=2)
    term.process_actions(torch.tensor([[1.0], [-1.0]]))
    term.apply_actions()
    term.apply_actions()

    term.reset(torch.tensor([0]))
    term.process_actions(torch.tensor([[0.5], [-0.5]]))
    term.apply_actions()

    assert term.pwm_applied.flatten().tolist() == [0.0, -910.0]


def test_registered_v3_environment_uses_the_selected_two_step_delay() -> None:
    cfg = CartpoleSim2RealV3EnvCfg()
    cfg.scene.num_envs = 1
    env = gym.make("Isaac-Cartpole-Sim2Real-v3", cfg=cfg, render_mode=None)
    try:
        env.reset()
        term = env.unwrapped.action_manager.get_term("cart_pwm")
        term.reset()
        action = torch.tensor([[1.0]], device=env.unwrapped.device)
        term.process_actions(action)

        term.apply_actions()
        first = term.pwm_applied.item()
        term.apply_actions()
        second = term.pwm_applied.item()
        term.apply_actions()
        third = term.pwm_applied.item()

        assert (first, second, third) == (0.0, 0.0, 910.0)
    finally:
        env.close()


def test_v3_defaults_do_not_silently_load_unpromoted_actuator_or_mass_dr(monkeypatch) -> None:
    monkeypatch.delenv("CARTPOLE_V3_ACTUATOR_DIR", raising=False)
    monkeypatch.delenv("CARTPOLE_V3_ENABLE_MOVING_MASS_DR", raising=False)
    monkeypatch.delenv("CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR", raising=False)

    cfg = CartpoleSim2RealV3EnvCfg()

    assert cfg.actions.cart_pwm.artifact_manifest_file == ""
    assert cfg.actions.cart_pwm.residual_network_file == ""
    assert cfg.events.randomize_moving_mass.params["moving_mass_range_kg"] == (0.348, 0.348)
