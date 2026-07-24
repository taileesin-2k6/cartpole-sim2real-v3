from __future__ import annotations

from types import SimpleNamespace
import sys

import pytest
import torch


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from cartpole_sim2real_v3 import mdp  # noqa: E402


class FakeRootPhysxView:
    def __init__(self, num_envs: int) -> None:
        self.masses = torch.tensor([[0.190, 0.153]]).repeat(num_envs, 1)
        self.inertias = torch.zeros((num_envs, 2, 9))
        self.inertias[:, 0, [0, 4, 8]] = torch.tensor([0.000138, 0.000138, 0.000134])
        self.inertias[:, 1, [0, 4, 8]] = torch.tensor([0.003, 0.0015, 3.9e-6])
        self.coms = torch.zeros((num_envs, 2, 7))
        self.coms[:, 1, 6] = 1.0

    def get_masses(self) -> torch.Tensor:
        return self.masses.clone()

    def set_masses(self, values: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.masses[env_ids] = values[env_ids]

    def get_inertias(self) -> torch.Tensor:
        return self.inertias.clone()

    def set_inertias(self, values: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.inertias[env_ids] = values[env_ids]

    def get_coms(self) -> torch.Tensor:
        return self.coms.clone()

    def set_coms(self, values: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.coms[env_ids] = values[env_ids]


class FakeAsset:
    def __init__(self, num_envs: int) -> None:
        self.device = torch.device("cpu")
        self.root_physx_view = FakeRootPhysxView(num_envs)
        self.data = SimpleNamespace(
            default_mass=self.root_physx_view.masses.clone(),
            default_inertia=self.root_physx_view.inertias.clone(),
            default_joint_pos=torch.zeros((num_envs, 2)),
            default_joint_vel=torch.zeros((num_envs, 2)),
            soft_joint_pos_limits=torch.tensor([[-0.22, 0.22], [-1.0, 1.0]]).repeat(num_envs, 1, 1),
            soft_joint_vel_limits=torch.full((num_envs, 2), 10.0),
            default_joint_damping=torch.full((num_envs, 2), 2.2e-6),
            default_joint_friction_coeff=torch.full((num_envs, 2), 5.0e-7),
            default_joint_armature=torch.full((num_envs, 2), 0.0023),
        )
        self.joint_damping = self.data.default_joint_damping.clone()
        self.joint_friction = self.data.default_joint_friction_coeff.clone()
        self.joint_armature = self.data.default_joint_armature.clone()
        self.reset_joint_pos = self.data.default_joint_pos.clone()
        self.reset_joint_vel = self.data.default_joint_vel.clone()

    def write_joint_damping_to_sim(self, value, *, joint_ids, env_ids) -> None:
        self.joint_damping[env_ids[:, None], joint_ids] = value

    def write_joint_friction_coefficient_to_sim(self, value, *, joint_ids, env_ids) -> None:
        self.joint_friction[env_ids[:, None], joint_ids] = value

    def write_joint_armature_to_sim(self, value, *, joint_ids, env_ids) -> None:
        self.joint_armature[env_ids[:, None], joint_ids] = value

    def write_joint_state_to_sim(self, position, velocity, *, joint_ids, env_ids) -> None:
        self.reset_joint_pos[env_ids[:, None], joint_ids] = position
        self.reset_joint_vel[env_ids[:, None], joint_ids] = velocity


class FakeActionTerm:
    def __init__(self, num_envs: int) -> None:
        self.mass_conditioned = True
        self.moving_mass_condition_kg = torch.full((num_envs, 1), 0.348)
        self._delay_steps = torch.full((num_envs,), 2, dtype=torch.long)

    @property
    def command_delay_steps(self) -> torch.Tensor:
        return self._delay_steps

    def set_moving_mass_condition(self, value, env_ids) -> None:
        self.moving_mass_condition_kg[env_ids] = value

    def set_command_delay_steps(self, value, env_ids) -> None:
        value = torch.as_tensor(value, dtype=torch.long)
        if value.ndim == 0:
            value = value.expand(env_ids.numel())
        self._delay_steps[env_ids] = value

    def sample_command_delay_steps(self, env_ids, *, choices, probabilities) -> torch.Tensor:
        weights = torch.tensor(probabilities, dtype=torch.float32)
        indexes = torch.multinomial(weights, env_ids.numel(), replacement=True)
        values = torch.tensor(choices, dtype=torch.long)[indexes]
        self.set_command_delay_steps(values, env_ids)
        return values


def make_env(num_envs: int):
    asset = FakeAsset(num_envs)
    action_term = FakeActionTerm(num_envs)

    class Scene(dict):
        pass

    scene = Scene(robot=asset)
    scene.num_envs = num_envs
    return SimpleNamespace(
        scene=scene,
        device="cpu",
        action_manager=SimpleNamespace(get_term=lambda _name: action_term),
    ), asset, action_term


def cfgs():
    return dict(
        cart_asset_cfg=SimpleNamespace(name="robot", body_ids=[0]),
        pole_asset_cfg=SimpleNamespace(name="robot", body_ids=[1]),
        pole_joint_cfg=SimpleNamespace(name="robot", joint_ids=[1]),
    )


def call(env, **overrides):
    params = dict(
        moving_mass_range_kg=(0.325, 0.360),
        pole_mass_range_kg=(0.146, 0.160),
        pole_length_tip_range_m=(0.365, 0.383),
        pole_com_length_range_m=(0.160, 0.170),
        pole_com_x_range_m=(-0.001, 0.001),
        pole_com_y_range_m=(-0.002, 0.002),
        pole_inertia_scale_range=(0.9, 1.1),
        pole_izz_range_kg_m2=(2.0e-6, 6.0e-6),
        pole_joint_damping_range=(2.1285e-6, 2.2715e-6),
        pole_joint_friction_range=(4.75e-7, 5.25e-7),
        pole_joint_armature_range=(0.001845, 0.002755),
        action_term_name="cart_pwm",
        command_delay_randomization=True,
        **cfgs(),
    )
    params.update(overrides)
    mdp.randomize_combined_cartpole_dr(env, None, **params)


def test_combined_dr_bounds_coupling_and_shared_inertia_scale() -> None:
    env, asset, action_term = make_env(512)
    torch.manual_seed(42)

    call(env)

    state = env._v3_combined_dr_state
    assert torch.all((state["moving_mass_total_kg"] >= 0.325) & (state["moving_mass_total_kg"] <= 0.360))
    assert torch.all((state["pole_mass_kg"] >= 0.146) & (state["pole_mass_kg"] <= 0.160))
    assert torch.all((state["pole_length_tip_m"] >= 0.365) & (state["pole_length_tip_m"] <= 0.383))
    assert torch.all((state["pole_com_length_m"] >= 0.160) & (state["pole_com_length_m"] <= 0.170))
    assert torch.all(state["pole_com_length_m"] < state["pole_length_tip_m"])
    assert torch.all(torch.isin(state["command_delay_steps"], torch.tensor([1, 2])))

    torch.testing.assert_close(
        state["cart_mass_kg"], state["moving_mass_total_kg"] - state["pole_mass_kg"]
    )
    torch.testing.assert_close(action_term.moving_mass_condition_kg[:, 0], state["moving_mass_total_kg"])
    torch.testing.assert_close(asset.root_physx_view.masses[:, 0], state["cart_mass_kg"])
    torch.testing.assert_close(asset.root_physx_view.masses[:, 1], state["pole_mass_kg"])
    torch.testing.assert_close(asset.root_physx_view.coms[:, 1, 2], state["pole_com_length_m"])
    assert torch.allclose(asset.root_physx_view.coms[:, 1, 0], state["pole_com_x_m"])
    assert torch.allclose(asset.root_physx_view.coms[:, 1, 1], state["pole_com_y_m"])

    ixx_scale = asset.root_physx_view.inertias[:, 1, 0] / 0.003
    iyy_scale = asset.root_physx_view.inertias[:, 1, 4] / 0.0015
    torch.testing.assert_close(ixx_scale, iyy_scale)
    expected_scale = state["pole_inertia_scale"] * (state["pole_length_tip_m"] / 0.373) ** 2
    torch.testing.assert_close(ixx_scale, expected_scale)


def test_combined_dr_partial_reset_only_changes_selected_environments() -> None:
    env, asset, action_term = make_env(4)
    call(env, command_delay_randomization=False)
    before_state = {key: value.clone() for key, value in env._v3_combined_dr_state.items()}
    before_masses = asset.root_physx_view.masses.clone()
    before_coms = asset.root_physx_view.coms.clone()

    selected = torch.tensor([1, 3])
    params = dict(
        moving_mass_range_kg=(0.330, 0.330),
        pole_mass_range_kg=(0.150, 0.150),
        pole_length_tip_range_m=(0.380, 0.380),
        pole_com_length_range_m=(0.165, 0.165),
        pole_com_x_range_m=(0.001, 0.001),
        pole_com_y_range_m=(-0.002, -0.002),
        pole_inertia_scale_range=(1.1, 1.1),
        pole_izz_range_kg_m2=(6.0e-6, 6.0e-6),
        pole_joint_damping_range=(2.2715e-6, 2.2715e-6),
        pole_joint_friction_range=(5.25e-7, 5.25e-7),
        pole_joint_armature_range=(0.002755, 0.002755),
        command_delay_randomization=True,
        command_delay_choices=(1,),
        command_delay_probabilities=(1.0,),
    )
    params.update(cfgs())
    mdp.randomize_combined_cartpole_dr(env, selected, action_term_name="cart_pwm", **params)

    non_selected = torch.tensor([0, 2])
    for key, value in env._v3_combined_dr_state.items():
        torch.testing.assert_close(value[non_selected], before_state[key][non_selected])
    torch.testing.assert_close(asset.root_physx_view.masses[non_selected], before_masses[non_selected])
    torch.testing.assert_close(asset.root_physx_view.coms[non_selected], before_coms[non_selected])
    assert env._v3_combined_dr_state["command_delay_steps"][selected].tolist() == [1, 1]
    assert env._v3_combined_dr_state["pole_com_length_m"][selected].tolist() == pytest.approx([0.165, 0.165])


def test_combined_dr_delay_sampling_matches_approved_categorical_weights() -> None:
    env, _asset, action_term = make_env(10_000)
    torch.manual_seed(20260715)

    call(env)

    fraction_one_tick = float((action_term.command_delay_steps == 1).float().mean())
    assert fraction_one_tick == pytest.approx(0.3125, abs=0.02)
    assert float((action_term.command_delay_steps == 2).float().mean()) == pytest.approx(0.6875, abs=0.02)


def test_mixed_hard_reset_uses_exact_fraction_and_only_bad_quadrants() -> None:
    env, asset, _action_term = make_env(1000)
    env_ids = torch.arange(1000)
    mdp.reset_pole_joints_mixed_hard_quadrants(
        env,
        env_ids,
        SimpleNamespace(name="robot", joint_ids=[1]),
        nominal_position_range=(-torch.pi / 30, torch.pi / 30),
        nominal_velocity_range=(-0.25, 0.25),
        hard_position_range=(torch.pi / 36, torch.pi / 30),
        hard_velocity_range=(0.22, 0.25),
        hard_env_fraction=0.40,
    )
    state = env._v3_mixed_reset_state
    assert int(state["hard"].sum()) == 400
    hard_pos = asset.reset_joint_pos[state["hard"], 1]
    hard_vel = asset.reset_joint_vel[state["hard"], 1]
    assert torch.all(hard_pos * hard_vel > 0.0)
    assert set(state["quadrant"][state["hard"]].tolist()) == {0, 3}
    assert torch.all(asset.reset_joint_pos[~state["hard"], 1].abs() <= torch.pi / 30)
