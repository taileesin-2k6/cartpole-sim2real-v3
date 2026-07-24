from __future__ import annotations

from pathlib import Path
import json
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from cartpole_sim2real_v3 import mdp
from cartpole_sim2real_v3.reward_candidates import REWARD_CANDIDATES, apply_reward_candidate


class _ActionManager:
    def __init__(self, current: torch.Tensor, previous: torch.Tensor | None = None) -> None:
        self._term = SimpleNamespace(raw_actions=current)
        self.prev_action = torch.zeros_like(current) if previous is None else previous

    def get_term(self, name: str):
        assert name == "cart_pwm"
        return self._term


def _env(current: torch.Tensor, previous: torch.Tensor | None = None):
    return SimpleNamespace(action_manager=_ActionManager(current, previous))


def _calm_env(
    pwm: torch.Tensor,
    *,
    x: torch.Tensor,
    theta: torch.Tensor,
    x_dot: torch.Tensor,
    theta_dot: torch.Tensor,
):
    manager = _ActionManager(pwm / 910.0)
    manager._term.pwm_command = pwm
    manager._term.encoder_cart_pos = x
    manager._term.encoder_pole_angle = theta
    manager._term.encoder_cart_vel = x_dot
    manager._term.encoder_pole_vel = theta_dot
    return SimpleNamespace(action_manager=manager)


def _joint_env(position: torch.Tensor, velocity: torch.Tensor | None = None):
    velocity = torch.zeros_like(position) if velocity is None else velocity
    asset = SimpleNamespace(data=SimpleNamespace(joint_pos=position, joint_vel=velocity))
    return SimpleNamespace(scene={"robot": asset})


JOINT_CFG = SimpleNamespace(name="robot", joint_ids=[0])


def test_zero_pwm_has_zero_magnitude_cost() -> None:
    cost = mdp.pwm_magnitude_l2(_env(torch.zeros((3, 1))))

    torch.testing.assert_close(cost, torch.zeros(3))


def test_unchanged_pwm_has_zero_delta_cost() -> None:
    action = torch.tensor([[-1.0], [0.0], [0.5]])

    cost = mdp.pwm_delta_l2(_env(action, action.clone()))

    torch.testing.assert_close(cost, torch.zeros(3))


def test_rail_to_rail_reversal_costs_more_than_small_same_sign_adjustment() -> None:
    current = torch.tensor([[1.0], [0.25]])
    previous = torch.tensor([[-1.0], [0.20]])

    cost = mdp.high_magnitude_reversal(_env(current, previous))

    assert cost.tolist() == [1.0, 0.0]


def test_calm_pwm_envelope_is_active_on_boundaries_and_inactive_during_recovery() -> None:
    env = _calm_env(
        torch.tensor([[910.0], [910.0], [500.0]]),
        x=torch.tensor([[0.10], [0.10], [0.0]]),
        theta=torch.tensor([[torch.deg2rad(torch.tensor(5.0))], [torch.deg2rad(torch.tensor(5.01))], [0.0]]),
        x_dot=torch.tensor([[0.15], [0.15], [0.0]]),
        theta_dot=torch.tensor([[0.8], [0.8], [0.0]]),
    )

    cost = mdp.calm_pwm_excess_l2(env)

    torch.testing.assert_close(cost, torch.tensor([1.0, 0.0, 0.0]))


def test_tare_deadband_cost_is_zero_near_tare_and_grows_outside() -> None:
    env = _joint_env(torch.tensor([[0.0], [0.01], [0.06], [-0.11]]))

    cost = mdp.cart_tare_deadband_l2(env, JOINT_CFG, deadband_m=0.01, scale_m=0.10)

    torch.testing.assert_close(cost, torch.tensor([0.0, 0.0, 0.25, 1.0]))


def test_real_rail_barrier_is_zero_in_center_and_one_at_limit() -> None:
    env = _joint_env(torch.tensor([[0.12], [0.16], [-0.20]]))

    cost = mdp.cart_real_rail_barrier_l2(env, JOINT_CFG, start_m=0.12, limit_m=0.20)

    torch.testing.assert_close(cost, torch.tensor([0.0, 0.25, 1.0]))


def test_outward_velocity_cost_ignores_inward_motion() -> None:
    env = _joint_env(
        torch.tensor([[0.16], [0.16], [-0.16], [-0.16]]),
        torch.tensor([[0.25], [-0.25], [-0.25], [0.25]]),
    )

    cost = mdp.outward_cart_velocity_near_rail_l2(
        env, JOINT_CFG, start_m=0.10, limit_m=0.20, velocity_scale_m_s=0.50
    )

    torch.testing.assert_close(cost, torch.tensor([0.15, 0.0, 0.15, 0.0]))


def test_tare_return_velocity_cost_prefers_damped_motion_toward_tare() -> None:
    env = _calm_env(
        torch.zeros((4, 1)),
        x=torch.tensor([[0.10], [0.10], [0.10], [0.10]]),
        theta=torch.tensor([[0.0], [0.0], [0.0], [torch.deg2rad(torch.tensor(8.0))]]),
        x_dot=torch.tensor([[-0.20], [0.0], [0.20], [0.20]]),
        theta_dot=torch.zeros((4, 1)),
    )

    cost = mdp.cart_tare_return_velocity_l2(
        env, return_rate_s_inv=2.0, max_return_velocity_m_s=0.25, velocity_scale_m_s=0.25
    )

    torch.testing.assert_close(cost, torch.tensor([0.0, 0.64, 2.56, 0.0]))


def test_balanced_candidate_has_auditable_effective_coefficients() -> None:
    candidate = REWARD_CANDIDATES["B"]

    assert candidate.seed == 42
    assert candidate.pwm_magnitude_l2 == -0.05
    assert candidate.pwm_delta_l2 == -0.08
    assert candidate.high_magnitude_reversal == -0.10
    assert candidate.calm_pwm_excess_l2 == -0.25
    assert candidate.pole_velocity_l2 == -0.01
    assert candidate.cart_velocity_l2 == -0.10


def test_real_recovery_candidates_have_distinct_seeded_tradeoffs() -> None:
    assert [REWARD_CANDIDATES[name].seed for name in "DEF"] == [45, 46, 47]
    assert REWARD_CANDIDATES["D"].tare_deadband_l2 < REWARD_CANDIDATES["E"].tare_deadband_l2
    assert REWARD_CANDIDATES["E"].pwm_delta_l2 < REWARD_CANDIDATES["D"].pwm_delta_l2
    assert REWARD_CANDIDATES["F"].real_rail_barrier_l2 < REWARD_CANDIDATES["D"].real_rail_barrier_l2


def test_fresh_tare_candidates_have_distinct_seeded_tradeoffs() -> None:
    assert [REWARD_CANDIDATES[name].seed for name in "GHI"] == [48, 49, 50]
    assert REWARD_CANDIDATES["H"].pwm_delta_l2 < REWARD_CANDIDATES["G"].pwm_delta_l2
    assert REWARD_CANDIDATES["I"].tare_return_velocity_l2 < REWARD_CANDIDATES["G"].tare_return_velocity_l2


def test_l_is_fresh_controlled_clone_of_f_reward_and_seed() -> None:
    assert REWARD_CANDIDATES["L"] == REWARD_CANDIDATES["F"]


def test_real_recovery_sampler_covers_logged_velocity_support_and_all_quadrants() -> None:
    torch.manual_seed(7)

    state = mdp.sample_real_recovery_offsets(100, device=torch.device("cpu"), recovery_fraction=0.30)

    hard = state["recovery"]
    assert int(hard.sum()) == 30
    assert set(state["pole_quadrant"][hard].tolist()) == {0, 1, 2, 3}
    assert torch.all(state["cart_pos_m"][hard].abs() <= 0.12)
    assert torch.all((state["cart_vel_m_s"][hard].abs() >= 0.25) & (state["cart_vel_m_s"][hard].abs() <= 0.55))
    assert torch.all(state["pole_angle_rad"][hard].abs() <= torch.deg2rad(torch.tensor(7.0)))
    assert torch.all((state["pole_vel_rad_s"][hard].abs() >= 0.8) & (state["pole_vel_rad_s"][hard].abs() <= 2.0))


def test_environment_rewards_resolve_selected_candidate_into_manager_weights() -> None:
    term = lambda weight=999.0, scale=None: SimpleNamespace(  # noqa: E731
        weight=weight,
        params={} if scale is None else {"scale": scale},
    )
    rewards = SimpleNamespace(
        pwm_magnitude_l2=term(),
        pwm_delta_l2=term(),
        high_magnitude_reversal=term(),
        calm_pwm_excess_l2=term(),
        eureka_190019_pole_vel=term(scale=0.005),
        eureka_190019_cart_vel=term(scale=0.005),
        eureka_190019_action_smoothness=term(),
        cart_tare_deadband_l2=term(),
        cart_real_rail_barrier_l2=term(),
        outward_cart_velocity_l2=term(),
        cart_tare_return_velocity_l2=term(),
    )

    apply_reward_candidate(rewards, "B")

    assert rewards.pwm_magnitude_l2.weight == -0.05
    assert rewards.pwm_delta_l2.weight == -0.08
    assert rewards.high_magnitude_reversal.weight == -0.10
    assert rewards.calm_pwm_excess_l2.weight == -0.25
    assert rewards.eureka_190019_pole_vel.weight == -0.01
    assert rewards.eureka_190019_pole_vel.params["scale"] == 1.0
    assert rewards.eureka_190019_cart_vel.weight == -0.10
    assert rewards.eureka_190019_cart_vel.params["scale"] == 1.0
    assert rewards.eureka_190019_action_smoothness.weight == 0.0
    assert rewards.cart_tare_deadband_l2.weight == 0.0
    assert rewards.cart_real_rail_barrier_l2.weight == 0.0
    assert rewards.outward_cart_velocity_l2.weight == 0.0
    assert rewards.cart_tare_return_velocity_l2.weight == 0.0


def test_pwm_costs_are_finite_per_environment_and_increase_with_magnitude() -> None:
    action = torch.tensor([[0.0], [0.5], [1.0], [2.0]])

    cost = mdp.pwm_magnitude_l2(_env(action))

    assert cost.shape == (4,)
    assert cost.device == action.device
    assert torch.isfinite(cost).all()
    torch.testing.assert_close(cost, torch.tensor([0.0, 0.25, 1.0, 1.0]))


def test_machine_readable_candidates_match_runtime_registry() -> None:
    payload = json.loads((ROOT / "configs/v3_reward_pid_envelope_candidates.json").read_text())

    for name, candidate in REWARD_CANDIDATES.items():
        assert payload["candidates"][name] == candidate.to_dict()
