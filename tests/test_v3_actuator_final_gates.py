from __future__ import annotations

import pytest

from scripts.v3.evaluate_actuator_final_gates import (
    evaluate_final_gates,
    near_zero_force_metrics,
    reversal_timing_metrics,
)


def _passing_full_contract_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    base_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []

    def append_pair(common: dict[str, object], *, base_force: float, candidate_force: float) -> None:
        common = {**common, "replay_input_contract": "applied_pwm_500hz"}
        base_rows.append({
            **common,
            "pwm_sim": common["pwm_real"],
            "force_sim_n": base_force,
            "cart_pos_sim_m": float(common["cart_pos_real_m"]) + 0.004,
            "cart_vel_sim_m_s": float(common["cart_vel_real_m_s"]) + 0.020,
            "pole_angle_sim_rad": float(common["pole_angle_real_rad"]) + 0.020,
            "pole_vel_sim_rad_s": float(common["pole_vel_real_rad_s"]) + 0.10,
            "network_component_n": 0.0,
            "force_preclamp_n": base_force,
        })
        candidate_rows.append({
            **common,
            "pwm_sim": common["pwm_real"],
            "force_sim_n": candidate_force,
            "cart_pos_sim_m": float(common["cart_pos_real_m"]) + 0.001,
            "cart_vel_sim_m_s": float(common["cart_vel_real_m_s"]) + 0.005,
            "pole_angle_sim_rad": float(common["pole_angle_real_rad"]) + 0.005,
            "pole_vel_sim_rad_s": float(common["pole_vel_real_rad_s"]) + 0.02,
            "network_component_n": 0.1,
            "force_preclamp_n": candidate_force,
        })

    # Coast, policy50 and random coverage.
    for regime_code in (0, 2, 3):
        for index in range(5):
            common = {
                "run_id": 10 + regime_code,
                "target_index": 100 + index,
                "time_s": index * 0.002,
                "regime_code": regime_code,
                "pwm_real": 310,
                "force_real_n": 0.5,
                "cart_pos_real_m": index * 0.001,
                "cart_vel_real_m_s": 0.05,
                "pole_angle_real_rad": 0.02,
                "pole_vel_real_rad_s": 0.1,
            }
            append_pair(common, base_force=0.8, candidate_force=0.55)

    # Deadzone samples: candidate stays inside the measured real force floor and improves MAE.
    for index, real_force in enumerate((-0.10, -0.05, 0.05, 0.10)):
        common = {
            "run_id": 20,
            "target_index": 100 + index,
            "time_s": index * 0.002,
            "regime_code": 1,
            "pwm_real": 0,
            "force_real_n": real_force,
            "cart_pos_real_m": 0.0,
            "cart_vel_real_m_s": 0.0,
            "pole_angle_real_rad": 0.0,
            "pole_vel_real_rad_s": 0.0,
        }
        append_pair(common, base_force=0.0, candidate_force=real_force)

    # One eligible, exactly aligned reversal.
    velocities = (0.10, 0.10, 0.05, 0.00, -0.05)
    for index, velocity in enumerate(velocities):
        common = {
            "run_id": 30,
            "target_index": 100 + index,
            "time_s": index * 0.002,
            "regime_code": 4,
            "pwm_real": 310 if index < 2 else -310,
            "force_real_n": 0.4 if index < 2 else -0.4,
            "cart_pos_real_m": index * 0.001,
            "cart_vel_real_m_s": velocity,
            "pole_angle_real_rad": 0.01,
            "pole_vel_real_rad_s": 0.1,
        }
        append_pair(common, base_force=0.7 if index < 2 else -0.7, candidate_force=float(common["force_real_n"]))

    return base_rows, candidate_rows


def test_reversal_gate_measures_cart_direction_change_at_2ms_resolution() -> None:
    rows = []
    real_velocity = [0.10, 0.10, 0.08, 0.04, 0.00, -0.04, -0.08, -0.10]
    sim_velocity = [0.10, 0.10, 0.09, 0.07, 0.05, 0.03, 0.00, -0.03]
    for index, (real, sim) in enumerate(zip(real_velocity, sim_velocity, strict=True)):
        rows.append({
            "run_id": 1,
            "time_s": index * 0.002,
            "pwm_real": 310 if index < 2 else -310,
            "cart_vel_real_m_s": real,
            "cart_vel_sim_m_s": sim,
        })

    metrics = reversal_timing_metrics(rows)

    assert metrics["eligible_events"] == 1
    assert metrics["matched_events"] == 1
    assert metrics["max_abs_error_ms"] == 4.0
    assert metrics["gate_pass"] is True


def test_reversal_gate_compares_response_latency_not_command_alignment_error() -> None:
    rows = []
    for index in range(12):
        real_velocity = 0.10 if index < 2 else max(-0.10, 0.10 - 0.05 * (index - 2))
        sim_velocity = 0.10 if index < 7 else max(-0.10, 0.10 - 0.05 * (index - 7))
        rows.append({
            "run_id": 1,
            "time_s": index * 0.002,
            "pwm_real": 310 if index < 2 else -310,
            "pwm_sim": 310 if index < 7 else -310,
            "cart_vel_real_m_s": real_velocity,
            "cart_vel_sim_m_s": sim_velocity,
        })

    metrics = reversal_timing_metrics(rows)

    assert metrics["max_abs_error_ms"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["gate_pass"] is True


def test_near_zero_gate_rejects_force_larger_than_real_noise_floor() -> None:
    base_rows = []
    candidate_rows = []
    for index, real_force in enumerate([-0.10, -0.05, 0.05, 0.10]):
        common = {
            "run_id": 1,
            "target_index": index,
            "regime_code": 1,
            "pwm_real": 0,
            "cart_vel_real_m_s": 0.0,
            "force_real_n": real_force,
        }
        base_rows.append({**common, "force_sim_n": 0.0})
        candidate_rows.append({**common, "force_sim_n": 0.30})

    metrics = near_zero_force_metrics(base_rows, candidate_rows)

    assert metrics["real_abs_force_p90_n"] == 0.10
    assert metrics["candidate_abs_force_p90_n"] == 0.30
    assert metrics["gate_pass"] is False


def test_near_zero_gate_allows_small_force_inside_observed_real_noise_floor() -> None:
    base_rows = []
    candidate_rows = []
    for index, real_force in enumerate([-0.10, -0.10, 0.01, 0.01]):
        common = {
            "run_id": 1,
            "target_index": index,
            "regime_code": 1,
            "pwm_real": 0,
            "cart_vel_real_m_s": 0.0,
            "force_real_n": real_force,
        }
        base_rows.append({**common, "force_sim_n": 0.0})
        candidate_rows.append({**common, "force_sim_n": 0.5 * real_force})

    metrics = near_zero_force_metrics(base_rows, candidate_rows)

    assert metrics["candidate_abs_force_p90_n"] < metrics["real_abs_force_p90_n"]
    assert metrics["gate_pass"] is True


def test_near_zero_gate_also_rejects_force_mae_regression() -> None:
    base_rows = []
    candidate_rows = []
    for index, real_force in enumerate((-0.1, -0.1, 0.1, 0.1)):
        common = {
            "run_id": 1,
            "target_index": index,
            "regime_code": 1,
            "pwm_real": 0,
            "cart_vel_real_m_s": 0.0,
            "force_real_n": real_force,
        }
        base_rows.append({**common, "force_sim_n": real_force})
        candidate_rows.append({**common, "force_sim_n": 0.0})

    metrics = near_zero_force_metrics(base_rows, candidate_rows)

    assert metrics["candidate_does_not_exceed_real_p90"] is True
    assert metrics["candidate_does_not_regress_force_mae"] is False
    assert metrics["gate_pass"] is False


def test_full_final_gate_accepts_exact_pwm_and_bounded_fidelity_improvement() -> None:
    base_rows, candidate_rows = _passing_full_contract_rows()

    report = evaluate_final_gates(base_rows, candidate_rows)

    assert report["pwm_alignment"]["gate_pass"] is True
    assert report["fidelity"]["gate_pass"] is True
    assert report["saturation"]["gate_pass"] is True
    assert report["diagnostic_gate_pass"] is True
    assert report["accepted_for_ppo"] is True


def test_full_final_gate_rejects_any_applied_pwm_mismatch() -> None:
    base_rows, candidate_rows = _passing_full_contract_rows()
    candidate_rows[0]["pwm_sim"] = 0

    report = evaluate_final_gates(base_rows, candidate_rows)

    assert report["pwm_alignment"]["match_fraction"] < 1.0
    assert report["pwm_alignment"]["gate_pass"] is False
    assert report["accepted_for_ppo"] is False


def test_full_final_gate_rejects_excessive_residual_saturation() -> None:
    base_rows, candidate_rows = _passing_full_contract_rows()
    for row in candidate_rows[:3]:
        row["network_component_n"] = 1.8

    report = evaluate_final_gates(base_rows, candidate_rows)

    assert report["saturation"]["component_saturation_fraction"] > 0.05
    assert report["saturation"]["gate_pass"] is False
    assert report["accepted_for_ppo"] is False


def test_final_gate_refuses_promotion_when_reversal_is_too_late() -> None:
    base_rows = []
    candidate_rows = []
    for index in range(20):
        real_velocity = max(-0.1, 0.1 - 0.05 * max(0, index - 2))
        sim_velocity = max(-0.1, 0.1 - 0.005 * max(0, index - 2))
        common = {
            "run_id": 1,
            "target_index": index,
            "time_s": index * 0.002,
            "regime_code": 4,
            "pwm_real": 310 if index < 2 else -310,
            "cart_vel_real_m_s": real_velocity,
            "force_real_n": 0.0,
        }
        base_rows.append({**common, "cart_vel_sim_m_s": real_velocity, "force_sim_n": 0.0})
        candidate_rows.append({**common, "cart_vel_sim_m_s": sim_velocity, "force_sim_n": 0.0})
    for index, real_force in enumerate([-0.1, -0.05, 0.05, 0.1], start=100):
        common = {
            "run_id": 2,
            "target_index": index,
            "time_s": index * 0.002,
            "regime_code": 1,
            "pwm_real": 0,
            "cart_vel_real_m_s": 0.0,
            "cart_vel_sim_m_s": 0.0,
            "force_real_n": real_force,
        }
        base_rows.append({**common, "force_sim_n": 0.0})
        candidate_rows.append({**common, "force_sim_n": 0.02})

    report = evaluate_final_gates(base_rows, candidate_rows)

    assert report["near_zero_force"]["gate_pass"] is True
    assert report["reversal_timing"]["gate_pass"] is False
    assert report["accepted_for_ppo"] is False


def test_reused_heldout_can_report_gates_but_cannot_promote() -> None:
    base_rows, candidate_rows = _passing_full_contract_rows()

    report = evaluate_final_gates(base_rows, candidate_rows, reused_heldout=True)

    assert report["diagnostic_gate_pass"] is True
    assert report["heldout_used_for_training_or_selection"] is True
    assert report["accepted_for_ppo"] is False
