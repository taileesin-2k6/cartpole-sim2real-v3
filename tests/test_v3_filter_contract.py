from __future__ import annotations

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "artifacts" / "v3_lowpass" / "filter_contract.json"
FIRMWARE_PATH = ROOT / "cartpole_direct_pwm_v3" / "cartpole_direct_pwm_v3.ino"
ACTION_PATH = ROOT / "source" / "cartpole_sim2real_v3" / "actions.py"
ENV_CFG_PATH = ROOT / "source" / "cartpole_sim2real_v3" / "cartpole_env_cfg.py"
MDP_PATH = ROOT / "source" / "cartpole_sim2real_v3" / "mdp.py"


def _extract(pattern: str, source: str) -> float:
    match = re.search(pattern, source)
    assert match is not None, pattern
    return float(match.group(1))


def test_firmware_and_sim_tau_match_real_data_contract() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    firmware = FIRMWARE_PATH.read_text(encoding="utf-8")
    actions = ACTION_PATH.read_text(encoding="utf-8")

    firmware_cart = _extract(r"CART_VEL_FILTER_TAU_S\s*=\s*([0-9.]+)f", firmware)
    firmware_pole = _extract(r"POLE_VEL_FILTER_TAU_S\s*=\s*([0-9.]+)f", firmware)
    sim_cart = _extract(r"cart_velocity_filter_tau_s:\s*float\s*=\s*([0-9.]+)", actions)
    sim_pole = _extract(r"pole_velocity_filter_tau_s:\s*float\s*=\s*([0-9.]+)", actions)

    expected_cart = contract["selected"]["cart_velocity_filter_tau_s"]
    expected_pole = contract["selected"]["pole_velocity_filter_tau_s"]
    assert firmware_cart == sim_cart == expected_cart == 0.001
    assert firmware_pole == sim_pole == expected_pole == 0.004


def test_causal_recurrence_and_500hz_update_location_are_preserved() -> None:
    firmware = FIRMWARE_PATH.read_text(encoding="utf-8")
    actions = ACTION_PATH.read_text(encoding="utf-8")
    assert "dt / (CART_VEL_FILTER_TAU_S + dt)" in firmware
    assert "dt / (POLE_VEL_FILTER_TAU_S + dt)" in firmware
    assert "self.cfg.physics_dt_s / (self.cfg.cart_velocity_filter_tau_s + self.cfg.physics_dt_s)" in actions
    assert "self.cfg.physics_dt_s / (self.cfg.pole_velocity_filter_tau_s + self.cfg.physics_dt_s)" in actions
    apply_body = actions.split("def apply_actions(self) -> None:", 1)[1].split("def _update_encoder_estimator", 1)[0]
    assert "self._update_encoder_estimator(cart_pos, pole_pos)" in apply_body


def test_policy_observations_read_500hz_estimator_buffers() -> None:
    env_cfg = ENV_CFG_PATH.read_text(encoding="utf-8")
    mdp = MDP_PATH.read_text(encoding="utf-8")
    for function_name in (
        "encoder_cart_pos_500hz",
        "encoder_pole_angle_500hz",
        "encoder_cart_vel_500hz",
        "encoder_pole_vel_500hz",
    ):
        assert f"func=sim2real_mdp.{function_name}" in env_cfg
        assert f"def {function_name}" in mdp


def test_live_replay_uses_public_action_term_count_api() -> None:
    actions = ACTION_PATH.read_text(encoding="utf-8")
    harness = (ROOT / "scripts" / "v3" / "isaac_live_observation_replay.py").read_text(encoding="utf-8")
    assert "def replay_encoder_counts(" in actions
    assert "term.replay_encoder_counts(" in harness
    assert "term._update_encoder_estimator(" not in harness
    assert "60_000" not in harness
    assert "1_600" not in harness


def test_sim_pole_observation_uses_real_positive_right_convention() -> None:
    actions = ACTION_PATH.read_text(encoding="utf-8")
    harness = (ROOT / "scripts" / "v3" / "isaac_live_observation_replay.py").read_text(encoding="utf-8")
    assert "pole_observation_sign: float = -1.0" in actions
    assert "canonical_pole = self.cfg.pole_observation_sign * pole_pos" in actions
    assert "pole_angle = -isaac_obs[1]" in harness


def test_raw_rows_use_the_exact_encoder_snapshot_used_by_velocity_estimator() -> None:
    firmware = FIRMWARE_PATH.read_text(encoding="utf-8")
    push_body = firmware.split("static void pushRawSample", 1)[1].split("static bool tryPrintSample", 1)[0]
    assert "measuredCartCount = readCartCount();" in firmware
    assert "measuredPoleCount = readPoleCountConvention();" in firmware
    assert "s.sampleUs = lastMeasuredSampleUs;" in push_body
    assert "s.cartCount = measuredCartCount;" in push_body
    assert "s.poleCount = measuredPoleCount;" in push_body
    assert "readCartCount()" not in push_body
    assert "readPoleCountConvention()" not in push_body


def test_contract_artifact_hashes_match_workspace_evidence() -> None:
    import hashlib

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    for artifact in contract["artifacts"]:
        path = ROOT / artifact["path"]
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]
