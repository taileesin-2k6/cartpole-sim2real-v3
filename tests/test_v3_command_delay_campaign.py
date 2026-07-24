from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "v3" / "command_delay.py"


def load_module():
    spec = importlib.util.spec_from_file_location("v3_command_delay", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sync_reply_round_trip_exposes_all_four_clock_timestamps():
    module = load_module()

    reply = module.parse_sync_reply(
        "V3_SYNC_REPLY,sync_id=7,host_send_us=1200000,"
        "esp_rx_us=410000,esp_tx_us=410025"
    )

    assert reply.sync_id == 7
    assert reply.host_send_us == 1_200_000
    assert reply.esp_rx_us == 410_000
    assert reply.esp_tx_us == 410_025


def test_clock_alignment_uses_lowest_rtt_sample_and_removes_esp_processing_time():
    module = load_module()
    replies = [
        (module.SyncReply(1, 1_000_000, 100_000, 100_020), 1_000_420),
        (module.SyncReply(2, 2_000_000, 1_100_000, 1_100_020), 2_000_120),
    ]

    alignment = module.choose_clock_alignment(replies)

    assert alignment.sync_id == 2
    assert alignment.rtt_us == 100
    assert alignment.offset_us == 900_050


def test_u32_microsecond_unwrapper_crosses_wrap_without_time_going_backwards():
    module = load_module()

    assert module.unwrap_u32([4_294_967_290, 5, 20]) == [
        4_294_967_290,
        4_294_967_301,
        4_294_967_316,
    ]


def test_delay_sample_uses_first_write_not_motion_and_splits_delay_components():
    module = load_module()
    sample = module.compute_delay_sample(
        host_send_us=1_000_000,
        esp_rx_us_unwrapped=100_800,
        esp_write_us_unwrapped=102_000,
        alignment=module.ClockAlignment(3, 900_000.0, 100),
    )

    assert sample.delay_comm_ms == 0.8
    assert sample.delay_control_ms == 1.2
    assert sample.delay_command_total_ms == 2.0


def test_fixed_delay_replay_reports_transition_error_and_one_tick_fraction():
    module = load_module()

    replay = module.summarize_fixed_delay_replay(
        [1.5, 2.0, 3.0, 4.5], fixed_delay_ms=2.0, physics_dt_ms=2.0
    )

    assert replay["median_absolute_timing_error_ms"] == 0.75
    assert replay["fraction_within_one_physics_tick"] == 0.75


def test_approved_nominal_delay_and_campaign_provenance_are_committed() -> None:
    actions = (ROOT / "source" / "cartpole_sim2real_v3" / "actions.py").read_text(encoding="utf-8")
    calibration = (ROOT / "notes" / "calib.md").read_text(encoding="utf-8")

    assert "command_delay_s: float = 0.004" in actions
    assert "command_delay_steps_500hz = 2" in calibration
    assert "nominal_status = provisional_usb_only" in calibration
    assert "v6_usb_heldout_20260713_001253" in actions


def test_sync_write_uses_the_same_timestamp_in_payload_and_host_event() -> None:
    module = load_module()

    class SerialSink:
        payload = b""

        def write(self, payload: bytes) -> int:
            self.payload = payload
            return len(payload)

    sink = SerialSink()
    event = module.write_sync_command(sink, 9, monotonic_ns=lambda: 1_234_567_890)

    assert sink.payload == b"SYNC,9,1234567\n"
    assert event.host_send_ns == 1_234_567_890
    assert event.host_send_us == 1_234_567
