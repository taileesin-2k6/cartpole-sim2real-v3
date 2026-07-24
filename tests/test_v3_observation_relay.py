from io import BytesIO, StringIO

import pytest

from scripts.v3.stream_esp32_observations import relay_stream


class FakeSerial:
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = iter(lines)
        self.writes = BytesIO()

    def write(self, data: bytes) -> int:
        return self.writes.write(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        item = next(self.lines)
        if isinstance(item, Exception):
            raise item
        return item


def test_relay_uses_only_passive_commands_and_stops_after_serial_error() -> None:
    device = FakeSerial([
        b"V3_ACK,enabled=0\n",
        b"V3_ACK,enabled=0\n",
        b"V3_META,firmware=cartpole_direct_pwm_v3_v3_atomic_raw,pwm_bits=10,pwm_hw_max=1023,pwm_right=910,pwm_left=-910,dead_right=198,dead_left=-170\n",
        b"V3_META,control_hz=500,policy_hz=50,zero_mode=coast,motor_sign=-1,cart_sign=1,pole_sign=-1\n",
        b"V3_HEADER,run_id,sample_us,sequence_id,rx_us,write_us,pwm_command,pwm_applied,driver_pwm,cart_count,cart_pos_m,cart_vel_m_s,pole_count,pole_angle_rad,pole_vel_rad_s,enabled,soft_override,hard_fault,loop_count,dropped_samples\n",
        b"V3_ACK,tare=1\n",
        b"V3_ACK,raw_log=1\n",
        RuntimeError("serial lost"),
    ])
    output = StringIO()

    with pytest.raises(RuntimeError, match="serial lost"):
        relay_stream(device, output, tare=True)

    commands = device.writes.getvalue().decode().splitlines()
    assert commands == ["STOP", "DISABLE", "META", "TARE", "RAW_LOG,1", "RAW_LOG,0", "STOP", "DISABLE"]
    transcript = output.getvalue()
    assert "firmware=cartpole_direct_pwm_v3_v3_atomic_raw" in transcript
    assert "control_hz=500" in transcript
