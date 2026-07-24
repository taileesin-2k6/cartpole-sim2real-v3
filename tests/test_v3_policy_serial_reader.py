from collections import deque
import importlib.util
from pathlib import Path
import sys
import time


MODULE_PATH = Path(__file__).resolve().parents[1] / "pi" / "real_pwm_policy_runner_v3.py"
SPEC = importlib.util.spec_from_file_location("real_pwm_policy_runner_v3", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
SerialLineReader = MODULE.SerialLineReader
read_until_state = MODULE.read_until_state


class FakeSerial:
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = deque(lines)

    def readline(self) -> bytes:
        if self.lines:
            return self.lines.popleft()
        time.sleep(0.001)
        return b""


def state_line(esp_us: int) -> bytes:
    return f"STATE,{esp_us},0,0,0,0,0,0,0,0,0\n".encode()


def test_reader_thread_drains_raw_while_policy_thread_is_busy_and_returns_latest_state() -> None:
    serial = FakeSerial(
        [b"RAW,old\n", state_line(20_000)]
        + [f"RAW,{i}\n".encode() for i in range(100)]
        + [state_line(40_000)]
    )
    reader = SerialLineReader(serial, capacity=256)
    reader.start()
    try:
        # Simulate an inference/logging pause while the reader continues draining.
        time.sleep(0.02)
        state, side = read_until_state(reader, 0.1)
    finally:
        reader.close()

    assert state is not None
    assert state.esp_time_us == 40_000
    assert len(side) == 101
    assert reader.dropped_lines == 0
