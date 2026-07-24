from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT / "cartpole_direct_pwm_v3" / "cartpole_direct_pwm_v3.ino"


def firmware_source() -> str:
    return FIRMWARE.read_text(encoding="utf-8")


def test_requested_command_mutations_are_centralized_under_one_lock() -> None:
    source = firmware_source()

    assert "struct RequestedCommandState" in source
    assert "static void commitRequestedCommand(" in source
    assert "static void expireRequestedCommand(" in source
    assert "static RequestedCommandState snapshotRequestedCommand(" in source
    assert "volatile int requestedPwm" not in source
    assert "volatile uint32_t requestedSequence" not in source
    assert "volatile uint32_t requestedRxUs" not in source


def test_raw_samples_cross_cores_through_freertos_queue() -> None:
    source = firmware_source()

    assert "QueueHandle_t rawLogQueue" in source
    assert "xQueueSend(rawLogQueue" in source
    assert "xQueueReceive(rawLogQueue" in source
    assert "logHead" not in source
    assert "logTail" not in source


def test_raw_logging_cannot_starve_50hz_state_telemetry() -> None:
    source = firmware_source()

    assert "SERIAL_BAUD = 1000000" in source
    assert "CONTROL_TASK_CORE = 1" in source
    assert "SERIAL_TASK_CORE = 0" in source
    assert "RAW_LINES_PER_IO_PASS" in source

    serial_task = source.split("static void serialIoTask", 1)[1].split("void setup()", 1)[0]
    telemetry_check = serial_task.index("streamTelemetry50Hz")
    raw_receive = serial_task.index("xQueueReceive(rawLogQueue")
    assert telemetry_check < raw_receive
    assert "rawLinesPrinted < RAW_LINES_PER_IO_PASS" in serial_task
    assert "Serial.availableForWrite()" in source
    assert "xQueuePeek(rawLogQueue" in serial_task


def test_direct_pwm_firmware_keeps_backup_rail_limits_inside_shortest_measured_travel() -> None:
    source = firmware_source()

    assert "CART_SOFT_LIMIT_COUNTS = 12000" in source
    assert "CART_HARD_LIMIT_COUNTS = 13200" in source
