#!/usr/bin/env python3
"""Protocol and clock helpers for Cartpole V3 command-delay campaigns."""

from __future__ import annotations

from typing import NamedTuple
import statistics
import time


class SyncReply(NamedTuple):
    sync_id: int
    host_send_us: int
    esp_rx_us: int
    esp_tx_us: int


class ClockAlignment(NamedTuple):
    sync_id: int
    offset_us: float
    rtt_us: int


class DelayMeasurement(NamedTuple):
    esp_rx_in_host_us: float
    esp_write_in_host_us: float
    delay_comm_ms: float
    delay_control_ms: float
    delay_command_total_ms: float


class SyncSendEvent(NamedTuple):
    host_send_ns: int
    host_send_us: int
    host_write_return_ns: int


def write_sync_command(device, sync_id: int, monotonic_ns=time.monotonic_ns) -> SyncSendEvent:
    """Write SYNC with one canonical host timestamp used by payload and event log."""
    host_send_ns = monotonic_ns()
    host_send_us = host_send_ns // 1000
    device.write(f"SYNC,{sync_id},{host_send_us}\n".encode("ascii"))
    return SyncSendEvent(host_send_ns, host_send_us, monotonic_ns())


def _parse_key_values(payload: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for field in payload.split(","):
        key, separator, value = field.partition("=")
        if not separator or not key or not value:
            raise ValueError(f"invalid key=value field: {field!r}")
        values[key] = value
    return values


def parse_sync_reply(line: str) -> SyncReply:
    """Parse the clock timestamps echoed by the current V3 firmware."""
    prefix = "V3_SYNC_REPLY,"
    if not line.startswith(prefix):
        raise ValueError("expected V3_SYNC_REPLY row")
    values = _parse_key_values(line[len(prefix) :])
    required = ("sync_id", "host_send_us", "esp_rx_us", "esp_tx_us")
    if set(values) != set(required):
        raise ValueError(f"expected fields {required}, got {tuple(values)}")
    return SyncReply(*(int(values[name]) for name in required))


def choose_clock_alignment(
    replies: list[tuple[SyncReply, int]],
) -> ClockAlignment:
    """Choose the lowest-network-RTT exchange and estimate host minus ESP clock."""
    if not replies:
        raise ValueError("at least one sync reply is required")

    def network_rtt(item: tuple[SyncReply, int]) -> int:
        reply, host_receive_us = item
        return ((host_receive_us - reply.host_send_us)
                - (reply.esp_tx_us - reply.esp_rx_us))

    reply, host_receive_us = min(replies, key=network_rtt)
    rtt_us = network_rtt((reply, host_receive_us))
    if rtt_us < 0:
        raise ValueError("negative sync RTT")
    offset_us = (
        reply.host_send_us + host_receive_us - reply.esp_rx_us - reply.esp_tx_us
    ) / 2.0
    return ClockAlignment(reply.sync_id, offset_us, rtt_us)


def unwrap_u32(values: list[int]) -> list[int]:
    """Unwrap ordered ESP32 ``micros()`` values into an increasing timeline."""
    result: list[int] = []
    epoch = 0
    previous: int | None = None
    for value in values:
        if not 0 <= value <= 0xFFFFFFFF:
            raise ValueError(f"not a uint32 timestamp: {value}")
        if previous is not None and value < previous and previous - value > 0x80000000:
            epoch += 1 << 32
        result.append(epoch + value)
        previous = value
    return result


def compute_delay_sample(
    *,
    host_send_us: int,
    esp_rx_us_unwrapped: int,
    esp_write_us_unwrapped: int,
    alignment: ClockAlignment,
) -> DelayMeasurement:
    if esp_write_us_unwrapped < esp_rx_us_unwrapped:
        raise ValueError("ESP first-write timestamp precedes receive timestamp")
    esp_rx_in_host_us = esp_rx_us_unwrapped + alignment.offset_us
    esp_write_in_host_us = esp_write_us_unwrapped + alignment.offset_us
    return DelayMeasurement(
        esp_rx_in_host_us,
        esp_write_in_host_us,
        (esp_rx_in_host_us - host_send_us) / 1000.0,
        (esp_write_us_unwrapped - esp_rx_us_unwrapped) / 1000.0,
        (esp_write_in_host_us - host_send_us) / 1000.0,
    )


def summarize_fixed_delay_replay(
    real_total_delays_ms: list[float], *, fixed_delay_ms: float, physics_dt_ms: float
) -> dict[str, float | int]:
    """Compare real applied transitions with a fixed-step simulator transition."""
    if not real_total_delays_ms:
        raise ValueError("at least one real transition is required")
    errors = [abs(value - fixed_delay_ms) for value in real_total_delays_ms]
    ordered = sorted(errors)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "transition_count": len(errors),
        "fixed_delay_ms": fixed_delay_ms,
        "physics_dt_ms": physics_dt_ms,
        "median_absolute_timing_error_ms": statistics.median(errors),
        "p90_absolute_timing_error_ms": percentile(0.90),
        "max_absolute_timing_error_ms": max(errors),
        "fraction_within_one_physics_tick": sum(error <= physics_dt_ms for error in errors) / len(errors),
    }
