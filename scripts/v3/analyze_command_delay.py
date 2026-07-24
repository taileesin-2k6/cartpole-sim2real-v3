#!/usr/bin/env python3
"""Join V3 host/RAW timing by sequence and report command/application delay."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import re

from command_delay import ClockAlignment, compute_delay_sample, unwrap_u32


RAW_FIELDS = (
    "kind", "run_id", "sample_us", "sequence_id", "rx_us", "write_us",
    "pwm_command", "pwm_applied", "driver_pwm", "cart_count", "cart_pos_m",
    "cart_vel_m_s", "pole_count", "pole_angle_rad", "pole_vel_rad_s", "enabled",
    "soft_override", "hard_fault", "loop_count", "dropped_samples",
)
ACK_TIMING_RE = re.compile(
    r"^V3_ACK,sequence_id=(\d+),pwm=(-?\d+),rx_us=(\d+),marker_us=(\d+),marker_count=(\d+)$"
)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "mad": None, "p10": None,
                "p90": None, "p95": None, "min": None, "max": None}
    median = statistics.median(values)
    return {
        "count": len(values),
        "median": median,
        "mad": statistics.median(abs(value - median) for value in values),
        "p10": percentile(values, 0.10),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def lift_near_sample(raw_us: int, sample_unwrapped_us: int) -> int:
    epoch = sample_unwrapped_us & ~0xFFFFFFFF
    candidates = (epoch + raw_us, epoch + raw_us - (1 << 32), epoch + raw_us + (1 << 32))
    return min(candidates, key=lambda value: abs(value - sample_unwrapped_us))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_raw(path: Path) -> list[dict[str, int | float | str]]:
    rows: list[dict[str, int | float | str]] = []
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            fields = line.rstrip("\r\n").split(",")
            if len(fields) != len(RAW_FIELDS) or fields[0] != "RAW":
                continue
            row: dict[str, int | float | str] = dict(zip(RAW_FIELDS, fields))
            for name in (
                "run_id", "sample_us", "sequence_id", "rx_us", "write_us", "pwm_command",
                "pwm_applied", "driver_pwm", "cart_count", "pole_count", "enabled",
                "soft_override", "hard_fault", "loop_count", "dropped_samples",
            ):
                row[name] = int(row[name])
            rows.append(row)
    sample_unwrapped = unwrap_u32([int(row["sample_us"]) for row in rows])
    for row, sample_us in zip(rows, sample_unwrapped):
        row["sample_us_unwrapped"] = sample_us
        row["rx_us_unwrapped"] = lift_near_sample(int(row["rx_us"]), sample_us)
        row["write_us_unwrapped"] = lift_near_sample(int(row["write_us"]), sample_us)
    return rows


def read_ack_markers(path: Path) -> dict[int, tuple[int, int]]:
    markers: dict[int, tuple[int, int]] = {}
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            match = ACK_TIMING_RE.match(line.rstrip("\r\n"))
            if match:
                markers[int(match.group(1))] = (int(match.group(4)), int(match.group(5)))
    return markers


def build_alignments(sync_rows: list[dict[str, str]]) -> list[tuple[int, ClockAlignment]]:
    if not sync_rows:
        raise ValueError("sync_events.csv contains no rows")
    rx_unwrapped = unwrap_u32([int(row["esp_rx_us"]) for row in sync_rows])
    candidates: list[tuple[int, ClockAlignment]] = []
    for row, esp_rx in zip(sync_rows, rx_unwrapped):
        processing = (int(row["esp_tx_us"]) - int(row["esp_rx_us"])) & 0xFFFFFFFF
        esp_tx = esp_rx + processing
        host_send_us = int(row["host_send_ns"]) // 1000
        host_receive_us = int(row["host_receive_ns"]) // 1000
        rtt_us = host_receive_us - host_send_us - processing
        offset_us = (host_send_us + host_receive_us - esp_rx - esp_tx) / 2.0
        candidates.append((host_send_us, ClockAlignment(int(row["sync_id"]), offset_us, rtt_us)))

    # SYNC exchanges are deliberately collected in bursts. USB serial buffering makes
    # one-way timing unknowable for a high-RTT exchange, so retain only the NTP-style
    # lowest-RTT exchange from each burst and interpolate those anchors over the run.
    bursts: list[list[tuple[int, ClockAlignment]]] = []
    for candidate in candidates:
        if not bursts or candidate[0] - bursts[-1][-1][0] > 50_000:
            bursts.append([candidate])
        else:
            bursts[-1].append(candidate)
    return [min(burst, key=lambda item: item[1].rtt_us) for burst in bursts]


def alignment_at(host_us: int, anchors: list[tuple[int, ClockAlignment]]) -> ClockAlignment:
    if host_us <= anchors[0][0]:
        return anchors[0][1]
    if host_us >= anchors[-1][0]:
        return anchors[-1][1]
    for (left_us, left), (right_us, right) in zip(anchors, anchors[1:]):
        if left_us <= host_us <= right_us:
            fraction = (host_us - left_us) / (right_us - left_us)
            offset = left.offset_us + fraction * (right.offset_us - left.offset_us)
            return ClockAlignment(left.sync_id, offset, max(left.rtt_us, right.rtt_us))
    raise AssertionError("host timestamp was not bracketed by alignment anchors")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    args = parser.parse_args()
    campaign_metadata = json.loads(
        (args.campaign_dir / "campaign_summary.json").read_text(encoding="utf-8")
    )
    dry_run = bool(campaign_metadata.get("dry_run_zero_only", False))
    host_rows = read_csv(args.campaign_dir / "host_events.csv")
    sync_rows = read_csv(args.campaign_dir / "sync_events.csv")
    raw_rows = read_raw(args.campaign_dir / "serial.log")
    ack_markers = read_ack_markers(args.campaign_dir / "serial.log")
    alignments = build_alignments(sync_rows)
    gpio_marker_enabled = bool(campaign_metadata.get("gpio_marker_chip"))
    marker_counts = [count for marker_us, count in ack_markers.values() if marker_us and count]
    duplicate_marker_counts = {count for count in marker_counts if marker_counts.count(count) > 1}

    first_raw: dict[tuple[int, int], dict[str, int | float | str]] = {}
    for row in raw_rows:
        first_raw.setdefault((int(row["run_id"]), int(row["sequence_id"])), row)

    output_rows: list[dict[str, object]] = []
    for host in host_rows:
        run_id = int(host["run_id"])
        sequence_id = int(host["sequence_id"])
        requested_pwm = int(host["requested_pwm"])
        host_send_us = int(host["host_send_ns"]) // 1000
        raw = first_raw.get((run_id, sequence_id))
        reject: list[str] = []
        if host["ack_status"] != "ok":
            reject.append(f"ack_{host['ack_status']}")
        if raw is None:
            reject.append("missing_raw")
        alignment = alignment_at(host_send_us, alignments)
        base: dict[str, object] = {
            "run_id": run_id, "trial_id": int(host["trial_id"]),
            "sequence_id": sequence_id, "requested_pwm": requested_pwm,
            "pwm_applied": "", "host_send_us": host_send_us,
            "esp_rx_us_unwrapped": "", "esp_write_us_unwrapped": "",
            "esp_rx_in_host_us": "", "esp_write_in_host_us": "",
            "delay_comm_ms": "", "delay_control_ms": "", "delay_command_total_ms": "",
            "esp_marker_us_unwrapped": "", "marker_count": "", "delay_gpio_total_ms": "",
            "alignment_rtt_us": alignment.rtt_us,
        }
        if raw is not None:
            applied = int(raw["pwm_applied"])
            rx_us = int(raw["rx_us_unwrapped"])
            write_us = int(raw["write_us_unwrapped"])
            base.update({"pwm_applied": applied, "esp_rx_us_unwrapped": rx_us,
                         "esp_write_us_unwrapped": write_us})
            marker = ack_markers.get(sequence_id)
            if marker is not None:
                marker_us_raw, marker_count = marker
                marker_us = lift_near_sample(marker_us_raw, int(raw["sample_us_unwrapped"])) if marker_us_raw else 0
                base.update({"esp_marker_us_unwrapped": marker_us, "marker_count": marker_count})
                if marker_us:
                    base["delay_gpio_total_ms"] = (write_us - marker_us) / 1000.0
            if gpio_marker_enabled:
                if marker is None or not marker[0] or not marker[1]:
                    reject.append("missing_gpio_marker")
                elif marker[1] in duplicate_marker_counts:
                    reject.append("duplicate_gpio_marker_count")
                elif float(base["delay_gpio_total_ms"]) < 0.0 or float(base["delay_gpio_total_ms"]) > 10.0:
                    reject.append("invalid_gpio_total_delay")
            if applied != requested_pwm:
                reject.append("pwm_mismatch_or_safety_override")
            if not int(raw["enabled"]):
                reject.append("motor_disabled")
            if int(raw["soft_override"]):
                reject.append("soft_override")
            if int(raw["hard_fault"]):
                reject.append("hard_fault")
            if int(raw["dropped_samples"]):
                reject.append("dropped_samples")
            try:
                delay = compute_delay_sample(
                    host_send_us=host_send_us,
                    esp_rx_us_unwrapped=rx_us,
                    esp_write_us_unwrapped=write_us,
                    alignment=alignment,
                )
                base.update({
                    "esp_rx_in_host_us": delay.esp_rx_in_host_us,
                    "esp_write_in_host_us": delay.esp_write_in_host_us,
                    "delay_comm_ms": delay.delay_comm_ms,
                    "delay_control_ms": delay.delay_control_ms,
                    "delay_command_total_ms": delay.delay_command_total_ms,
                })
                if delay.delay_comm_ms < -alignment.rtt_us / 2000.0:
                    reject.append("negative_comm_beyond_alignment_uncertainty")
                if delay.delay_control_ms < 0 or delay.delay_control_ms > 10:
                    reject.append("invalid_control_delay")
            except ValueError as exc:
                reject.append(str(exc).replace(" ", "_"))
        base["valid"] = not reject
        base["reject_reason"] = ";".join(reject)
        output_rows.append(base)

    fields = [
        "run_id", "trial_id", "sequence_id", "requested_pwm", "pwm_applied",
        "host_send_us", "esp_rx_us_unwrapped", "esp_write_us_unwrapped",
        "esp_rx_in_host_us", "esp_write_in_host_us", "delay_comm_ms",
        "delay_control_ms", "delay_command_total_ms", "alignment_rtt_us", "valid",
        "esp_marker_us_unwrapped", "marker_count", "delay_gpio_total_ms",
        "reject_reason",
    ]
    with (args.campaign_dir / "delay_samples.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    valid = [row for row in output_rows if row["valid"]]
    dry_run_allowed_rejections = {"motor_disabled"}
    dry_run_protocol_gate_pass = dry_run and bool(output_rows) and all(
        set(str(row["reject_reason"]).split(";")) <= dry_run_allowed_rejections
        for row in output_rows
    )
    report = {
        "analysis_mode": "dry_run_protocol_safety" if dry_run else "measurement",
        "measurement_eligible": not dry_run,
        "dry_run_protocol_gate_pass": dry_run_protocol_gate_pass if dry_run else None,
        "count_total": len(output_rows),
        "count_valid": len(valid),
        "clock_alignment": {
            "min_rtt_us": min(alignment.rtt_us for _, alignment in alignments),
            "median_rtt_us": statistics.median(alignment.rtt_us for _, alignment in alignments),
            "offset_start_us": alignments[0][1].offset_us,
            "offset_end_us": alignments[-1][1].offset_us,
            "offset_drift_us": alignments[-1][1].offset_us - alignments[0][1].offset_us,
        },
        "delay_comm_ms": stats([float(row["delay_comm_ms"]) for row in valid]),
        "delay_control_ms": stats([float(row["delay_control_ms"]) for row in valid]),
        "delay_command_total_ms": stats([float(row["delay_command_total_ms"]) for row in valid]),
        "delay_gpio_total_ms": stats([
            float(row["delay_gpio_total_ms"]) for row in valid if row["delay_gpio_total_ms"] != ""
        ]),
        "by_pwm": {},
        "by_direction": {},
    }
    for pwm in sorted({int(row["requested_pwm"]) for row in valid}):
        selected = [float(row["delay_command_total_ms"]) for row in valid
                    if int(row["requested_pwm"]) == pwm]
        report["by_pwm"][str(pwm)] = stats(selected)  # type: ignore[index]
    for label, predicate in (
        ("negative", lambda pwm: pwm < 0), ("zero", lambda pwm: pwm == 0),
        ("positive", lambda pwm: pwm > 0),
    ):
        selected = [float(row["delay_command_total_ms"]) for row in valid
                    if predicate(int(row["requested_pwm"]))]
        report["by_direction"][label] = stats(selected)  # type: ignore[index]

    (args.campaign_dir / "campaign_summary.json").write_text(
        json.dumps({
            **campaign_metadata,
            "analysis": report,
        }, indent=2) + "\n", encoding="utf-8",
    )
    lines = [
        "# Cartpole V3 command-delay report", "",
        f"- Valid: {len(valid)}/{len(output_rows)}", 
        f"- Clock min/median RTT: {report['clock_alignment']['min_rtt_us']}/"
        f"{report['clock_alignment']['median_rtt_us']} us",
        f"- Clock offset drift: {report['clock_alignment']['offset_drift_us']:.3f} us", "",
    ]
    for name in ("delay_comm_ms", "delay_control_ms", "delay_command_total_ms", "delay_gpio_total_ms"):
        value = report[name]
        lines.append(f"## {name}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(value, indent=2))
        lines.append("```")
        lines.append("")
    (args.campaign_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if valid or dry_run_protocol_gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
