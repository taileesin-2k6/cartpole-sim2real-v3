# V3 Model180 PID-Envelope-B Real Deployment Logs - 2026-07-16

## Files

- `runs/real/pi_pull/v3_model180_pid_envelope_b_pwm910_20260716_041152.jsonl`
- `runs/real/pi_pull/v3_model180_pid_envelope_b_pwm910_20260716_041403.jsonl`

## Result Summary

Both logs were saved by the deploy command through `--log-file "$LOG"`.

| Log | Stop reason | Valid frames | Duration | Outcome |
|---|---:|---:|---:|---|
| `041152` | `duration_complete` | 2951 | 60.0 s | PASS 60 s |
| `041403` | `keyboard_stop` | 4321 | 86.6 s | PASS until manual stop |

No `CART OUT` or `POLE OUT` event appears in these two runs.

## Behavior Check

The user's observation is correct: the policy is shaky at the beginning, then it
settles into a much calmer upright behavior.

### Run `041152`

| Window | cart max | angle max | cart vel p95 | pole vel p95 | PWM p50/p95 | sat >=900 |
|---|---:|---:|---:|---:|---:|---:|
| 0-5 s | 0.1137 m | 5.18 deg | 0.290 m/s | 1.077 rad/s | 228 / 705 | 1.22% |
| 5-15 s | 0.0828 m | 2.25 deg | 0.178 m/s | 0.890 rad/s | 172 / 496 | 0.00% |
| 15-60 s | 0.1116 m | 3.15 deg | 0.175 m/s | 0.846 rad/s | 166 / 508 | 0.00% |

### Run `041403`

| Window | cart max | angle max | cart vel p95 | pole vel p95 | PWM p50/p95 | sat >=900 |
|---|---:|---:|---:|---:|---:|---:|
| 0-5 s | 0.1906 m | 6.75 deg | 0.439 m/s | 1.253 rad/s | 402 / 910 | 5.60% |
| 5-15 s | 0.1440 m | 3.83 deg | 0.300 m/s | 0.966 rad/s | 281 / 714 | 0.40% |
| 15-86.6 s | 0.1230 m | 3.60 deg | 0.193 m/s | 0.970 rad/s | 197 / 554 | 0.00% |
| last 10 s | 0.0893 m | 2.93 deg | 0.191 m/s | 0.874 rad/s | 198 / 568 | 0.00% |

## Interpretation

The first few seconds are still aggressive. In the harsher `041403` run, cart
almost reaches the configured `0.20 m` soft limit during the first 5 seconds
(`cart max = 0.1906 m`). The policy also hits high PWM early (`p95 = 910`,
`sat >=900 = 5.60%`).

After the transient, the policy becomes much closer to the PID envelope:

- PWM saturation drops to `0%`.
- Cart stays inside the rail margin.
- Pole angle p95 is roughly `1.8-2.0 deg` near the end.
- Policy PWM p50 settles around `~170-200`, close to the PID reference p50.

This is a major improvement over the previous model290 bang-bang behavior. The
remaining issue is startup/recovery transient, not steady-state upright control.

## Next Gate

For the next training/eval gate, split metrics into:

1. startup window: first `0-5 s`;
2. settled window: after `5 s`.

The policy should pass both:

- `startup cart max < 0.18 m` for the normal safety rail, or lower if using a
  stricter curriculum gate;
- `settled sat >=900 ~= 0%`;
- `settled angle p95 <= 2-3 deg`;
- no `CART OUT` / `POLE OUT`.
