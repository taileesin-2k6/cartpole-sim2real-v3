# PID Upright Log Readout - 2026-07-15 21:15:14

## Files

- Raw JSONL: `runs/real/pi_pull/pid_upright_v3tau_kd1040_20260715_211514.jsonl`
- Auto summary: `runs/real/pi_pull/pid_upright_v3tau_kd1040_20260715_211514.jsonl.summary.json`
- This readout: `runs/real/pi_pull/pid_upright_v3tau_kd1040_20260715_211514_README.md`

## Firmware / Gains

- ESP32 control loop: 500 Hz, `dt_us` median = 2000 us, p95 = 2000 us
- `Kp = 67.0`
- `Ki = 0.0`
- `Kd = 10.40`
- `CART_WEIGHT = 0.00065`
- `CART_VEL_WEIGHT = 0.0006`
- `angleVelTau = 0.004 s`
- `cartVelTau = 0.001 s`

## New PID Tuned Result

Rows evaluated: enabled and upright, `abs(pole_angle) <= 5 deg`.

| Metric | Value |
|---|---:|
| eval rows | 8050 |
| angle p95 | 1.125 deg |
| angle max | 3.825 deg |
| cart position p95 | 0.0242 m |
| cart velocity p95 | 0.0758 m/s |
| cart velocity max | 0.2889 m/s |
| pole velocity p95 | 0.6541 rad/s |
| PWM abs p50 | 185 |
| PWM abs p95 | 402.6 |
| PWM abs max | 947 |
| PWM saturation `abs(pwm) >= 900` | 0.012% |
| PWM zero ratio | 40.4% |
| PWM sign flips | 33.8 / s |

## Comparison

| Run | angle p95 | cart vel p95 | pole vel p95 | PWM p50 | PWM p95 | PWM max | sat >=900 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PID old tau | 0.90 deg | 0.0560 m/s | 0.3226 rad/s | 192 | 329 | 493 | 0% |
| PID fast tau, old Kd 16.4 | 2.25 deg | 0.3637 m/s | 1.9730 rad/s | 582 | 1000 | 1000 | 20.25% |
| PID fast tau, tuned Kd 10.4 | 1.125 deg | 0.0758 m/s | 0.6541 rad/s | 185 | 402.6 | 947 | 0.012% |
| V3 policy model290 fail | 4.05 deg | 0.5091 m/s | 1.9262 rad/s | 821 | 910 | 910 | 45.13% |

## Readout

The tuned PID is much calmer than the previous fast-filter PID. The old `Kd=16.4`
version was effectively hammering the actuator: p95 PWM reached full scale and
about 20% of upright samples saturated. With `Kd=10.4`, saturation is almost
gone and p95 PWM drops to about 403.

Compared with the working old-tau PID, this tuned fast-filter PID is still more
active. Pole velocity p95 is about 2x higher and cart velocity p95 is about 35%
higher, but the commanded PWM distribution is still in a plausible expert range.

The failed V3 policy is a different regime. Even around upright, it spends a very
large fraction of frames near max PWM. That is the bang-bang signature: policy
PWM p50 is already 821 and p95 is 910, while the tuned PID p50 is 185 and p95 is
403.

## Practical Conclusion

This PID log is usable as a real upright expert/reference distribution:

- Around upright, a deployable policy should usually stay near the PID PWM range,
  roughly p50 around 150-250 and p95 below about 400-500.
- A policy that keeps sending near `+/-910` while angle is still within about
  `+/-5 deg` is over-aggressive relative to the real controller that works.
- The tuned fast-filter PID is no longer the severe jitter problem; the remaining
  policy failure is mainly policy action distribution / reward / training
  distribution, not ESP32 timing.

## Re-run V3 Policy Model290 For Fresh Comparison

Current ESP32 may be running the PID firmware from this log. To compare the
policy again, first flash the direct PWM V3 firmware, then run the policy runner.

Use this command from the laptop:

```bash
ssh -tt cartpole-pi-eth 'cd ~/cartpole-sim2real && PORT=$(ls /dev/serial/by-id/*CP2102* 2>/dev/null | head -n1); ~/.local/bin/arduino-cli upload -b esp32:esp32:esp32 -p "$PORT" cartpole_direct_pwm_v3 && LOG=runs/real/v3_model290_pwm910_rerun_$(date +%Y%m%d_%H%M%S).jsonl && python3 pi/real_pwm_policy_runner_v3.py --artifact artifacts/cartpole_policy_v3_model290 --arm --manual-enable-key --duration-s 60 --max-abs-pwm 910 --start-angle-deg 5 --kill-angle-deg 30 --cart-limit-m 0.18 --align-print-period-s 0.1 --log-file "$LOG"; echo LOG=$LOG'
```

Operator flow:

1. Wait until align lines are printing.
2. Press `z` to tare / clear fault.
3. Move pole close to upright.
4. Press `e` to enable and arm policy.
5. Press `q` or `s` if it becomes unsafe.

Expected log content:

- Pi policy frame: observation, `action_raw`, `policy_pwm`
- ESP32 telemetry: `cart_pos_m`, `cart_vel_m_s`, `pole_angle_rad`,
  `pole_vel_rad_s`, `esp_pwm`, enabled/fault/rail flags
- Timing events: Pi send events and ESP state frames, enough to compare whether
  ESP32 applies the commanded PWM within the 50 Hz policy frame.

After the run, pull it with:

```bash
rsync -av cartpole-pi-eth:~/cartpole-sim2real/runs/real/v3_model290_pwm910_rerun_*.jsonl runs/real/pi_pull/
```

Then compare the fresh run against this PID reference using the same upright
gate: `abs(pole_angle) <= 5 deg`. The main comparison numbers should be
`PWM abs p50`, `PWM abs p95`, `sat >=900`, `cart_vel p95`, and `pole_vel p95`.

## Fresh V3 Policy Model290 Rerun - 2026-07-15 21:29:35

Pulled log:

- `runs/real/pi_pull/v3_model290_pwm910_rerun_20260715_212935.jsonl`

Stop result:

- `STOP reason = cart_limit`
- `fail_class = cart_out`
- valid policy frames: 178
- estimated duration at 50 Hz: 3.56 s
- final fail state: `cart=-0.1851 m`, limit `+/-0.18 m`
- pole was still near upright at fail: `pole=+0.67 deg`, so this was cart-out,
  not pole-out.

Fresh rerun metrics:

| Metric | Value |
|---|---:|
| policy frames | 178 |
| policy PWM abs p50 | 886.5 |
| policy PWM abs p95 | 910 |
| policy saturation `abs(pwm) >= 900` | 48.31% |
| policy sign flips | 20.5 / s |
| cart position p95 abs | 0.1442 m |
| cart velocity p95 abs | 0.4820 m/s |
| pole angle p95 abs | 4.28 deg |
| pole angle max abs | 6.75 deg |
| pole velocity p95 abs | 2.046 rad/s |

Same upright gate as PID, `abs(pole_angle) <= 5 deg`:

| Metric | PID tuned | V3 policy rerun |
|---|---:|---:|
| PWM abs p50 | 185 | 880.5 |
| PWM abs p95 | 402.6 | 910 |
| PWM saturation `abs(pwm) >= 900` | 0.012% | 47.70% |
| cart velocity p95 abs | 0.0758 m/s | 0.4831 m/s |
| pole velocity p95 abs | 0.6541 rad/s | 2.0477 rad/s |

Timing note:

- `pi_sequence_id - esp_sequence_id = 1` for all 178 policy frames.
- That means the state frame is sampled before the just-sent command is applied,
  so the log naturally shows ESP PWM one policy frame behind the command. The
  ACKs still arrive immediately after command send. This is expected for this
  runner and does not explain the failure by itself.

Last phase before cart-out:

```text
seq167 cart=-0.1425 vel=-0.534 pole=+4.05 pvel=+1.334 policy=+910 esp=-910
seq168 cart=-0.1516 vel=-0.383 pole=+5.40 pvel=+1.494 policy=+910 esp=+910
seq169 cart=-0.1483 vel=+0.207 pole=+2.92 pvel=-2.268 policy=-486 esp=+910
seq170 cart=-0.1432 vel=+0.103 pole=+0.45 pvel=-1.986 policy=-493 esp=-486
seq171 cart=-0.1435 vel=-0.132 pole=-1.13 pvel=-1.334 policy=-819 esp=-493
seq172 cart=-0.1483 vel=-0.298 pole=-0.90 pvel=+0.178 policy=-910 esp=-819
seq173 cart=-0.1552 vel=-0.411 pole=-0.45 pvel=+0.149 policy=-910 esp=-910
seq174 cart=-0.1642 vel=-0.503 pole=+0.90 pvel=+1.500 policy=-44  esp=-910
seq175 cart=-0.1732 vel=-0.368 pole=+2.48 pvel=+1.687 policy=+621 esp=-44
seq176 cart=-0.1751 vel=+0.073 pole=+2.02 pvel=-1.200 policy=-910 esp=+621
seq177 cart=-0.1737 vel=-0.071 pole=+0.22 pvel=-1.389 policy=-803 esp=-910
seq178 cart=-0.1774 vel=-0.286 pole=+0.00 pvel=+0.703 policy=-910 esp=-803
cart_limit state cart=-0.1851 pole=+0.67 esp=-910
```

Fresh conclusion:

The fresh run confirms the earlier diagnosis. The ESP32/Pi timing is consistent,
and the failure is not because the pole exceeded the kill angle. The policy keeps
using near-maximum PWM while the pole is still within the upright gate, driving
the cart into the rail limit. Relative to the working PID reference, the policy
is still far too aggressive around small angles.
