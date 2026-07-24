# Báo cáo huấn luyện Cartpole V3: từ B_model180 đến F_model330

Ngày tổng hợp: 2026-07-16  
Phạm vi: task `Isaac-Cartpole-Sim2Real-v3`, hai policy đã được thử trên phần cứng thật là
`B_model180` và `F_model330`.

## 1. Kết luận ngắn

- `B_model180` là policy PPO được **train mới từ iteration 0**, seed 42, 8.000 environment,
  reward candidate B và combined domain randomization.
- `F_model330` **không được train mới từ đầu**. F resume/fine-tune trực tiếp từ checkpoint
  `B model_180.pt`, seed 47, 7.000 environment, đổi reward sang F và đổi reset distribution
  để thêm 30% trạng thái recovery lấy từ envelope log real.
- B giải quyết được bang-bang steady-state và chạy real thành công, nhưng startup có lúc đưa
  cart tới `0.1906 m`, rất gần rail safety `0.20 m`.
- F cải thiện centering, PWM switching và recovery trong sim; thử real cho kết quả tổng thể
  tốt hơn B. Tuy vậy F vẫn dao động quanh tare và sau tác động có thể ổn định tại một điểm
  lệch tare khoảng 4–5 cm.
- Cả B lẫn F chỉ học từ trạng thái reset gần upright/recovery. Không policy nào được tác động
  ngoại lực giữa episode, không học swing-up, và không học chu trình lặp
  `calm -> disturbance -> recovery -> tare -> calm`.

## 2. Contract chung của B và F

| Thành phần | Giá trị |
|---|---|
| Task | `Isaac-Cartpole-Sim2Real-v3` |
| Physics rate | 500 Hz (`dt = 0.002 s`) |
| Policy rate | 50 Hz (`decimation = 10`) |
| Episode | 15 s, tối đa 750 policy steps |
| Action | Direct signed PWM, clamp `[-910, 910]` |
| Observation | `[cart_pos, pole_angle, cart_vel, pole_vel, last_pwm_applied/1023]` |
| Observation source | Encoder-quantized 500 Hz estimator giống runtime real |
| Actor | MLP `5 -> 32 -> 32 -> 1`, ELU |
| Critic | MLP `5 -> 32 -> 32 -> 1`, ELU |
| Recurrent state | Không có |
| Normalization | Identity; không empirical normalization |
| PPO rollout | 16 steps/environment/iteration |
| PPO | 5 epochs, 4 minibatches, LR `1e-3` adaptive, gamma `0.99`, lambda `0.95` |
| PPO regularization | entropy `0.005`, desired KL `0.01`, clip `0.2`, max grad norm `1.0` |

Actuator contract chung:

- PWM deadzone: phải `198`, trái `170`.
- Nominal effective force: phải `3.15 N`, trái `3.09 N`.
- Force clamp: `+/-3.25 N`.
- Learned residual actuator artifact mass-conditioned, residual clamp runtime `0.95 N`.
- Velocity filters: cart `tau = 0.001 s`, pole `tau = 0.004 s`.
- Nominal command delay `0.004 s = 2` physics ticks.
- Allowed randomized delay `{1, 2}` ticks với xác suất `{0.3125, 0.6875}`.

Lưu ý audit: manifest actuator ghi `accepted_for_ppo: false`, nhưng hai run được chạy với
`allow_unaccepted_artifact: true`. Artifact vẫn qua các train/eval/real test trong campaign này,
nhưng trạng thái manifest đó là technical debt cần giữ rõ khi kế thừa sang V4.

## 3. Domain randomization dùng cho cả B và F

Mỗi environment lấy một bộ tham số mới lúc reset episode. B và F dùng cùng combined DR:

| Tham số | Distribution lúc train |
|---|---:|
| Tổng moving mass | Uniform `[0.325, 0.360] kg` |
| Pole mass | Uniform `[0.146, 0.160] kg` |
| Cart body mass | `moving_mass - pole_mass` |
| Pole tip length đại diện | Uniform `[0.365, 0.383] m` |
| Pole COM theo trục z | Uniform `[0.160, 0.170] m` |
| Pole COM x | Uniform `[-0.001, 0.001] m` |
| Pole COM y | Uniform `[-0.002, 0.002] m` |
| Pole inertia scale | Uniform `[0.9, 1.1]` |
| Pole `Izz` | Uniform `[2e-6, 6e-6] kg m^2` |
| Pole joint damping | Uniform `[2.1285e-6, 2.2715e-6]` |
| Pole joint friction | Uniform `[4.75e-7, 5.25e-7]` |
| Pole joint armature | Uniform `[0.001845, 0.002755]` |
| Command delay | Discrete `{1, 2}` ticks |

Chiều dài pole không scale collider riêng cho từng replicated environment. Simulator biểu diễn
ảnh hưởng chiều dài qua inertia scale tỉ lệ với bình phương chiều dài. Moving mass được truyền
vào actuator residual network như một conditioning feature, nhưng policy không quan sát trực
tiếp giá trị mass.

`0.348 kg` chỉ là nominal moving-mass ước lượng thô, không phải phép đo chính xác. Range
`[0.325, 0.360] kg` ở trên là range thực tế đã dùng trong campaign, không nên diễn giải thành
range đã được metrology xác nhận.

Command delay cũng là contract provisional từ USB logs: random một lần mỗi episode giữa 1 và
2 physics ticks. Không random `physics_dt`, không thêm per-step delay jitter và không tách riêng
communication delay/control delay.

## 4. B_model180 được train như thế nào

### 4.1 Provenance

| Thuộc tính | B |
|---|---|
| Run | `2026-07-16_03-07-49_v3_pid_envelope_b_8k_seed42_20260716` |
| Seed | 42 |
| Environments | 8.000 |
| Start | Fresh, `resume: false` |
| Max iterations của run | 400 (`model_0` đến `model_399`) |
| Checkpoint được chọn | `model_180.pt` |
| Artifact | `artifacts/v3_reward_pid_envelope/B_model180` |

Run tiếp tục tới iteration 399 để quan sát plateau, nhưng model được chọn là 180 vì các
checkpoint 190/200 giảm hard-combination survival dù switching có xu hướng thấp hơn.

### 4.2 Initial-state distribution của B

Cart reset:

- Position uniform `[-0.08, 0.08] m`.
- Velocity uniform `[-0.05, 0.05] m/s`.

Pole reset hỗn hợp:

- 60% nominal: angle uniform `[-6, +6] deg`, angular velocity `[-0.25, +0.25] rad/s`.
- 40% hard matching-sign quadrants:
  - `theta` magnitude `[5, 6] deg`.
  - `theta_dot` magnitude `[0.22, 0.25] rad/s`.
  - Chỉ nhấn mạnh hai hướng `(+theta,+theta_dot)` và `(-theta,-theta_dot)`.

Termination của B:

- Cart ngoài `[-0.22, 0.22] m`.
- Pole ngoài `+/-0.6283185 rad` (`+/-36 deg`).
- Hoặc timeout 15 s.

### 4.3 Reward B

Isaac Lab RewardManager nhân tổng weighted reward với environment step `dt = 0.02 s`.
Các hệ số dưới đây là pre-dt weights đã lưu trong `env.yaml` của run.

| Reward term | Dạng chính | Weight B |
|---|---|---:|
| Survival | `1` mỗi step | `+1.0` |
| Pole upright | `exp(-abs(theta)/0.2)` | `+2.0` |
| Cart center | `exp(-abs(x)/0.08)` | `+1.0` |
| Pole boundary | `(abs(theta)/0.628)^2` | `-2.0` |
| Cart boundary | `(abs(x)/0.22)^2` | `-1.0` |
| Pole velocity | `theta_dot^2` | `-0.01` |
| Cart velocity | `x_dot^2` | `-0.10` |
| Old action smoothness | Tắt | `0.0` |
| PWM magnitude | `clamp(action)^2` | `-0.05` |
| PWM delta | `(action_t-action_t-1)^2` | `-0.08` |
| High-magnitude reversal | `relu(-action_t*action_t-1)` | `-0.10` |
| Calm PWM excess | Bình phương phần PWM vượt envelope | `-0.25` |

Calm PWM penalty chỉ bật khi đồng thời:

- `abs(pole angle) <= 5 deg`.
- `abs(pole velocity) <= 0.8 rad/s`.
- `abs(cart position) <= 0.10 m`.
- `abs(cart velocity) <= 0.15 m/s`.

Trong vùng calm này, penalty chỉ bắt đầu khi `abs(PWM) > 500`, scale tới PWM limit 910.
B chưa có tare deadband riêng, real-rail barrier riêng hoặc outward-velocity-near-rail term.

## 5. B đã được test và chọn như thế nào

### 5.1 Plateau checkpoint eval, seed train 42

Mỗi eval dùng 8.000 environment, 15 s:

| Checkpoint | Broad success | Hard-combo success |
|---|---:|---:|
| B180 | 99.725% | 91.050% |
| B190 | 99.350% | 86.038% |
| B200 | 99.125% | 85.138% |

B180 thắng rõ về survival nên được chọn thay vì lấy checkpoint muộn nhất.

### 5.2 Common-seed confirmation

B và C được train lại bằng cùng seed 44 để giảm khả năng kết luận chỉ do seed. Với B seed44:

| Checkpoint | Broad success | Hard-combo success |
|---|---:|---:|
| 180 | 99.888% | 94.600% |
| 190 | 99.775% | 91.838% |
| 200 | 99.850% | 93.588% |

Run seed44 xác nhận reward B có khả năng tạo policy mạnh, nhưng artifact đưa lên real vẫn là
B seed42/model180, không phải B seed44.

### 5.3 PID observation replay

Policy được chạy offline trên observation lấy từ ba log PID real ở 50 Hz:

| PID log | B PWM p50/p95 | Saturation >=900 | Flips/s | Signed correlation |
|---|---:|---:|---:|---:|
| Expert | `245 / 428` | 0% | 9.39 | 0.809 |
| Expert v3tau | `313 / 768.2` | 0.557% | 23.58 | 0.772 |
| v3tau kd1040 | `222 / 478` | 0.496% | 10.67 | 0.887 |

Replay này là open-loop action comparison, không chứng minh closed-loop survival.

### 5.4 Export gate

- TorchScript/reference equivalence pass.
- Max absolute action difference: `1.1921e-7`, nhỏ hơn gate `1e-4`.
- Checkpoint SHA256: `10b27d27c4083f3d04e9956ba5bee3cba7cf20d442fdacf0439a89a6f4b1d9d2`.
- Policy SHA256: `ae054e0574f106dba47e1a6af0222a053a5b67ef158b064b4b03834c0f13787c`.

### 5.5 Real test B

Hai run real:

| Run | Thời lượng | Stop | Kết quả |
|---|---:|---|---|
| `041152` | 60.0 s | `duration_complete` | Pass |
| `041403` | 86.6 s | `keyboard_stop` | Pass tới lúc dừng tay |

Không có `CART OUT` hoặc `POLE OUT`. Vấn đề còn lại nằm ở startup:

- Run `041403`, 0–5 s: cart max `0.1906 m`, PWM p95 `910`, saturation 5.60%.
- Sau 15 s: cart max `0.1230 m`, PWM p95 `554`, saturation 0%.

Đây là bằng chứng dẫn tới campaign D/E/F: steady balance của B đã dùng được, nhưng startup và
recovery có nguy cơ gần chạm rail.

## 6. Từ B sang F đã đổi những gì

### 6.1 F là fine-tune, không phải train fresh

| Thuộc tính | F |
|---|---|
| Run | `2026-07-16_13-35-43_v3_real_recovery_f_7k_seed47_20260716` |
| Seed | 47 |
| Environments | 7.000 |
| Resume | `true` |
| Source run | B seed42 |
| Source checkpoint | `model_180.pt` |
| Fine-tune range | iteration 180 đến 359 |
| Checkpoint được chọn | `model_330.pt` |
| Chênh lệch checkpoint index | `330 - 180 = 150` |
| Artifact | `artifacts/v3_real_recovery/F_model330` |

Trainer log bắt đầu lại tại iteration 180 sau khi load checkpoint; vì vậy không nên dùng hiệu
checkpoint index để khẳng định số optimizer update chính xác theo inclusive/exclusive convention
của RSL-RL. Actor/critic architecture, observation, PWM action, PPO hyperparameters, actuator artifact và
combined DR được giữ nguyên. F thay đổi reward, reset distribution và real cart safety bound.

### 6.2 Reset distribution mới của F

F thay hai reset cart/pole rời nhau bằng một atomic joint reset:

- 70% nominal:
  - Cart position `[-0.08, 0.08] m`.
  - Cart velocity `[-0.05, 0.05] m/s`.
  - Pole angle `[-6, 6] deg`.
  - Pole velocity `[-0.25, 0.25] rad/s`.
- 30% recovery, phân đều bốn sign quadrants:
  - Cart position `[-0.12, 0.12] m`.
  - `abs(cart velocity) = [0.25, 0.55] m/s`.
  - `abs(pole angle) = [0.5, 7.0] deg`.
  - `abs(pole velocity) = [0.8, 2.0] rad/s`.

Envelope recovery này được dựng từ startup traces real B. Nó vẫn chỉ xuất hiện lúc reset;
không có ngoại lực hoặc disturbance giữa episode.

Cart termination được siết từ `+/-0.22 m` xuống real limit `+/-0.20 m`. Pole termination vẫn
`+/-36 deg`.

### 6.3 Reward F so với B

Các base positive/safety terms giữ nguyên, trừ cart boundary normalization đổi theo real limit
`0.20 m`. Các thay đổi:

| Term | B | F | Ý định |
|---|---:|---:|---|
| Pole velocity | `-0.01` | `-0.01` | Giữ nguyên |
| Cart velocity | `-0.10` | `-0.12` | Damping cart mạnh hơn |
| PWM magnitude | `-0.05` | `-0.055` | Giảm command magnitude nhẹ |
| PWM delta | `-0.08` | `-0.10` | Giảm thay đổi PWM |
| High reversal | `-0.10` | `-0.14` | Giảm đổi chiều mạnh |
| Calm PWM excess | `-0.25` | `-0.30` | Bám envelope PID chặt hơn |
| Tare deadband | `0` | `-0.60` | Kéo cart về ngoài deadband 1 cm |
| Real rail barrier | `0` | `-4.0` | Barrier bắt đầu từ 0.12 m, đạt 1 tại 0.20 m |
| Outward velocity near rail | `0` | `-2.0` | Phạt cart đang chạy ra ngoài từ 0.10 m |

Ba term mới của F:

1. `cart_tare_deadband_l2 = (relu(abs(x)-0.01)/0.10)^2`.
2. `cart_real_rail_barrier_l2 = (relu(abs(x)-0.12)/(0.20-0.12))^2`.
3. `outward_cart_velocity_near_rail_l2`: chỉ phạt thành phần velocity đi ra ngoài, gate tăng
   từ `abs(x)=0.10` tới `0.20 m`, velocity scale `0.50 m/s`.

F **không có** `cart_tare_return_velocity_l2`. Term target-velocity hướng về tare chỉ được thêm
sau đó cho G/H/I, không thuộc reward đã tạo ra F330.

## 7. F đã được test và chọn như thế nào

### 7.1 Chọn checkpoint recovery plateau

Mỗi eval dùng 7.000 environment, recovery mode, seed 11:

| Checkpoint | Recovery success | RMS x | Trong +/-2 cm | Rapid reversal/step |
|---|---:|---:|---:|---:|
| F330 | 86.286% | 5.019 cm | 32.825% | 0.0495 |
| F340 | 86.500% | 5.234 cm | 31.421% | 0.0510 |
| F350 | 86.543% | 5.421 cm | 30.354% | 0.0569 |

F340/F350 nhỉnh hơn rất ít về timeout success nhưng centering và switching xấu dần. F330 được
chọn vì trade-off tốt hơn cho mục tiêu real, không phải vì checkpoint cuối.

### 7.2 Final sim comparison B180 và F330

Mỗi dòng dùng cùng evaluator 7.000 environment:

| Mode/metric | B180 | F330 |
|---|---:|---:|
| Broad success | 99.686% | 99.743% |
| Broad RMS x | 5.109 cm | 4.145 cm |
| Broad within +/-2 cm | 27.142% | 36.509% |
| Broad rapid reversal/step | 0.0978 | 0.0570 |
| Hard-combo success | 91.043% | 89.486% |
| Hard RMS x | 7.317 cm | 7.507 cm |
| Recovery success | 85.186% | 86.286% |
| Recovery RMS x | 5.929 cm | 5.019 cm |
| Recovery within +/-2 cm | 24.368% | 32.825% |
| Recovery rapid reversal/step | 0.0836 | 0.0495 |

F cải thiện broad/recovery centering và giảm reversal rõ, đổi lại hard-combo success giảm khoảng
1.56 percentage points so với B.

### 7.3 PID observation replay F

| PID log | F PWM p50/p95 | Saturation >=900 | Flips/s | Signed correlation |
|---|---:|---:|---:|---:|
| Expert | `102 / 307` | 0% | 15.48 | 0.796 |
| Expert v3tau | `261 / 702.6` | 0% | 25.70 | 0.587 |
| v3tau kd1040 | `98 / 344.75` | 0% | 14.39 | 0.893 |

So với B, F dùng PWM p50/p95 thấp hơn trên cả ba trace, nhưng không phải mọi log đều có signed
correlation hoặc flips/s tốt hơn. Vì đây là open-loop replay nên real closed-loop test vẫn là gate
quyết định.

### 7.4 Export gate F

- TorchScript/reference equivalence pass.
- Max absolute action difference: `2.3842e-7`, nhỏ hơn gate `1e-4`.
- Checkpoint SHA256: `eea78f191d131a37b83b979e553adfa409a629be20bb07dfbb2250756e742e5b`.
- Policy SHA256: `346de28f972908cf8f28b4a9e611207f07054a0d0d9dc7ceb87f21e6a094d3bc`.

### 7.5 Real test F330

Log: `runs/real/pi_pull/v3_F_model330_recovery_pwm910_20260716_143631.jsonl`.

- 7.529 enabled policy frames; 152.0 s; dừng bằng `keyboard_stop`.
- Không ghi nhận rail/pole fault trong run.
- 0–5 s: PWM p50/p95 `271/616.95`, saturation 0%, cart range
  `[-0.0536, 0.1136] m`.
- Sau 15 s: PWM p50/p95 `196/541`, saturation 0%, cart mean `+0.0447 m`, RMS velocity
  `0.0940 m/s`, chỉ 20.15% thời gian nằm trong `+/-2 cm`.
- Đoạn tác động tay khoảng 89–106 s: cart range `[-0.0787, 0.1469] m`, PWM p95 `641`, không
  saturation; policy cứu được pole.
- Sau 110 s: cart ổn định quanh mean `+0.0507 m`, cho thấy còn equilibrium bias so với tare.

Đánh giá real cuối cùng của người vận hành: F330 tốt và ổn định hơn B, hồi về trung tâm tốt hơn,
nhưng vẫn rung quanh tare và chưa trở về tare đủ nhanh/chính xác sau tác động.

## 8. Điều phải mang sang V4

Những phần đã được real-test và nên giữ làm baseline:

- Direct PWM action contract và 50/500 Hz timing.
- Encoder-derived observation/velocity estimator.
- Mass-conditioned actuator model và combined DR.
- Discrete command-delay support.
- F330 làm real incumbent/fallback.

Những phần không nên hiểu nhầm là F đã học:

- F chưa học swing-up từ pole hướng xuống.
- F chưa chịu external pole/cart push giữa episode.
- F chưa học nhiều recovery cycle trong một episode.
- F reward không tách riêng calm PWM economy và high-authority recovery theo phase.
- F không có explicit time-to-upright/time-to-tare objective.
- F dùng scalar wrapped pole angle; V4 swing-up cần xem lại observation topology quanh `+/-pi`.

Vì vậy V4 không nên được mô tả đơn giản là “fine-tune F thêm”. Nếu đổi sang swing-up, repeated
disturbance và phase-conditioned objective, đó là một task/training contract mới. F330 nên giữ
nguyên để làm baseline real và safety fallback.

## 9. Evidence index

- B saved config: `logs/rsl_rl/cartpole_sim2real_v3/2026-07-16_03-07-49_v3_pid_envelope_b_8k_seed42_20260716/params/`.
- F saved config: `logs/rsl_rl/cartpole_sim2real_v3/2026-07-16_13-35-43_v3_real_recovery_f_7k_seed47_20260716/params/`.
- Reward registry: `configs/v3_reward_pid_envelope_candidates.json`.
- B sim eval: `runs/v3_reward_pid_envelope_eval/B/` và `runs/v3_real_recovery_eval/B/`.
- F sim eval: `runs/v3_real_recovery_eval/F/`.
- B PID replay: `runs/v3_reward_pid_envelope_replay/`.
- F PID replay: `runs/v3_real_recovery_pid_replay/`.
- B real summary: `runs/real/pi_pull/v3_model180_pid_envelope_b_pwm910_20260716_README.md`.
- F real raw log: `runs/real/pi_pull/v3_F_model330_recovery_pwm910_20260716_143631.jsonl`.
- B artifact: `artifacts/v3_reward_pid_envelope/B_model180/`.
- F artifact: `artifacts/v3_real_recovery/F_model330/`.
