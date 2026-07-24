# Cartpole V3: Digital Twin hướng điều khiển cho chuyển giao policy direct-PWM từ mô phỏng ra phần cứng

> Trạng thái tài liệu: research record nội bộ, chuẩn bị cho bài viết web và bản phát hành GitHub.  
> Ngày audit: 2026-07-24.  
> Phạm vi: `Isaac-Cartpole-Sim2Real-v3`, không thay thế tài liệu V0/V2.  
> Ngôn ngữ: diễn giải tiếng Việt; thuật ngữ, biến và công thức kỹ thuật giữ theo tiếng Anh.

## Tóm tắt

V3 nghiên cứu một quy trình chuyển giao policy cân bằng cartpole từ Isaac Lab sang phần
cứng thật bằng **direct signed PWM**, thay vì dùng policy xuất target velocity rồi giao
việc điều khiển vận tốc cho ESP32. Đóng góp trung tâm không phải là một biến thể PPO mới,
cũng không phải một bản sao vật lý tuyệt đối của cartpole. Đóng góp là một
**measurement-driven, control-oriented digital twin**: chỉ những cơ chế ảnh hưởng trực
tiếp đến vòng điều khiển kín mới được đo, mô hình hóa, khóa bằng contract và kiểm tra bằng
replay.

Pipeline đồng bộ bốn lớp:

1. encoder estimator và convention giống nhau ở mô phỏng và firmware;
2. action lifecycle 50 Hz/500 Hz cùng integer PWM, command delay và safety override;
3. mass-conditioned residual actuator model học sai số còn lại của transparent base model;
4. PPO được train bằng observation và action có thể triển khai nguyên dạng trên
   Raspberry Pi–ESP32.

V3 đã tạo được policy cân bằng thật trong các trial sơ bộ, nhưng chưa đủ bằng chứng để công
bố một sim-to-real success rate chính thức. Actuator artifact được dùng nhờ một
**engineering waiver**: nó cải thiện force/trajectory replay và pass các gate chính, nhưng
strict near-zero MAE xấu hơn base `0.001317 N`, nên manifest vẫn ghi
`accepted_for_ppo: false`. Moving mass `0.348 kg` cũng chỉ là nominal thô; support
`[0.325, 0.360] kg` là miền uncertainty được phê duyệt để train, không phải phân phối đã đo.

## 1. Research claim và giới hạn claim

### 1.1 Claim trung tâm

V3 kiểm tra giả thuyết:

> Một digital twin chỉ tập trung vào signal chain liên quan đến điều khiển—encoder
> quantization, causal velocity filter, discrete timing, applied PWM, rail safety và
> actuator dynamics từ log thật—có thể tạo policy direct-PWM chuyển giao sang cartpole
> thật với ít thay đổi runtime.

Ba research question:

- **RQ1 — Fidelity:** twin có tái hiện estimator, timing và actuator response trên log
  held-out không?
- **RQ2 — Transfer:** PPO direct-PWM có cân bằng an toàn trong nhiều real trial độc lập
  không?
- **RQ3 — Attribution:** delay, filters, residual actuator, domain randomization và reward
  ảnh hưởng thế nào khi được kiểm tra bằng controlled ablation?

### 1.2 Những gì không được claim

- Không claim V3 là exact/full-fidelity digital twin.
- Không claim PPO hoặc GAE có đóng góp thuật toán mới.
- Không claim actuator network “bù mọi sim-to-real gap”.
- Không claim `0.348 kg`, `3.15/3.09 N`, `±3.25 N` hay battery state là metrology chính xác.
- Không claim một video hoặc một trial sống lâu là real success rate.
- Không đổi strict actuator fail thành pass sau khi đã xem sealed result.
- Không xem PID là target cần imitation; PID chỉ là behavioral reference.

## 2. Evidence authority và version record

Khi các session hoặc tài liệu cũ mâu thuẫn nhau, thứ tự ưu tiên là:

1. raw logs, manifests và artifacts có hash;
2. executable source và tests;
3. handoff/report có đường dẫn tới evidence;
4. conversation chỉ dùng để giải thích quyết định.

Một con số thiếu raw evidence hoặc analysis artifact phải ghi `provisional` hoặc
`unverified`; việc người dùng phê duyệt một khoảng train không biến nó thành measured
distribution.

### 2.1 Source of truth hiện tại

| Thành phần | Source |
|---|---|
| Environment/config | [`source/cartpole_sim2real_v3/cartpole_env_cfg.py`](../../source/cartpole_sim2real_v3/cartpole_env_cfg.py) |
| Action/timing/actuator | [`source/cartpole_sim2real_v3/actions.py`](../../source/cartpole_sim2real_v3/actions.py) |
| DR, reset, reward helpers | [`source/cartpole_sim2real_v3/mdp.py`](../../source/cartpole_sim2real_v3/mdp.py) |
| PWM math | [`source/cartpole_sim2real_v3/pwm.py`](../../source/cartpole_sim2real_v3/pwm.py) |
| Delay buffer | [`source/cartpole_sim2real_v3/command_delay.py`](../../source/cartpole_sim2real_v3/command_delay.py) |
| Asset config | [`source/cartpole_sim2real_v3/cartpole.py`](../../source/cartpole_sim2real_v3/cartpole.py) |
| Reward candidates | [`source/cartpole_sim2real_v3/reward_candidates.py`](../../source/cartpole_sim2real_v3/reward_candidates.py) |
| PPO config | [`source/cartpole_sim2real_v3/agents/rsl_rl_ppo_cfg.py`](../../source/cartpole_sim2real_v3/agents/rsl_rl_ppo_cfg.py) |
| ESP32 firmware | [`cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino`](../../cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino) |
| Pi runner | [`pi/real_pwm_policy_runner_v3.py`](../../pi/real_pwm_policy_runner_v3.py) |
| Actuator record | [`docs/cartpole-v3-actuator-network-to-ppo-handoff-20260724.md`](../cartpole-v3-actuator-network-to-ppo-handoff-20260724.md) |
| PPO B→F report | [`docs/v3_model_b_to_f_training_report_20260716.md`](../v3_model_b_to_f_training_report_20260716.md) |

Các handoff tạm trong `/tmp` không còn là evidence bền vững. Tài liệu này tái dựng lịch sử
từ source, raw logs, JSON reports và artifacts còn tồn tại, không giả vờ rằng mọi session
đã được bảo tồn.

### 2.2 API contract

Workspace dùng IsaacLab `2.3.2` và Isaac Sim `5.1`. Các API reference cục bộ đã đối chiếu:

- local audit reference `isaaclab_api_md/06-isaaclab.envs.md`:
  `ManagerBasedRLEnv`, `step`, `physics_dt`, `step_dt`, episode length;
- local audit reference `isaaclab_api_md/07-isaaclab.managers.md`:
  `ActionTerm`, `EventManager`, `RewardManager`, `TerminationManager`;
- local audit reference `isaaclab_api_md/22-isaaclab_rl.md`:
  RSL-RL runner, actor-critic và PPO configs.

Các local API mirrors không được redistribue trong repository này. Người tái tạo
phải đối chiếu API documentation đi kèm đúng bản IsaacLab 2.3.2.

IsaacLab quy định `process_actions()` chạy một lần mỗi environment step, còn
`apply_actions()` chạy trước mỗi simulation step. Với V3, điều này tương ứng:

- `process_actions()` ở `50 Hz`;
- `apply_actions()` ở `500 Hz`.

Đây là cơ sở API cho việc đặt integer hold, delay, estimator và actuator history trong
`PwmActionTerm`. Nếu tính velocity filter trong observation callback, nó chỉ được cập nhật
ở `50 Hz` và không còn giống ESP32.

### 2.3 Trạng thái test tại audit

Audit đã chạy bằng IsaacLab Python environment:

```bash
TERM=xterm ./isaaclab.sh -p -m pytest -q \
  tests/test_cartpole_sim2real_v3_independence.py \
  tests/test_cartpole_sim2real_v3_pwm.py \
  tests/test_v3_action_term_command_delay_integration.py \
  tests/test_v3_command_delay_buffer_contract.py \
  tests/test_v3_observation_estimator.py \
  tests/test_v3_observation_relay.py \
  tests/test_v3_firmware_concurrency_contract.py \
  tests/test_v3_filter_contract.py \
  tests/test_v3_combined_dr.py \
  tests/test_v3_actuator_dataset_contract.py \
  tests/test_v3_actuator_replay_contract.py \
  tests/test_v3_actuator_final_gates.py \
  tests/test_v3_mass_conditioned_training.py \
  tests/test_v3_reward_pid_envelope.py
```

Kết quả: `115 passed` ngày 2026-07-24. Test
`tests/test_v3_policy_serial_reader.py` không được tính trong con số trên vì laptop
IsaacLab environment thiếu `pyserial`; đó là dependency gap của audit, không phải một test
pass hoặc functional fail.

### 2.4 Publication version blocker

Workspace hiện không có Git repository usable, `gh` CLI không có, và GitHub connector chưa
được cài/kết nối. Trước public release phải tạo một immutable release snapshot bằng Git
commit/tag hoặc archive SHA-256. Không được ghi “reproducible release” chỉ dựa vào working
directory hiện tại.

## 3. Hardware, coordinate và deployment contract

### 3.1 Coordinate

- `cart_pos_m > 0`: cart đi sang phải.
- `pole_angle_rad = 0`: pole upright.
- Logical signed PWM dương: yêu cầu cart đi sang phải.
- Firmware có `MOTOR_SIGN=-1` để map logical sign sang BTS7960 wiring.
- Cart encoder: `60000 count/m`.
- Pole encoder: `1600 count/revolution`.
- Sim–firmware boundary dùng `pole_sign=-1`; policy chỉ nhìn canonical angle.

### 3.2 PWM

Mỗi physical PWM channel của ESP32 là unsigned `10-bit`, tức `0..1023`. Policy không điều
khiển hai kênh độc lập; nó xuất một scalar:

\[
a_t\in[-1,1],\qquad
\mathrm{PWM}_{requested,t}=\operatorname{round}(910a_t).
\]

Sau clamp, contract là signed integer `[-910,+910]`. Giá trị `910` là safe operating
maximum đối xứng, không phải vì ESP32 chỉ có 910 mức. Quan sát thứ năm vẫn chia cho
hardware maximum:

\[
o_t^{(5)} = \frac{\mathrm{PWM}_{applied,t-1}}{1023}.
\]

Điều này giữ đúng ý nghĩa điện của duty 10-bit và cho policy biết command thật sự đã được
áp, kể cả khi safety override làm requested và applied khác nhau.

### 3.3 Timing

| Layer | Rate | Period |
|---|---:|---:|
| Encoder/control/RAW/actuator simulation | `500 Hz` | `2 ms` |
| Policy inference/environment step | `50 Hz` | `20 ms` |
| Zero-order hold | `10` physics ticks | `20 ms` |
| Episode default | `15 s` | `750` policy steps |

Firmware hiện tại là `cartpole_direct_pwm_v3_v7_priority_serial`, schema `2`, baud
`1,000,000`. Serial I/O/logging chạy core 0, control loop chạy core 1; RAW output được
throttle để không làm đói control loop.

### 3.4 Safety layers

| Layer | Bound/action |
|---|---|
| Sim/firmware outward guard | block PWM đẩy ra ngoài ở `|x| >= 0.20 m` |
| Firmware hard rail | latch fault ở `|x| >= 0.22 m` |
| Sim termination | `|x| >= 0.22 m`, `|theta| >= 36 deg` |
| Firmware hard pole disable | `|theta| >= 36 deg` |
| Firmware command timeout | `120 ms` |
| Pi deployment defaults | có thể chặt hơn: `|x| <= 0.18 m`, kill `30 deg` |

Các layer này phải được báo riêng. Một safety intervention không phải policy recovery.
Log real phải lưu cả requested PWM và applied PWM.

## 4. End-to-end control signal chain

```mermaid
flowchart LR
    E["Isaac joint state"] --> Q["Encoder quantization 500 Hz"]
    R["Real encoder counts 500 Hz"] --> F["Causal velocity filters"]
    Q --> F
    F --> O["Policy observation 50 Hz"]
    O --> P["Feed-forward PPO"]
    P --> I["round(action × 910)"]
    I --> D["Discrete delay 1/2 ticks"]
    D --> S["Rail/watchdog safety"]
    S --> A["applied PWM"]
    A --> B["Transparent base force"]
    A --> N["Mass-conditioned residual"]
    B --> C["Final force clamp ±3.25 N"]
    N --> C
    C --> E
```

Ở real, nhánh `applied PWM -> motor/rail -> encoder` thay cho PhysX. Policy trên Pi và
firmware không chạy actuator network; residual network chỉ giúp simulator tái hiện phần
cứng trong lúc train/eval.

## 5. MDP/POMDP và PPO vừa đủ cho V3

### 5.1 Vì sao đây là POMDP thực dụng

Trạng thái vật lý đầy đủ còn chứa motor current, battery voltage, nhiệt độ, belt state,
static-friction state và các lịch sử không quan sát. Policy chỉ nhận năm số:

\[
o_t=[x_t,\theta_t,\dot{x}_{f,t},\dot{\theta}_{f,t},
\mathrm{PWM}_{applied,t-1}/1023].
\]

Vì vậy bài toán triển khai là partially observable. V3 dùng feed-forward MLP, không GRU,
vì last applied PWM đã cung cấp một memory cue trực tiếp và actuator network trong sim có
history riêng. Điều này không chứng minh GRU vô ích; nó chỉ là lựa chọn kiến trúc V3 cần
được ablate nếu muốn claim về memory.

### 5.2 Action

Policy action là direct electrical command, không phải target velocity hay force:

\[
a_t\rightarrow \mathrm{PWM}_{requested}\rightarrow
\mathrm{PWM}_{applied}\rightarrow F_{sim}.
\]

Policy không nhìn moving mass; mass là latent domain variable. Actuator network được cấp
moving mass nội bộ vì nó là một phần mô hình simulator, không phải deployable observation.

### 5.3 PPO/GAE

V3 dùng PPO clipped objective:

\[
L^{clip}(\theta)=\mathbb{E}_t\left[
\min(r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t)
\right],
\]

với Generalized Advantage Estimation:

\[
\hat A_t=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l},
\qquad
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
\]

Current runner:

| Parameter | Value |
|---|---:|
| Actor/critic MLP | `5 -> 32 -> 32 -> 1`, ELU |
| Recurrent | `false` |
| Observation normalization | `false` |
| Steps/env/update | `16` |
| Learning epochs/update | `5` |
| Mini-batches | `4` |
| Learning rate | `1e-3`, adaptive |
| `gamma` | `0.99` |
| `lambda` | `0.95` |
| PPO clip | `0.2` |
| Entropy coefficient | `0.005` |
| Desired KL | `0.01` |
| Max grad norm | `1.0` |

Số environment lớn làm tăng batch size và throughput; nó không tự động làm policy tốt hơn
hoặc hội tụ theo wall-clock nhanh hơn. So sánh 4096/10000/40000 env chỉ có ý nghĩa khi giữ
update budget, samples, hardware utilization và evaluator thống nhất.

### 5.4 Reward

Reward cơ sở kết hợp survival, upright, cart centering và boundary penalties. Sau thất bại
bang-bang của model290, các candidate thêm:

- absolute PWM penalty;
- PWM delta penalty;
- reversal penalty;
- calm-state excess PWM penalty;
- cart/pole velocity regulation;
- rail barrier và outward velocity penalty;
- một số candidate thử tare-return terms.

Candidate B ưu tiên giảm bang-bang nhưng vẫn giữ robustness. Candidate F/L dùng cùng reward
weights mạnh hơn:

| Term | F/L weight |
|---|---:|
| PWM magnitude | `-0.055` |
| PWM delta | `-0.10` |
| reversal | `-0.14` |
| calm excess PWM | `-0.30` |
| pole velocity | `-0.01` |
| cart velocity | `-0.12` |
| tare deadband | `-0.60` |
| real rail barrier | `-4.0` |
| outward velocity | `-2.0` |

Calm gate là `|theta|<=5 deg`, `|theta_dot|<=0.8 rad/s`, `|x|<=0.10 m`,
`|x_dot|<=0.15 m/s`; chỉ PWM vượt 500 mới nhận calm excess penalty.

IsaacLab `RewardManager` nhân weighted term với environment step `dt`. Vì vậy thay decimation
hoặc control rate mà không audit lại reward sẽ đổi semantics.

## 6. Measurement protocol chung

Mỗi quantity được đưa vào digital twin phải có:

1. mục đích điều khiển;
2. hardware/firmware/source condition;
3. waveform, rate và safety procedure;
4. raw fields;
5. estimator/equation;
6. repeats, robust statistic và reject criteria;
7. uncertainty/limitation;
8. mapping vào code;
9. replay hoặc integration test.

### 6.1 RAW schema

Firmware ghi ở `500 Hz`:

```text
run_id,sample_us,sequence_id,rx_us,write_us,
pwm_command,pwm_applied,driver_pwm,
cart_count,cart_pos_m,cart_vel_m_s,
pole_count,pole_angle_rad,pole_vel_rad_s,
enabled,soft_override,hard_fault,loop_count,dropped_samples
```

Actuator identification luôn dùng `pwm_applied`; `pwm_command` dùng audit command path,
`driver_pwm` dùng audit wiring sign. Reject run có dropped sample, hard fault, unexpected
soft override, metadata mismatch hoặc guard-truncated motion.

### 6.2 Operating condition

- Cart bắt đầu gần center.
- Pole gắn đầy đủ và treo xuống tự do trong actuator campaign.
- Recenter giữa run; sau chạm tay chờ pole ổn định khoảng `3 s`.
- Có physical emergency stop.
- Battery/supply condition phải được ghi.
- Campaign cũ không có Vbat đáng tin cậy chỉ được gọi preliminary.
- Final publication campaign nên đo voltage ít nhất trước và sau session.

## 7. Encoder estimator và low-pass identification

### 7.1 Tại sao phải quantize trong sim

Sim có continuous joint state nhưng ESP32 chỉ thấy encoder count. V3 tạo synthetic count:

\[
c_x=\operatorname{round}(60000x),\qquad
c_\theta=\operatorname{round}\left(
\frac{\theta}{2\pi/1600}\right).
\]

Sau đó velocity được đạo hàm từ count ở `500 Hz`, không lấy trực tiếp clean joint velocity.
Nhờ vậy policy train với cùng quantization, differentiation noise và causal latency như
firmware.

### 7.2 Filter

\[
\alpha_t=\frac{\Delta t_t}{\tau+\Delta t_t},\qquad
v_{f,t}=v_{f,t-1}+\alpha_t(v_{raw,t}-v_{f,t-1}).
\]

Selected contract:

- cart `tau = 0.001 s`;
- pole `tau = 0.004 s`.

Evidence:
[`artifacts/v3_lowpass/filter_contract.json`](../../artifacts/v3_lowpass/filter_contract.json).

Cart selection dùng 24 motion run; pole dùng 3 passive-motion run và 1 stationary capture.
Offline centered polynomial/Savitzky–Golay derivative là reference để chọn filter, không
được dùng lúc deploy vì dùng future samples.

Kết quả selected:

| Signal | RMSE | Policy-50Hz MAE | estimated lag |
|---|---:|---:|---:|
| Cart velocity | `0.006263 m/s` | `0.002318 m/s` | `2 ms` |
| Pole velocity | `0.208077 rad/s` | `0.135849 rad/s` | `6 ms` |

Lưu ý provenance: một số analyzer chọn “smallest acceptable tau”, trong khi final contract
chọn minimum-error engineering point (`1 ms` cart, `4 ms` pole). Bài viết phải gọi đây là
selected filter contract, không nói analyzer tự động chứng minh duy nhất một optimum.

### 7.3 Estimator replay

True Isaac live estimator replay với fixed scheduled `2 ms` samples:

- run `20260712_114550`: `174650` mẫu 500 Hz, `17465` mẫu policy, không gap;
- run `20260712_115400`: `31448` mẫu 500 Hz, `3144` mẫu policy, không gap.

50 Hz errors gần numerical precision: cart position khoảng `9e-9 m`, pole angle
`2e-7 rad`, cart velocity `4e-9 m/s`, pole velocity khoảng `1.4e-5 rad/s`.

Một replay trước đó dùng host real-dt thay vì firmware scheduled dt tạo pole-velocity MAE
`0.187 rad/s`. Đây là decision trail quan trọng: parity contract là loop scheduled `2 ms`,
không phải USB arrival jitter.

## 8. Command-delay measurement và mapping

### 8.1 Definition

\[
d_{command}=t_{\text{ESP first PWM write}}-
t_{\text{Pi immediately before serial write}}.
\]

Motion onset không thuộc command delay; nó thuộc actuator response. Measurement tách
communication arrival và next 500 Hz control write.

### 8.2 Campaign

- selection:
  [`logs/v3_command_delay_usb_final/v6_usb_selection_20260713_001244`](../../logs/v3_command_delay_usb_final/v6_usb_selection_20260713_001244);
- held-out:
  [`logs/v3_command_delay_usb_final/v6_usb_heldout_20260713_001253`](../../logs/v3_command_delay_usb_final/v6_usb_heldout_20260713_001253).

Mỗi campaign có `120/120` valid transition. Tổng hợp `240`:

- median khoảng `3.362 ms`;
- MAD khoảng `0.545 ms`;
- p10/p90 khoảng `2.557/4.141 ms`;
- extrema `2.111..4.473 ms`;
- one-way clock-alignment uncertainty khoảng `1.43 ms`.

USB clock alignment không phân biệt chính xác 1 tick và 2 ticks. True
`PwmActionTerm` replay trên held-out cho:

| Fixed candidate | Median abs timing error | p90 | within one 2-ms tick |
|---|---:|---:|---:|
| `2 ms` | `1.396 ms` | `2.232 ms` | `78.125%` |
| `4 ms` | `0.599 ms` | `1.328 ms` | `100%` |

Vì vậy nominal được chọn là **provisional `4 ms = 2 ticks`**, không phải exact metrology.

### 8.3 Domain randomization

Delay randomization chỉ có một degree of freedom:

\[
d_{steps}\in\{1,2\},
\quad P(1)=75/240=0.3125,
\quad P(2)=165/240=0.6875.
\]

Sample một lần mỗi environment/episode. Không randomize:

- `physics_dt_s`;
- 500 Hz control hoặc 50 Hz policy rate;
- `input_pwm_field=pwm_applied`;
- communication và control delay riêng lẻ;
- per-step jitter.

Extrema USB không được biến thành continuous uniform range.

## 9. Static breakaway, base force và force clamp

### 9.1 Static breakaway

Các giá trị `+198/-170` được đo bằng pulse `1 s`, gần center, battery yếu/không định lượng,
với điều kiện cart vượt `0.02 m/s` liên tục `0.5 s`, lặp ba lần và lấy median.

Chúng có nghĩa:

\[
|\mathrm{PWM}|<D \Rightarrow
\text{chưa thắng static friction theo tiêu chí thử},
\]

không có nghĩa motor tạo đúng `0 N`. Vì vậy base model hard-zero dưới threshold chỉ là
transparent approximation; residual được phép học nonzero force từ log ở vùng này.

### 9.2 Base model

Current transparent base:

- `deadzone_right = 198`;
- `deadzone_left = 170`;
- `base_force_right_n = 3.15`;
- `base_force_left_n = 3.09`;
- velocity damping `5.0 N·s/m`.

Khái niệm:

\[
u_+=\frac{\mathrm{PWM}-198}{910-198},\qquad
u_-=\frac{|\mathrm{PWM}|-170}{910-170},
\]

sau threshold clamp về `[0,1]`, rồi:

\[
F_{base}=
\begin{cases}
3.15u_+-5\dot x,& \mathrm{PWM}>0\\
-3.09u_--5\dot x,& \mathrm{PWM}<0\\
-5\dot x,& \mathrm{PWM}=0.
\end{cases}
\]

Source runtime chính xác nằm trong `actions.py`/`base_model.json`; công thức trên mô tả
semantics.

### 9.3 Provenance limitation

Raw base-force pulse logs còn tồn tại, nhưng audit chưa tìm thấy analysis artifact bền vững
đủ để tái tạo hoàn toàn phép chọn `3.15/3.09 N` và clamp `±3.25 N`. Các số này hiện là
user-approved provisional engineering values. Trước publication cần:

1. đóng băng raw run list;
2. lưu script/config mass/filter/window;
3. xuất per-run robust impulse estimate;
4. báo median/MAD/upper quantile;
5. hash report.

Không được quay lại dùng các số cũ `2.753835/3.492472 N` từ weak-battery/V0-style campaign
như V3 canonical.

### 9.4 Final force clamp

\[
F_{sim}=\operatorname{clip}
(F_{base}+F_{residual},-3.25,+3.25).
\]

Đây là clamp của effective/net joint effort đưa vào cart joint, không phải motor
electromagnetic force trước mọi resistance. Clamp không nên được randomize nếu chưa có
campaign nguồn/nhiệt cùng contract.

## 10. Residual actuator network: từ real log tới true Isaac replay

Phần này là quy trình chi tiết để tạo lại actuator artifact đã dùng cho PPO.

### 10.1 Mục đích

Residual học phần sai số sau base model: hysteresis/history, reversal, coast, sub-breakaway
response, position/velocity dependence và left/right asymmetry. Network không điều khiển
motor thật và không thay policy.

\[
F_{res,target}=F_{label}-F_{base},\qquad
F_{final}=\operatorname{clip}(F_{base}+F_{res},-3.25,3.25).
\]

### 10.2 Commissioning

PWM-zero dry run kiểm tra firmware, schema, 500 Hz log và teardown:

```bash
python3 scripts/v3/collect_direct_pwm.py \
  --port /dev/serial/by-id/ESP32_DEVICE \
  --kind policy50 \
  --run-id 40000 \
  --output logs/v3_actuator_real/commission_zero.log \
  --dry-run-zero-only
```

Commissioning không được dùng làm motion training data.

### 10.3 Deadzone fixed sweep

Canonical private-archive source:
`logs/v3_actuator_real/deadzone_fixed_sweep_20260714`. Raw campaign không nằm
trong Git repository; xem `DATA.md`.

Mỗi block: PWM 0 trong `200 ms`, PWM test `500 ms`, PWM 0 trong `500 ms`. Sweep:

| Region | Right | Left magnitude | Step |
|---|---:|---:|---:|
| Very low | `1..118` | `1..101` | `8` |
| Middle | `119..177` | `102..149` | `5` |
| Near threshold | `178..197` | `150..169` | `2` |
| Just above | `198..220` | `170..192` | `2` |

Campaign có 100 run `28001..28100`. Không gán force label bằng 0 dưới threshold.

### 10.4 Balanced random

Canonical private-archive source:
`logs/v3_actuator_real/run2_balanced_20260713`. Raw campaign không nằm trong
Git repository; xem `DATA.md`.

Mục tiêu là phủ continuous PWM ranges, cả hai hướng và nhiều pulse durations:

| Bag | Blocks | Target duration | Pulse choices |
|---|---:|---:|---|
| Low | `5` | `4000 ms` | `20/40/60/100 ms` |
| Medium | `5` | `4000 ms` | `20/40/60 ms` |
| High | `3` | `4000 ms` | `20/40 ms` |
| Very high | `4` | `2000 ms` | `20 ms` |

Có 17 run `12001..12017`; whole-run heldout selection ban đầu là
`12003,12008,12012,12016`.

### 10.5 Reversal

Nguồn gồm main reversal, guarded matrix và short high-high patch. Ranges:

| Level | Right | Left magnitude |
|---|---:|---:|
| Sub-breakaway | `170..197` | `150..169` |
| Low | `198..360` | `170..340` |
| Medium | `361..600` | `341..590` |
| High | `601..910` | `591..910` |

Mẫu từ `20 ms` trước tới `80 ms` sau sign reversal được weight `3.0`. Run stationary,
guard-truncated hoặc thiếu transition coverage bị loại; patch được đo mới thay vì sửa log.

### 10.6 Coast

Controlled levels gồm `220/-200` tới `910/-910`; drive duration giảm từ `400 ms` ở low
xuống `50 ms` ở extreme. Expanded coast random low/medium/high, sau drive trả PWM về 0 và
quan sát tối đa `1200 ms`; settled khi `|v|<0.01 m/s` liên tục `100 ms` sau ít nhất
`600 ms`.

### 10.7 Policy50

Mỗi slot dài đúng `20 ms`, gồm zero, sub-breakaway, low/medium/high, hold-sign, reversal
và return-to-zero. Đây là regime gần với command distribution của policy hơn isolated
pulses.

### 10.8 Whole-run split và QC

Không chia sample ngẫu nhiên giữa train/validation vì adjacent samples của một trajectory
gần như trùng nhau. Split theo whole run, stratified theo regime.

Canonical kinematic artifact:
[`artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714`](../../artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714).

| Split | Samples | Runs | PWM | max `|x|` | max `|v|` |
|---|---:|---:|---:|---:|---:|
| Selection | `315246` | `211` | `-910..910` | `0.096 m` | `0.63035 m/s` |
| Diagnostic heldout | `43153` | `47` | `-910..910` | `0.05677 m` | `0.64769 m/s` |

Median timestep là `2000 us`. Rebuild:

```bash
python3 scripts/v3/prepare_actuator_kinematic_dataset.py \
  --manifest artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/source_manifest.json \
  --output-dir artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714 \
  --seed 20260714
```

### 10.9 Force label

Pole được để tự do, nên nhãn không thể chỉ là `moving_mass * cart_acceleration`. Dùng đạo
hàm horizontal generalized momentum:

\[
F_{label}=m_{moving}\ddot x+
m_p l_c\left(\ddot\theta\cos\theta-\dot\theta^2\sin\theta\right).
\]

Pipeline:

1. unwrap pole encoder count;
2. Savitzky–Golay window `21`, order `3`;
3. lấy `x_ddot`, `theta_dot`, `theta_ddot`;
4. tính force label;
5. tính locked base force;
6. tạo residual target.

Rebuild nominal force dataset:

```bash
python3 scripts/v3/prepare_actuator_force_dataset.py \
  --kinematic-dataset artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/kinematic_dataset.npz \
  --kinematic-manifest artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/source_manifest.json \
  --mass-contract artifacts/v3_actuator_mass_contract_20260715_conditioned_0325_0360/moving_mass_contract.json \
  --output-dir artifacts/v3_actuator_force_encoder_feature_nominal_0348/window_21_kv5 \
  --moving-mass-kg 0.348 \
  --filter-window 21 \
  --filter-order 3 \
  --velocity-gain-n-s-m 5.0
```

### 10.10 Network features và architecture

Network có 18 inputs:

- 8 effective-duty history tại lag `{0,1,2,4,8,16,24,32}` ticks;
- 8 causal cart-velocity history cùng lag;
- current encoder cart position;
- normalized moving mass.

Ở 500 Hz, lag 32 nhìn lại `64 ms`.

\[
z_m=\frac{m_{moving}-0.3425}{0.0175}.
\]

Architecture:

```text
18 -> 64 SiLU -> 64 SiLU -> 1 -> tanh -> residual × 1.8 N
```

Mỗi epoch gán một continuous mass cố định cho whole run trong 5 balanced bins. Label đổi:

\[
F_{target}(m)=F_{target}(0.348)+(m-0.348)\ddot x.
\]

Điều này couple force-label scale với moving-mass uncertainty; không phải network đã nhìn
thấy nhiều hardware có mass khác nhau.

### 10.11 Training

```bash
./isaaclab.sh -p scripts/v3/train_actuator_residual.py \
  --dataset artifacts/v3_actuator_force_encoder_feature_nominal_0348/window_21_kv5/actuator_dataset.npz \
  --base-model artifacts/v3_actuator_force_encoder_feature_nominal_0348/window_21_kv5/base_model.json \
  --output-dir artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801 \
  --epochs-force 3000 \
  --early-stop-patience 200 \
  --batch-size 1024 \
  --learning-rate 0.001 \
  --residual-limit-n 1.8 \
  --reversal-transition-weight 3.0 \
  --high-to-low-transition-weight 1.0 \
  --network-output-mode residual_correction \
  --seed 20260801 \
  --mass-conditioned \
  --moving-mass-min-kg 0.325 \
  --moving-mass-nominal-kg 0.348 \
  --moving-mass-max-kg 0.360 \
  --moving-mass-bins 5 \
  --moving-mass-contract artifacts/v3_actuator_mass_contract_20260715_conditioned_0325_0360/moving_mass_contract.json
```

Selected seed `20260801`: best epoch `194`, early-stopped epoch `394`. Validation:

- base MAE `0.526564 N`;
- candidate MAE `0.363567 N`;
- improvement `0.162996 N`;
- residual saturation `2.020%`;
- final clamp `2.408%`.

Seed selection trên diagnostic heldout không phải sealed promotion.

### 10.12 Sealed true Isaac replay

Fresh sealed campaign có 10 runs, 2 runs cho mỗi regime:

| Regime | Run IDs |
|---|---|
| Deadzone | `41001, 41002` |
| Random | `42001, 42002` |
| Reversal | `43001, 43002` |
| Coast | `44001, 44002` |
| Policy50 | `45001, 45002` |

Tổng `11312` samples; không hard fault, dropped sample, override hoặc PWM mismatch.
Replay inject trực tiếp real `pwm_applied` ở từng 500 Hz tick. Nó bypass policy quantization,
delay và second safety override vì các cơ chế này đã nằm trong recorded applied trace.

```bash
./isaaclab.sh -p scripts/v3/replay_actuator_in_isaac.py \
  --mode base_only \
  --replay-input-contract applied_pwm_500hz \
  --artifact-dir artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801 \
  --output-dir runs/v3_actuator_sealed_heldout_20260715/base_m0348 \
  --headless

./isaaclab.sh -p scripts/v3/replay_actuator_in_isaac.py \
  --mode base_plus_network \
  --replay-input-contract applied_pwm_500hz \
  --artifact-dir artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801 \
  --output-dir runs/v3_actuator_sealed_heldout_20260715/candidate_m0348 \
  --headless
```

Final evidence:
[`runs/v3_actuator_sealed_heldout_20260715/final_gate_m0348.json`](../../runs/v3_actuator_sealed_heldout_20260715/final_gate_m0348.json).

| Metric | Base | Candidate |
|---|---:|---:|
| Force MAE | `0.495804 N` | `0.400484 N` |
| Cart position MAE | `0.006403 m` | `0.005530 m` |
| Cart velocity MAE | `0.034130 m/s` | `0.024835 m/s` |
| Pole angle MAE | `0.057501 rad` | `0.058239 rad` |
| Pole velocity MAE | `0.438514 rad/s` | `0.435891 rad/s` |

Reversal mean/max error `4.626/7.183 ms`, dưới `20 ms`. Residual/final-clamp saturation
`2.967%/2.046%`, dưới `5%`. PWM match `100%`.

Strict near-zero fail:

- real abs-force p90 `0.324858 N`;
- candidate abs-force p90 `0.051970 N`, không có phantom-force excess;
- base MAE `0.139119 N`;
- candidate MAE `0.140436 N`;
- regression `0.001317 N`, khoảng `0.95%`.

Do rule yêu cầu “không xấu hơn dù bất kỳ lượng nào”, strict gate fail. V3 tiếp tục PPO bằng
engineering waiver; không đổi threshold post hoc. Một formal promotion mới cần candidate,
predeclared gate và sealed campaign mới.

## 11. Domain randomization

Moving mass là ưu tiên số một vì locked-pole moving mass chưa được đo chính xác. Current
support `[0.325,0.360] kg` là user-approved provisional bound và được sample continuous
uniform một lần mỗi episode. Nominal `0.348 kg` chỉ dùng sentinel/evaluation.

Combined DR hiện tại:

| Parameter | Range/design | Evidence status |
|---|---|---|
| Moving mass | `[0.325,0.360] kg` | approved provisional, highest priority |
| Pole mass | `[0.146,0.160] kg` | small engineering range |
| Pole COM length | `[0.160,0.170] m` | small engineering range |
| Pole tip length | `[0.365,0.383] m` | geometry uncertainty |
| COM x | `[-0.001,0.001] m` | small engineering range |
| COM y | `[-0.002,0.002] m` | small engineering range |
| Ixx/Iyy | nominal × shared `[0.9,1.1]` plus length-squared scaling | coupled shape approximation |
| Izz | `[2e-6,6e-6] kg m²` | small transverse uncertainty |
| Pole damping | `[2.1285e-6,2.2715e-6]` | narrow prior |
| Pole friction | `[4.75e-7,5.25e-7]` | narrow prior |
| Pole armature | `[0.001845,0.002755]` | engineering prior |
| Command delay | `{1,2}` ticks, weights `.3125/.6875` | measured but provisional USB support |

Runtime đặt:

\[
m_{cartbody}=m_{moving}-m_{pole},
\]

và truyền chính `m_moving` đó vào actuator feature. Nếu artifact không mass-conditioned,
combined DR phải fail thay vì silently decouple physics và force model.

### 11.1 Physical-validity limitation

Mass, COM và inertia nên được sample như một pole family hợp lệ. Current implementation dùng
shared inertia scale và length-squared effect để giảm tổ hợp phi vật lý, nhưng tip length
không thay collider geometry per replicated environment. Vì vậy tip-length DR hiện chủ yếu
được biểu diễn qua inertia, không phải full geometric randomization.

### 11.2 Những gì chưa randomize

- battery voltage;
- motor temperature;
- motor force scale;
- deadzone-conditioned network;
- force clamp;
- physics/control/policy rates.

Không thêm các biến này cho “robust hơn” nếu chưa có hardware campaign định nghĩa support.

## 12. PPO training lineage và reward experiments

### 12.1 Model290 failure: vì sao reward phải đổi

Fresh real rerun của model290 dừng vì cart limit sau khoảng `3.56 s`, trong khi pole vẫn gần
upright. Upright-gated metrics:

| Metric | PID reference | Model290 |
|---|---:|---:|
| PWM abs p50 | `185` | `880.5` |
| PWM abs p95 | `402.6` | `910` |
| PWM saturation `>=900` | `0.012%` | `47.70%` |
| Cart velocity p95 | `0.0758 m/s` | `0.4831 m/s` |
| Pole velocity p95 | `0.6541 rad/s` | `2.0477 rad/s` |

Timing log ổn định; fail signature là bang-bang action distribution và cart drift, không có
bằng chứng rằng serial delay là nguyên nhân chính.

### 12.2 B_model180

- fresh from iteration 0;
- seed `42`;
- `8000` env;
- reward candidate B;
- selected checkpoint `model_180.pt`;
- combined DR và actuator waiver.

Sim evaluation `8000` env, 15 s:

- broad success `99.725%`;
- hard success `91.05%`.

Common-seed 44 confirmation đạt broad `99.888%`, hard `94.6%`, nhưng real artifact vẫn là
seed42/model180.

Real preliminary trials:

- `60.0 s`, duration complete;
- `86.6 s`, manual stop;
- không cart-out/pole-out.

Ở harsher trial, 0–5 s saturation là `5.60%`, cart max `0.1906 m`; sau 15 s saturation về
`0%`, PWM p50/p95 khoảng `197/554`.

### 12.3 F_model330

- fine-tune từ B model180, không phải fresh reward comparison;
- seed `47`;
- `7000` env;
- reward F;
- recovery reset distribution;
- selected `model_330.pt`.

Final sim comparison khoảng:

- broad `99.743%`;
- hard `89.486%`;
- recovery `86.286%`.

Real preliminary run sống khoảng `152 s` tới manual stop, không safety fault. Sau 15 s PWM
p50/p95 khoảng `196/541`; policy recovery được hand disturbance nhưng equilibrium lệch
khoảng `+0.05 m`.

### 12.4 Fresh L versus fine-tuned F

L train fresh seed47, 10000 env, dùng cùng reward weights như F. 10000-env eval:

| Policy | Broad | Hard | Recovery | Rapid-reversal examples |
|---|---:|---:|---:|---:|
| F330 | `99.66%` | `89.27%` | `85.92%` | `.0569/.0520/.0498` |
| L180 | `99.74%` | `91.62%` | `88.45%` | `.1626/.1440/.1438` |
| B180 | `99.65%` | `90.96%` | `85.20%` | `.0977/.0868/.0836` |

L tăng hard/recovery success nhưng đảo action nhanh hơn nhiều. Vì F là fine-tune còn L
fresh, so sánh này không isolate causal effect của reward hoặc initialization.

### 12.5 Selection order

Policy selection phải lexicographic:

1. no unsafe failure và đạt success threshold;
2. cart/pole regulation;
3. PWM smoothness/saturation/reversal.

Không chọn policy rất mượt nhưng fail balance; cũng không chọn policy success cao hơn một ít
nếu hành vi bang-bang làm giảm safety margin.

### 12.6 Controlled ablation cần cho paper

Reward ablation chính phải train fresh từ đầu, giữ chung:

- seeds;
- environment count;
- update/sample budget;
- reset distribution;
- actuator artifact;
- DR;
- checkpoint selection evaluator.

Fine-tuning study phải là bảng riêng. Tương tự, ablation actuator/delay/filter phải thay đúng
một component và replay/eval trên cùng held-out traces/seeds.

## 13. Evaluation protocol

### 13.1 Simulator

Tối thiểu:

- broad randomized eval;
- hard-combo eval ở endpoints/correlated worst cases;
- hard reset: pole angle khoảng `±5..6 deg`, pole velocity khoảng `±0.22..0.25 rad/s`;
- nominal moving mass `0.348 kg`;
- moving-mass endpoints `0.325/0.360 kg`;
- nominal delay `2 ticks`;
- delay support `1/2 ticks`;
- report success và regulation/smoothness metrics.

Mỗi evaluation phải ghi env count, seed, duration, checkpoint hash và full config.

### 13.2 PID behavioral reference

Working PID log:
[`runs/real/pi_pull/pid_upright_v3tau_kd1040_20260715_211514_README.md`](../../runs/real/pi_pull/pid_upright_v3tau_kd1040_20260715_211514_README.md).

Trong upright gate `|theta|<=5 deg`:

- angle p95 `1.125 deg`;
- cart position p95 `0.0242 m`;
- cart velocity p95 `0.0758 m/s`;
- pole velocity p95 `0.6541 rad/s`;
- PWM p50/p95 `185/402.6`;
- saturation `0.012%`.

PID là envelope/reference cho behavior, không phải proof rằng PPO phải khớp samplewise hoặc
có cùng control law.

### 13.3 Real evaluation campaign

Một publication-grade campaign phải predeclare:

- policy/checkpoint/artifact hashes;
- firmware and Pi runner hashes;
- supply condition;
- number of trials và independent reset procedure;
- start distribution;
- duration;
- stop/failure definitions;
- safety layers;
- all requested/applied PWM fields;
- retained failed trials.

Report ít nhất:

- success rate và confidence interval;
- time-to-failure;
- cart/pole maxima và p95;
- startup `0–5 s`, transition `5–15 s`, settled `>15 s`;
- PWM p50/p95/max/saturation/zero ratio/sign flips;
- manual/watchdog/rail interventions;
- supply voltage pre/post.

Một manual stop sau trial dài không được tự động tính success nếu success duration chưa được
predeclare. Một operator intervention không được tính learned recovery.

## 14. Failures, waivers và limitations

| Item | Status | Ý nghĩa |
|---|---|---|
| Model290 real cart-out | retained failure | reward/action distribution quá aggressive |
| Filter early real-dt replay mismatch | retained decision trail | contract phải dùng scheduled 2 ms |
| Delay exact 1 vs 2 ticks | unresolved | nominal 2 ticks chỉ provisional |
| Actuator near-zero strict gate | fail + engineering waiver | artifact dùng exploratory PPO, không formal promotion |
| `0.348 kg` moving mass | rough nominal | không được trình bày như measured constant |
| `[0.325,0.360] kg` | approved provisional support | training design, không phải measured distribution |
| Base force/clamp provenance | incomplete | cần regenerable analysis artifact |
| Battery condition | incomplete | chưa có voltage-conditioned model |
| B/F/L comparison | useful engineering evidence | chưa đủ controlled causal ablation |
| Real B/F trials | preliminary | chưa phải repeated campaign success rate |
| V3 README moving-mass line | stale | README nói chưa approved range, code/current contract đã có provisional support |
| B/F report residual limit `0.95 N` | stale statement | loaded artifact thực tế override thành `1.8 N` |
| Pi serial-reader test | audit dependency gap | cần pyserial để re-run |
| Git/GitHub release identity | missing | chưa có immutable public snapshot |

## 15. Reproduction map

### 15.1 Train PPO

Các environment variables bắt buộc để dùng selected unpromoted actuator:

```bash
export CARTPOLE_V3_ACTUATOR_DIR="$PWD/artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801"
export CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1
export CARTPOLE_V3_ENABLE_COMBINED_DR=1
```

Runner entrypoint:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Cartpole-Sim2Real-v3 \
  --num_envs 10000 \
  --headless
```

Exact historical run overrides phải lấy từ từng run `params/agent.yaml`,
`params/env.yaml` và command log; command tối giản trên không đủ để tái tạo B/F/L.

### 15.2 Evaluate

Evaluator:

```bash
./isaaclab.sh -p scripts/eval_cartpole_v3.py --help
```

Public reproduction command phải pin task, checkpoint, env count, seed, duration, reset
mode, reward candidate, actuator directory và DR flags; không dùng defaults ngầm.

### 15.3 Deploy

Firmware source:
[`cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino`](../../cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino).

Pi runner:
[`pi/real_pwm_policy_runner_v3.py`](../../pi/real_pwm_policy_runner_v3.py).

Deployment contract:

- TorchScript policy;
- observation order đúng 5 fields;
- no recurrent hidden state;
- action scale/clamp `910`;
- policy `50 Hz`;
- firmware estimator/control `500 Hz`;
- last applied PWM divided by `1023`.

Trước real run phải verify artifact `contract.json` yêu cầu đúng firmware version hiện tại;
artifact model149 còn ghi firmware V6, trong khi current firmware là V7.

## 16. Publication gates

### Gate A — Immutable release

- Git repository hoặc release archive có SHA-256;
- commit/tag ghi trong paper;
- code/data/artifact license;
- no secrets/device-specific private data.

### Gate B — Measurement provenance

- filter contract and raw hashes;
- delay selection/heldout reports;
- reproducible base-force analysis;
- moving-mass measurement hoặc explicit uncertainty justification;
- supply voltage recorded.

### Gate C — Open-loop twin fidelity

- estimator parity;
- exact applied-PWM alignment;
- base versus residual replay;
- nominal and mass endpoints;
- fresh sealed campaign nếu actuator/gate đổi.

### Gate D — Controlled ablations

- base only vs residual;
- nominal delay vs randomized delay;
- raw/alternate filters vs selected filters nếu an toàn;
- no DR vs combined DR;
- reward candidates fresh/common seeds;
- report failures, not only winners.

### Gate E — Closed-loop real evaluation

- repeated independent trials;
- predeclared success/failure and duration;
- all logs retained;
- no hidden intervention counted as policy success;
- confidence interval and failure taxonomy.

Hiện V3 pass phần lớn implementation/open-loop engineering checks, nhưng chưa pass đầy đủ
Gate A, B, D và E cho một claim publication-grade.

## 17. GitHub release checklist

- [ ] Khởi tạo/khôi phục Git repository và tạo baseline commit.
- [ ] Kết nối GitHub bằng connector hoặc authenticated `git`/`gh`.
- [ ] Tạo release branch/tag bất biến.
- [ ] Chạy secret scan và loại hostname/device IDs nếu cần.
- [ ] Thêm license cho code, data và pretrained artifacts.
- [ ] Thêm top-level README với claim boundaries.
- [ ] Pin IsaacLab 2.3.2, Isaac Sim 5.1, Python và dependencies.
- [ ] Đóng gói selected curated logs, không chỉ derived metrics.
- [ ] Giữ failed logs/model290 và engineering waiver record.
- [ ] Thêm SHA-256 manifest cho firmware, runner, policy, actuator và datasets.
- [ ] Regenerate base-force report.
- [ ] Sửa stale V3 README moving-mass statement.
- [ ] Sửa/annotate B/F report residual-limit statement.
- [ ] Thêm `pyserial` vào test environment và chạy full V3 suite.
- [ ] Export exact B/F/L checkpoints và contracts dùng trong figures.
- [ ] Tạo one-command hoặc Make target cho dataset, replay, train và eval.
- [ ] Chạy fresh sealed real evaluation campaign.
- [ ] Archive figures/tables từ machine-readable reports.

## 18. Kết luận

Bài học chính của V3 là sim-to-real không bắt đầu ở PPO. Nó bắt đầu bằng việc định nghĩa
chính xác policy thấy gì, command nào thật sự được áp, các tín hiệu cập nhật ở tần số nào,
force label được suy ra theo mô hình động lượng nào và uncertainty nào phải đi cùng nhau.

V3 đã biến nhiều gap thường bị gộp chung thành các contract kiểm tra riêng:

- estimator gap được kiểm tra bằng count/filter replay;
- timing gap bằng command-delay campaign và real `ActionTerm` replay;
- actuator gap bằng whole-run, multi-regime, mass-conditioned residual và sealed true Isaac
  replay;
- policy behavior bằng sim hard-combo, PID envelope và preliminary real logs.

Điểm mạnh của record không nằm ở việc mọi gate đều pass. Ngược lại, near-zero actuator fail,
model290 cart-out, moving-mass uncertainty và thiếu formal real campaign được giữ nguyên.
Chúng xác định chính xác ranh giới giữa một engineering prototype hoạt động và một kết luận
nghiên cứu có thể bảo vệ công khai.
