# Cartpole V3 actuator network: handoff đầy đủ từ đo real đến PPO

Ngày tổng hợp lại: 2026-07-24  
Phạm vi: `Isaac-Cartpole-Sim2Real-v3`, actuator residual network và các thay đổi liên quan trong codebase.

## 1. Kết luận hiện tại

Actuator được chọn là:

`artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801`

Đây là residual network có điều kiện theo tổng moving mass:

- nominal thô: `0.348 kg`;
- miền đã train: `[0.325, 0.360] kg`;
- filter tạo nhãn: Savitzky–Golay window `21`, order `3`;
- base model: deadzone trái/phải + lực theo PWM + damping vận tốc `k = 5.0`;
- residual correction được train với biên `±1.8 N`;
- lực cuối cùng clamp ở `±3.25 N`;
- command delay nominal `2 tick = 4 ms`;
- input lịch sử chạy ở `500 Hz`;
- policy chạy ở `50 Hz`.

Kết quả sealed replay nominal `0.348 kg`:

| Chỉ số | Base only | Base + residual |
|---|---:|---:|
| Force MAE tổng | `0.495804 N` | `0.400484 N` |
| Cart position MAE | `0.006403 m` | `0.005530 m` |
| Cart velocity MAE | `0.034130 m/s` | `0.024835 m/s` |
| Pole angle MAE | `0.057501 rad` | `0.058239 rad` |
| Pole velocity MAE | `0.438514 rad/s` | `0.435891 rad/s` |

Reversal:

- sai timing trung bình: `4.626 ms`;
- sai timing lớn nhất: `7.183 ms`;
- giới hạn chấp nhận: `20 ms`;
- kết quả: pass.

Saturation:

- residual saturation: `2.967%`;
- final force clamp: `2.046%`;
- giới hạn: `5%`;
- kết quả: pass.

PWM replay:

- Isaac nhận đúng chính xác trường `pwm_applied` đã ghi ngoài real;
- match `11312/11312` mẫu, tức `100%`.

Strict gate duy nhất không pass:

- near-zero MAE base: `0.139119 N`;
- near-zero MAE candidate: `0.140436 N`;
- xấu thêm `0.001317 N`, khoảng `0.95%`.

Người dùng đã quyết định mức lệch nhỏ này chấp nhận được để train PPO. Đây là **engineering
waiver**, không phải kết luận strict gate đã pass. Artifact manifest hiện vẫn ghi
`accepted_for_ppo: false`; PPO B/F đã dùng artifact bằng
`CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1`.

## 2. Mục đích của actuator network

Network không thay toàn bộ physics của cartpole và cũng không chỉ cộng một hằng số vào lực.
Nó sửa phần lực còn sai sau một mô hình lực cơ bản.

Luồng lực:

```text
PWM policy
  -> delay và PWM thực sự áp dụng
  -> base force theo deadzone, độ lớn PWM và vận tốc cart
  -> residual network sửa phần còn thiếu
  -> clamp lực cuối ±3.25 N
  -> Isaac áp lực lên joint cart
```

Công thức khái niệm:

```text
F_final = clamp(F_base + F_residual, -3.25, +3.25)
```

Base force:

```text
F_base =
    lực PWM sau deadzone
    - 5.0 * cart_velocity
```

Thông số base:

- deadzone phải: `+198`;
- deadzone trái: `-170`;
- full PWM phải: `+3.15 N`;
- full PWM trái: `-3.09 N`;
- damping vận tốc: `5.0 N·s/m`.

Residual học các hiệu ứng base chưa biểu diễn tốt, ví dụ:

- ma sát và hysteresis phụ thuộc lịch sử;
- lực nhỏ vẫn xuất hiện dưới ngưỡng deadzone tĩnh;
- động lực khi đổi hướng;
- coast sau khi trả PWM về 0;
- bất đối xứng trái/phải;
- lực thay đổi theo vận tốc, vị trí và moving mass.

## 3. Toàn bộ pipeline

```mermaid
flowchart LR
    A["ESP32 áp PWM và ghi encoder 500 Hz"] --> B["Pi lưu raw serial log"]
    B --> C["Chọn nguyên run và chia train/validation/test"]
    C --> D["Tạo vị trí, vận tốc, gia tốc và nhãn lực"]
    D --> E["Tạo residual target = lực đo - base force"]
    E --> F["Train network có moving-mass feature"]
    F --> G["True Isaac replay bằng đúng pwm_applied"]
    G --> H["Sealed gate và engineering decision"]
    H --> I["PPO với actuator + domain randomization"]
```

Pi là máy điều phối và lưu file. ESP32 mới là thiết bị áp PWM lên driver, đọc encoder và phát
dòng log. Pi không tự đo lực; lực được suy ra sau đó từ chuyển động đo được.

## 4. Phần cứng và quy ước khi đo

### 4.1 Tần số và dữ liệu

- ESP32 control/logging: `500 Hz`, một mẫu mỗi `2 ms`.
- Policy-like command: `50 Hz`, một command slot mỗi `20 ms`.
- Trường dùng để train/replay: `pwm_applied`, không dùng PWM dự kiến của host.
- Cart position: encoder count chia `60000` để ra mét.
- Pole: `1600 count/revolution`.

### 4.2 Tư thế và recenter

- Pole được cắm xuống trong các campaign actuator.
- Nếu một run không cần recenter, pole được để dao động tự nhiên; không chạm tay vào giữa run.
- Khi recenter, chờ `3 s` để người vận hành chỉnh pole hết lắc rồi mới chạy run tiếp.
- Không cắt xung deadzone chỉ vì cart đã đi vài mm; xung phải chạy đủ thời gian để giữ đúng
  nhãn động lực.
- Các run chạm safety guard, thiếu mẫu, stationary commissioning hoặc sai contract bị loại
  khỏi dataset.

### 4.3 Rail

Quy ước đã đồng bộ:

- soft limit: `±0.20 m`, tương ứng `±12000 count`;
- hard/termination: `±0.22 m`, tương ứng `±13200 count`.

Các giá trị này hiện được dùng trong firmware/collector theo quyết định dự án. Chúng là quy
ước vận hành đã chọn, không phải kết quả metrology rail mới.

### 4.4 Dọn trạng thái khi có lỗi

Collector/firmware phải luôn thoát actuator test bằng chuỗi an toàn tương đương:

```text
STOP
RAW_LOG,0
ACTUATOR_TEST,0
```

Nếu lỗi do rail, chương trình dừng motor; recenter vật lý vẫn cần được thực hiện an toàn trước
khi chạy lại. Không tự cho motor recenter khi trạng thái pole chưa được kiểm soát.

## 5. Đo real từng giai đoạn

### 5.1 Commissioning PWM 0

Mục đích:

- kiểm tra đúng firmware V3;
- kiểm tra serial và log `500 Hz`;
- kiểm tra ESP32 nhận command;
- xác nhận PWM thực sự luôn bằng 0;
- xác nhận thoát actuator-test sạch.

Lệnh mẫu:

```bash
python3 scripts/v3/collect_direct_pwm.py \
  --port /dev/serial/by-id/ESP32_DEVICE \
  --kind policy50 \
  --run-id 40000 \
  --output logs/v3_actuator_real/commission_zero.log \
  --dry-run-zero-only
```

Đây không phải dữ liệu motion dùng để học lực.

### 5.2 Deadzone fixed sweep

Dataset canonical:

`logs/v3_actuator_real/deadzone_fixed_sweep_20260714/serial.log`

Mỗi block:

```text
PWM 0       200 ms
PWM test    500 ms
PWM 0       500 ms
```

Mục tiêu là đo liên tục từ gần 0 đến hơi vượt ngưỡng, không ép mọi PWM dưới `198/170` thành
lực bằng 0.

Các dải:

| Dải | Bước PWM | Phải | Trái |
|---|---:|---:|---:|
| very low | `8` | `1..118` | `1..101` |
| middle | `5` | `119..177` | `102..149` |
| near threshold | `2` | `178..197` | `150..169` |
| just above | `2` | `198..220` | `170..192` |

Campaign:

- seed `20260714`;
- run `28001..28100`;
- `100` run hoàn tất;
- không run nào dừng sớm;
- recenter trigger `600 count = 1 cm`;
- motion stop `6000 count = 10 cm`;
- campaign abort `8400 count = 14 cm`.

Log deadzone cũ bị bỏ vì không phủ từ PWM 0 lên vùng sát ngưỡng. Dữ liệu deadzone mới thay
toàn bộ deadzone cũ trong dataset.

### 5.3 Balanced random

Dataset canonical:

`logs/v3_actuator_real/run2_balanced_20260713/data/serial.log`

Mục đích:

- phủ PWM thấp, trung bình, cao và cực cao;
- có cả hai hướng;
- học lực khi PWM thay đổi liên tục;
- tránh dataset bị lệch quá nhiều về một vùng PWM.

Plan dùng trong collector:

| Túi | Số block | Thời lượng mục tiêu | PWM duration chọn ngẫu nhiên |
|---|---:|---:|---|
| low | `5` | `4000 ms` | `20, 40, 60, 100 ms` |
| medium | `5` | `4000 ms` | `20, 40, 60 ms` |
| high | `3` | `4000 ms` | `20, 40 ms` |
| very high | `4` | `2000 ms` | `20 ms` |

PWM được random bên trong từng khoảng liên tục, không chỉ lấy các mốc cách nhau `50`.
Campaign có `17` run `12001..12017`, tất cả hoàn tất. Bốn whole-run heldout là
`12003, 12008, 12012, 12016`; `13` run còn lại dùng cho selection.

### 5.4 Reversal

Nguồn chính:

- `logs/v3_actuator_real/run3_reversal_20260713/data/serial.log`;
- `logs/v3_actuator_real/reversal_matrix_selection_20260713_v2_guarded/data/serial.log`;
- patch high-high ngắn:
  `logs/v3_actuator_real/reversal_matrix_selection_20260713_v2_patch_high_high_short/data/serial.log`.

Các dải random reversal:

| Tên | Phải | Trái |
|---|---:|---:|
| deadzone rất thấp | `170..197` | `150..169` |
| low | `198..360` | `170..340` |
| medium | `361..600` | `341..590` |
| high | `601..910` | `591..910` |

Map target:

```text
low    -> deadzone, low, medium, high
medium -> deadzone, low, medium, high
high   -> deadzone, low, medium, high
```

Thời lượng nguồn:

- low: `300/400/500 ms`;
- medium: `160/220/300 ms`;
- high: `80/120/160 ms`.

Thời lượng đích:

- deadzone: `160/220/300 ms`;
- low: `120/160/200 ms`;
- medium: `80/120/160 ms`;
- high: `40/80/120 ms`.

Ngoài matrix random còn có controlled reversals từ `220/-200` đến `910/-910`. Khi train,
mẫu trong khoảng `20 ms` trước đến `80 ms` sau lúc đổi dấu được nhân trọng số `3.0`.

Run stationary và run high-to-high chạm guard bị loại; patch ngắn thay phần bị thiếu.

### 5.5 Coast

Nguồn:

- `logs/v3_actuator_real/run4_coast_20260713/data/serial.log`;
- `logs/v3_actuator_real/coast_selection_20260713_v2/data/serial.log`;
- `logs/v3_actuator_real/coast_expanded_selection_20260714/data/serial.log`;
- `logs/v3_actuator_real/coast_expanded_selection_20260714_patch/data/serial.log`.

Controlled coast:

| Mức | Phải/trái | Drive |
|---|---:|---:|
| low | `220/-200` | `400 ms` |
| low strong | `310/-290` | `350 ms` |
| medium | `410/-390` | `250 ms` |
| medium strong | `510/-490` | `150 ms` |
| high | `710/-690` | `100 ms` |
| extreme | `910/-910` | `50 ms` |

Expanded coast:

- low: PWM phải `198..360`, trái `170..340`, drive `300..500 ms`;
- medium: phải `361..600`, trái `341..590`, drive `140..300 ms`;
- high: phải `601..910`, trái `591..910`, drive `60..160 ms`;
- sau drive, PWM về 0 và quan sát tối đa `1200 ms`;
- coi là settled khi `|velocity| < 0.01 m/s` liên tục `100 ms`, sau ít nhất `600 ms`.

Các segment bị guard cắt trước khi collector được sửa bị loại và đo lại bằng patch.

### 5.6 Policy50

Nguồn:

- `logs/v3_actuator_real/run5_policy50_selection_20260713_v2/data/serial.log`;
- `logs/v3_actuator_real/policy50_expanded_selection_20260714/data/serial.log`;
- heldout cũ: `logs/v3_actuator_real/run6_policy50_heldout_20260713/data/serial.log`.

Mỗi PWM slot dài đúng `20 ms`, giống một policy chạy ở `50 Hz`. Mục đích là tạo chuỗi command
thực tế hơn các xung riêng lẻ: PWM thấp/trung bình/cao, đổi dấu, giữ hướng và trả về 0.

Expanded campaign có `16` motion run. Stationary commissioning run không được đưa vào train.

## 6. Chọn log và chia dữ liệu

Source of truth:

`artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/source_manifest.json`

Nguyên tắc:

- chia theo **nguyên run**, không cắt một run rồi cho các đoạn vào cả train và validation;
- stratify theo `deadzone`, `random`, `reversal`, `coast`, `policy50`;
- không dùng run lỗi, stationary, guard-truncated hoặc log đã bị campaign mới thay thế;
- không ép nhãn lực dưới deadzone về 0;
- trường command duy nhất là `pwm_applied`.

Kinematic dataset:

`artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/kinematic_dataset.npz`

QC:

| Split cấp cao | Mẫu | Run | PWM | Max \|x\| | Max \|v\| |
|---|---:|---:|---:|---:|---:|
| selection | `315246` | `211` | `-910..910` | `0.096 m` | `0.63035 m/s` |
| heldout diagnostic | `43153` | `47` | `-910..910` | `0.05677 m` | `0.64769 m/s` |

Cả hai có median timestep `2000 µs`.

Danh sách run chính xác và hash từng source nằm trong:

- `source_manifest.json`;
- `kinematic_qc.json`;
- `artifact_manifest.json`.

Lệnh tái tạo:

```bash
python3 scripts/v3/prepare_actuator_kinematic_dataset.py \
  --manifest artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/source_manifest.json \
  --output-dir artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714 \
  --seed 20260714
```

## 7. Từ encoder log thành nhãn lực

Nhãn không chỉ dùng `F = m*a` của cart. Pole đang lắc cũng truyền động lượng theo phương ngang,
nên code dùng:

```text
F_label =
    moving_mass * cart_acceleration
    + pole_mass * pole_COM_length
      * (pole_acceleration*cos(pole_angle)
         - pole_velocity^2*sin(pole_angle))
```

Thông số nominal dùng khi tạo force dataset:

- moving mass: `0.348 kg`, chỉ là ước lượng thô;
- pole mass: `0.153 kg`;
- pole COM length: `0.17 m`.

Xử lý:

1. unwrap pole encoder;
2. dùng Savitzky–Golay window `21`, order `3` để lấy đạo hàm ổn định;
3. tính cart acceleration, pole velocity và pole acceleration;
4. tính `F_label` theo động lượng ngang của cả cụm cart-pole;
5. tính `F_base`;
6. đặt `residual_target = F_label - F_base`.

Force dataset nominal:

`artifacts/v3_actuator_force_encoder_feature_nominal_0348/window_21_kv5/actuator_dataset.npz`

Lệnh tái tạo:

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

## 8. Feature đưa vào residual network

Network có `18` feature:

- `8` mẫu lịch sử effective PWM/duty tại lag `0,1,2,4,8,16,24,32`;
- `8` mẫu lịch sử cart velocity tại cùng lag;
- cart position;
- moving mass đã chuẩn hóa.

Ở `500 Hz`, lag `32` nhìn lại khoảng `64 ms`.

Mass normalization:

```text
z = (moving_mass - 0.3425) / 0.0175
```

Ý nghĩa:

- `0.325 kg -> z = -1`;
- `0.3425 kg -> z = 0`;
- `0.360 kg -> z = +1`.

Đây chỉ là đổi thang số để network học dễ hơn, không thay đổi mass vật lý.

Policy PPO không được nhìn thấy moving mass. Actuator network nhận mass nội bộ để chọn đáp ứng
phù hợp với mass Isaac đã random cho environment đó.

## 9. Train mass-conditioned residual

Mỗi epoch:

1. chia `[0.325, 0.360] kg` thành `5` bin;
2. gán một mass ngẫu nhiên cho **toàn bộ một run**;
3. cân bằng số run giữa các bin;
4. giữ mass cố định trong run đó;
5. đổi nhãn lực theo:

```text
F_target(m) = F_target(0.348) + (m - 0.348) * cart_acceleration
```

Vì mass được lấy liên tục trong bin, network không chỉ thấy các mốc
`0.325, 0.332, 0.339, ...`; nó cũng thấy các giá trị ở giữa như `0.327` và `0.330`.

Kiến trúc:

```text
18 -> 64 SiLU -> 64 SiLU -> 1 -> tanh -> residual * 1.8 N
```

Train contract:

- train từ đầu cho mỗi seed, không fine-tune từ candidate cũ;
- tối đa `3000` epoch;
- early stopping patience `200`;
- batch size `1024`;
- learning rate `1e-3`;
- inverse-regime-frequency weighting;
- reversal transition weight `3.0`;
- high-to-low extra weight `1.0`;
- giữ checkpoint có validation tốt nhất.

Lệnh tái tạo seed được chọn:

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

Thực tế seed `20260801` dừng ở epoch `394`; checkpoint tốt nhất là epoch `194`. Nghĩa là train
đã plateau theo early-stop, không cần cố chạy đủ 3000 epoch.

Validation nominal:

- base force MAE: `0.526564 N`;
- candidate force MAE: `0.363567 N`;
- cải thiện: `0.162996 N`;
- residual saturation: `2.020%`;
- final force clamp: `2.408%`.

Validation theo mass:

| Moving mass | Force MAE |
|---:|---:|
| `0.325` | `0.352792 N` |
| `0.332` | `0.355423 N` |
| `0.339` | `0.358656 N` |
| `0.346` | `0.362401 N` |
| `0.348` | `0.363567 N` |
| `0.353` | `0.366651 N` |
| `0.360` | `0.371342 N` |

Ba seed `20260801`, `20260802`, `20260803` đều qua diagnostic ở mass
`0.325/0.348/0.360 kg`. Seed `20260801` được chọn theo thứ tự:

1. pass reversal và near-zero ở cả ba mass;
2. giảm worst reversal timing;
3. giảm worst force MAE;
4. giảm worst cart-position MAE.

Đây là reused-heldout diagnostic để chọn seed, không phải sealed promotion gate.

## 10. Candidate sweep trước khi chốt

Các thử nghiệm đã so:

- filter window `11`, `21`, `31`;
- damping `k` quanh `5.0`;
- residual limit `±1.5 N` và `±1.8 N`;
- reversal weight `1.0`, `1.5`, `2.0`, `3.0`;
- một số thử nghiệm weight lớn hơn.

Kết luận chốt:

- window `21`;
- `k = 5.0`;
- residual limit `±1.8 N`;
- reversal weight `3.0`;
- mass-conditioned `[0.325, 0.360] kg`;
- seed `20260801`.

Train loss không phải tiêu chí cuối; candidate được chọn bằng replay và timing/fidelity metrics.

## 11. Sealed held-out campaign

“Sealed” nghĩa là bộ log mới chưa từng dùng để:

- train model;
- chọn window/k/limit/weight/seed;
- điều chỉnh threshold sau khi xem kết quả.

Contract:

`artifacts/v3_actuator_sealed_heldout_20260715/sealed_contract.json`

Raw logs:

`logs/v3_actuator_real/sealed_heldout_20260715`

Mười run:

| Regime | Run |
|---|---|
| deadzone | `41001, 41002` |
| random | `42001, 42002` |
| reversal | `43001, 43002` |
| coast | `44001, 44002` |
| policy50 | `45001, 45002` |

QC:

- `11312` samples;
- median `2 ms`;
- không hard fault;
- không mất mẫu theo contract;
- không soft override;
- không PWM mismatch;
- max `|cart position| = 0.04355 m`.

Kinematic artifact:

`artifacts/v3_actuator_kinematics_sealed_heldout_20260715`

Replay outputs:

`runs/v3_actuator_sealed_heldout_20260715`

Final gate:

`runs/v3_actuator_sealed_heldout_20260715/final_gate_m0348.json`

True Isaac replay dùng trực tiếp `pwm_applied` ở `500 Hz`. Việc dựng ngược policy command
không còn được dùng làm fidelity gate.

## 12. Cách đọc near-zero fail

Near-zero có `1214` mẫu, điều kiện:

- thuộc regime deadzone;
- PWM dưới static breakaway;
- `|cart velocity| <= 0.025 m/s`.

Candidate không tạo “lực ma” vượt lực quan sát ngoài real:

- real absolute-force p90: `0.324858 N`;
- candidate absolute-force p90: `0.051970 N`;
- phần này pass.

Fail chỉ đến từ luật cực chặt “candidate MAE không được xấu hơn base dù bất kỳ lượng nào”:

```text
0.140436 - 0.139119 = 0.001317 N
```

Quyết định hiện tại:

- giữ nguyên báo cáo strict gate là fail;
- không sửa số liệu sealed;
- chấp nhận sai khác thực dụng này bằng engineering waiver;
- cho phép PPO dùng artifact bằng override rõ ràng;
- không gọi artifact là formally promoted.

## 13. Những gì đã sửa trong codebase

### Replay và evaluation

- `scripts/v3/replay_actuator_in_isaac.py`
  - replay trực tiếp `pwm_applied` ở `500 Hz`;
  - yêu cầu PWM match `100%`;
  - policy 50 Hz chỉ là diagnostic riêng;
  - đọc filter window/order từ manifest, không hard-code window khác artifact.
- `scripts/v3/actuator_heldout_replay.py`
  - dùng đúng force-filter contract.
- `scripts/v3/evaluate_actuator_final_gates.py`
  - gate reversal timing;
  - near-zero phantom force;
  - force fidelity tổng và từng regime;
  - trajectory cart/pole;
  - residual/final saturation;
  - loại warmup `100 tick`.

### Runtime actuator

- `source/cartpole_sim2real_v3/actions.py`
  - load artifact manifest/base/network/scaler;
  - kiểm tra trạng thái promotion;
  - exact reset-safe command-delay buffer;
  - history feature và mass conditioning;
  - exact PWM replay entry point;
  - lực cuối clamp `±3.25 N`.
- `source/cartpole_sim2real_v3/cartpole_env_cfg.py`
  - artifact chỉ load khi đặt `CARTPOLE_V3_ACTUATOR_DIR`;
  - artifact chưa promoted cần `CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1`;
  - moving-mass-only DR và combined DR là các cờ riêng;
  - combined DR truyền cùng moving mass vào Isaac cart mass và actuator feature.
- `source/cartpole_sim2real_v3/mdp.py`
  - random moving mass một lần mỗi episode;
  - đặt `cart_body_mass = moving_mass - pole_mass`;
  - truyền chính moving mass đó vào residual network;
  - random command delay `{1,2}` tick một lần mỗi episode.

### Firmware và collector

- `cartpole_direct_pwm_v3/cartpole_direct_pwm_v3.ino`
  - soft/hard rail `±0.20/±0.22 m`;
  - raw logging;
  - actuator-test teardown;
  - safety stop.
- `scripts/v3/collect_direct_pwm.py`
  - commissioning zero-only;
  - đúng firmware metadata contract;
  - teardown khi lỗi.
- `scripts/v3/collect_cart_lowpass.py`
  - deadzone sweep;
  - balanced random;
  - reversal matrix;
  - expanded coast;
  - policy50 exact `20 ms`;
  - recenter/settle/safety guards.

### Tests

Hai test firmware/collector quan trọng:

- `tests/test_v3_direct_pwm_collector.py`;
- `tests/test_v3_firmware_concurrency_contract.py`.

Lần kiểm tra cuối của nhóm này: `8 passed`.

## 14. Trạng thái runtime cần hiểu đúng

### Residual limit

`PwmActionTermCfg.residual_limit_n` có default `0.95 N`, nhưng khi load artifact, runtime đọc
`residual_limit_n` từ manifest và ghi đè default. Với artifact được chọn, biên thực tế là
`±1.8 N`.

Vì vậy dòng “runtime residual clamp `0.95 N`” trong báo cáo B/F ngày 2026-07-16 là không đúng
với đường code load artifact hiện tại. Nguồn đúng là:

- artifact manifest: `1.8`;
- `actions.py`: load `manifest["residual_limit_n"]`.

### Moving mass và USD

Randomization không sửa file USD trên đĩa. Nó ghi mass của rigid body trong từng environment
lúc reset:

```text
cart body mass = sampled moving mass - sampled pole mass
```

Không còn cộng riêng `+0.005 kg` trong runtime DR. Moving mass sampled được truyền đồng thời
cho:

- physics cart body;
- actuator mass feature.

### Command delay

Nominal:

- `2 tick = 4 ms`.

Combined DR:

- support `{1,2}` tick;
- xác suất `{0.3125, 0.6875}`;
- sample một lần mỗi episode;
- không jitter từng physics step.

Đây là provisional USB-log contract, không phải phép đo chính xác one-way latency.

### Các randomization đã không đưa vào actuator

- Không train deadzone-conditioned network theo deadzone `190..200/160..172`.
- Không thêm motor force scale ngẫu nhiên vì chưa có real campaign đo cùng contract.
- Không random force clamp; giữ `±3.25 N`.

## 15. Cách bật actuator và DR cho PPO

Artifact chưa formally promoted, nên cần override có chủ ý:

```bash
export CARTPOLE_V3_ACTUATOR_DIR="$PWD/artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801"
export CARTPOLE_V3_ALLOW_UNPROMOTED_ACTUATOR=1
export CARTPOLE_V3_ENABLE_COMBINED_DR=1
```

Nếu chỉ muốn moving-mass DR, không bật các DR khác:

```bash
export CARTPOLE_V3_ENABLE_COMBINED_DR=0
export CARTPOLE_V3_ENABLE_MOVING_MASS_DR=1
```

Không nên bật đồng thời mà không biết rõ ý nghĩa; combined DR đã bao gồm moving mass.

PPO policy không nhận mass trong observation. Actuator nội bộ nhận mass sampled của environment.

## 16. Việc đã xảy ra sau actuator handoff

PPO B và F đã được train và thử real với actuator này bằng override. Báo cáo:

`docs/v3_model_b_to_f_training_report_20260716.md`

Do đó trạng thái thực tế không còn là “chưa train PPO”. Trạng thái đúng:

- actuator đã được dùng trong các PPO exploratory/engineering-waiver runs;
- strict actuator manifest vẫn chưa promoted;
- B/F đã đi tới real test;
- các vấn đề còn lại của policy nằm ở startup/recovery/centering, không phải một bằng chứng
  trực tiếp rằng actuator replay đã hỏng.

## 17. Còn cần đo gì ngoài real?

Không bắt buộc đo lại deadzone/random/reversal/coast/policy50 chỉ để tiếp tục PPO theo waiver
đã chốt.

Nếu muốn cải thiện actuator ở vòng sau, ưu tiên:

1. đo moving mass thật chính xác hơn, vì `0.348 kg` hiện là ước lượng thô;
2. đo nhiều trạng thái nguồn/nhiệt motor với cùng protocol để xác định force-scale variation;
3. chỉ sau khi có bằng chứng mới thêm force-scale hoặc deadzone conditioning;
4. giữ một sealed campaign mới chưa mở nếu thay model hoặc thay gate.

Không dùng sealed campaign 20260715 để train lại candidate rồi vẫn gọi chính campaign đó là
sealed evaluation.

## 18. File source of truth

- Selected actuator:
  `artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/seed_20260801`
- Seed selection:
  `artifacts/v3_actuator_mass_conditioned_0325_0360/window21_k5_limit1p8_weight3/selection.json`
- Real-data manifest:
  `artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/source_manifest.json`
- Kinematic QC:
  `artifacts/v3_actuator_kinematics_deadzone_sweep_w1131_20260714/kinematic_qc.json`
- Force dataset:
  `artifacts/v3_actuator_force_encoder_feature_nominal_0348/window_21_kv5`
- Moving-mass contract:
  `artifacts/v3_actuator_mass_contract_20260715_conditioned_0325_0360/moving_mass_contract.json`
- Sealed contract:
  `artifacts/v3_actuator_sealed_heldout_20260715/sealed_contract.json`
- Sealed real logs:
  `logs/v3_actuator_real/sealed_heldout_20260715`
- Final gate:
  `runs/v3_actuator_sealed_heldout_20260715/final_gate_m0348.json`
- Evaluation record:
  `artifacts/v3_actuator_sealed_heldout_20260715/evaluation_record.json`
- PPO B/F follow-up:
  `docs/v3_model_b_to_f_training_report_20260716.md`

## 19. Skills suggested for the next agent

- Use `diagnose` if a runtime force, delay, replay or artifact-loading mismatch appears.
- Use `auto-domain-random` only after the moving-mass bounds and evaluation contract are
  explicitly approved.
- Use `handoff` again after changing the selected actuator, gate policy or PPO integration.

