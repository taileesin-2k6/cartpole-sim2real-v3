// Cartpole Sim2Real v3 direct-PWM firmware and actuator-identification logger.
//
// Logical contract:
//   PWM,<sequence_id>,<signed_pwm>
//   signed_pwm in [-910,+910], positive means cart RIGHT.
//   PWM=0 writes both BTS7960 channels to zero (coast).
// There is no velocity PI, deadzone compensation, slew limit, or reversal pause.

#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *FIRMWARE_VERSION = "cartpole_direct_pwm_v3_v7_priority_serial";
static const uint32_t LOG_SCHEMA_VERSION = 2;
// The deployed USB bridge is a CP2102, whose reliable ceiling is 1 Mbaud.
// RAW averages about 59 kB/s at 500 Hz, so 1 Mbaud has wire-rate headroom;
// the bounded/priority scheduler below prevents CPU-side RAW starvation.
static const uint32_t SERIAL_BAUD = 1000000;
static const BaseType_t SERIAL_TASK_CORE = 0;
static const BaseType_t CONTROL_TASK_CORE = 1;  // Arduino setup()/loop() core
// Never drain the full RAW queue in one pass: STATE and RX commands have
// priority, so diagnostic logging cannot stretch the 50 Hz policy cadence.
static const uint8_t RAW_LINES_PER_IO_PASS = 4;

static const int PIN_CART_A = 34;
static const int PIN_CART_B = 35;
static const int PIN_POLE_A = 32;
static const int PIN_POLE_B = 33;
static const int PIN_MOTOR_RPWM = 25;
static const int PIN_MOTOR_LPWM = 26;
static const int PIN_HOST_MARKER = 27;

static const int MOTOR_SIGN = -1;
static const int CART_SIGN = 1;
static const int POLE_SIGN = -1;

static const uint32_t PWM_FREQ = 18000;
static const uint8_t PWM_RES_BITS = 10;
static const int PWM_MAX_HW = (1 << PWM_RES_BITS) - 1;
static const int PWM_LIMIT_RIGHT = 910;
static const int PWM_LIMIT_LEFT = -910;
static const int DEADZONE_RIGHT_MEASURED = 198;
static const int DEADZONE_LEFT_MEASURED = -170;

static const float CART_COUNTS_PER_METER = 60000.0f;
static const float CART_METERS_PER_COUNT = 1.0f / CART_COUNTS_PER_METER;
static const float POLE_COUNTS_PER_REV = 1600.0f;
static const long POLE_HALF_TURN_COUNTS = 800;

static const uint32_t CONTROL_PERIOD_US = 2000;  // 500 Hz
static const uint32_t TELEMETRY_PERIOD_US = 20000;  // 50 Hz deploy telemetry
static const uint32_t COMMAND_TIMEOUT_MS = 120;
static const float CART_VEL_FILTER_TAU_S = 0.001f;
static const float POLE_VEL_FILTER_TAU_S = 0.004f;
static const float POLE_ENABLE_LIMIT_RAD = 12.0f * DEG_TO_RAD;
static const float POLE_HARD_DISABLE_LIMIT_RAD = 36.0f * DEG_TO_RAD;
static const long CART_SOFT_LIMIT_COUNTS = 12000;  // 0.20 m: block outward command
static const long CART_HARD_LIMIT_COUNTS = 13200;  // 0.22 m: latch disable; matches V3 sim termination

volatile long cartCountRaw = 0;
volatile uint8_t cartLastState = 0;
volatile long poleCountRaw = 0;
volatile uint8_t poleLastState = 0;
long cartZeroRaw = 0;
long poleZeroRaw = 0;

float cartVelMpsFilt = 0.0f;
float poleVelRadSFilt = 0.0f;
float lastCartCountRel = 0.0f;
float lastPoleAngleRad = PI;
long measuredCartCount = 0;
long measuredPoleCount = POLE_HALF_TURN_COUNTS;
uint32_t lastMeasuredSampleUs = 0;

struct RequestedCommandState {
  int pwm;
  uint32_t sequence;
  uint32_t rxUs;
  uint32_t lastCommandMs;
  uint32_t markerUs;
  uint32_t markerCount;
};
RequestedCommandState requestedCommand = {0, 0, 0, 0, 0, 0};
int lastPwmCommand = 0;
int lastPwmApplied = 0;  // logical convention: positive moves cart right
int lastDriverPwm = 0;   // electrical RPWM/LPWM sign after MOTOR_SIGN
uint32_t lastSequenceApplied = 0;
uint32_t lastPwmWriteUs = 0;
uint32_t sequenceAppliedRxUs = 0;
uint32_t sequenceAppliedFirstWriteUs = 0;
portMUX_TYPE commandMux = portMUX_INITIALIZER_UNLOCKED;
portMUX_TYPE markerMux = portMUX_INITIALIZER_UNLOCKED;
volatile uint32_t lastHostMarkerUs = 0;
volatile uint32_t hostMarkerCount = 0;

bool motorEnabled = false;
bool actuatorTestMode = false;
bool streamRaw500Hz = false;
bool streamTelemetry50Hz = true;
bool hardFaultLatched = false;
uint32_t runId = 0;
uint32_t controlLoopCount = 0;
uint32_t controlOverrunCount = 0;
uint32_t lastControlUs = 0;
uint32_t lastTelemetryUs = 0;

struct LogSample {
  uint32_t runId;
  uint32_t sampleUs;
  uint32_t sequenceId;
  uint32_t rxUs;
  uint32_t writeUs;
  int pwmCommand;
  int pwmApplied;
  int driverPwm;
  long cartCount;
  float cartPosM;
  float cartVelMps;
  long poleCount;
  float poleAngleRad;
  float poleVelRadS;
  uint8_t enabled;
  uint8_t softRailOverride;
  uint8_t hardFault;
  uint32_t loopCount;
  uint32_t droppedSamples;
};

static const size_t LOG_CAPACITY = 512;
QueueHandle_t rawLogQueue = nullptr;
uint32_t droppedSamples = 0;

char commandBuffer[160] = "";
size_t commandLength = 0;

static inline void IRAM_ATTR updateEncoderISR(int pinA, int pinB, volatile long &count, volatile uint8_t &lastState) {
  uint8_t state = ((uint8_t)digitalRead(pinA) << 1) | (uint8_t)digitalRead(pinB);
  uint8_t transition = (lastState << 2) | state;
  switch (transition) {
    case 0b0001: case 0b0111: case 0b1110: case 0b1000: count++; break;
    case 0b0010: case 0b0100: case 0b1101: case 0b1011: count--; break;
    default: break;
  }
  lastState = state;
}

void IRAM_ATTR cartISR() { updateEncoderISR(PIN_CART_A, PIN_CART_B, cartCountRaw, cartLastState); }
void IRAM_ATTR poleISR() { updateEncoderISR(PIN_POLE_A, PIN_POLE_B, poleCountRaw, poleLastState); }
void IRAM_ATTR hostMarkerISR() {
  portENTER_CRITICAL_ISR(&markerMux);
  lastHostMarkerUs = micros();
  hostMarkerCount++;
  portEXIT_CRITICAL_ISR(&markerMux);
}

static float wrapPi(float angle) {
  while (angle > PI) angle -= 2.0f * PI;
  while (angle <= -PI) angle += 2.0f * PI;
  return angle;
}

static long readCartCount() {
  noInterrupts(); long value = cartCountRaw - cartZeroRaw; interrupts();
  return CART_SIGN * value;
}

static long readPoleCountConvention() {
  noInterrupts(); long relative = poleCountRaw - poleZeroRaw; interrupts();
  return POLE_HALF_TURN_COUNTS - POLE_SIGN * relative;
}

static float readPoleAngleRad() {
  return wrapPi((float)readPoleCountConvention() * 2.0f * PI / POLE_COUNTS_PER_REV);
}

static void writeDriverPwm(int logicalCommand) {
  logicalCommand = constrain(logicalCommand, PWM_LIMIT_LEFT, PWM_LIMIT_RIGHT);
  int driverCommand = constrain(MOTOR_SIGN * logicalCommand, -PWM_MAX_HW, PWM_MAX_HW);
  if (driverCommand > 0) {
    ledcWrite(PIN_MOTOR_RPWM, driverCommand);
    ledcWrite(PIN_MOTOR_LPWM, 0);
  } else if (driverCommand < 0) {
    ledcWrite(PIN_MOTOR_RPWM, 0);
    ledcWrite(PIN_MOTOR_LPWM, -driverCommand);
  } else {
    ledcWrite(PIN_MOTOR_RPWM, 0);
    ledcWrite(PIN_MOTOR_LPWM, 0);
  }
  lastPwmApplied = logicalCommand;
  lastDriverPwm = driverCommand;
  lastPwmWriteUs = micros();
}

static void commitRequestedCommand(uint32_t sequence, int pwm, uint32_t rxUs, uint32_t commandMs) {
  portENTER_CRITICAL(&markerMux);
  uint32_t markerUs = lastHostMarkerUs;
  uint32_t markerCount = hostMarkerCount;
  portEXIT_CRITICAL(&markerMux);
  portENTER_CRITICAL(&commandMux);
  requestedCommand.pwm = constrain(pwm, PWM_LIMIT_LEFT, PWM_LIMIT_RIGHT);
  requestedCommand.sequence = sequence;
  requestedCommand.rxUs = rxUs;
  requestedCommand.lastCommandMs = commandMs;
  requestedCommand.markerUs = markerUs;
  requestedCommand.markerCount = markerCount;
  portEXIT_CRITICAL(&commandMux);
}

static void stopRequestedCommand(uint32_t commandMs) {
  portENTER_CRITICAL(&commandMux);
  requestedCommand.pwm = 0;
  requestedCommand.lastCommandMs = commandMs;
  portEXIT_CRITICAL(&commandMux);
}

static void expireRequestedCommand(uint32_t nowMs) {
  portENTER_CRITICAL(&commandMux);
  if ((uint32_t)(nowMs - requestedCommand.lastCommandMs) > COMMAND_TIMEOUT_MS) {
    requestedCommand.pwm = 0;
  }
  portEXIT_CRITICAL(&commandMux);
}

static RequestedCommandState snapshotRequestedCommand() {
  portENTER_CRITICAL(&commandMux);
  RequestedCommandState snapshot = requestedCommand;
  portEXIT_CRITICAL(&commandMux);
  return snapshot;
}

static void stopMotor() {
  stopRequestedCommand(millis());
  lastPwmCommand = 0;
  writeDriverPwm(0);
}

static void resetDynamicState() {
  measuredCartCount = readCartCount();
  measuredPoleCount = readPoleCountConvention();
  lastCartCountRel = (float)measuredCartCount;
  lastPoleAngleRad = wrapPi((float)measuredPoleCount * 2.0f * PI / POLE_COUNTS_PER_REV);
  cartVelMpsFilt = 0.0f;
  poleVelRadSFilt = 0.0f;
  lastControlUs = micros();
  lastMeasuredSampleUs = lastControlUs;
}

static void tareAll() {
  noInterrupts(); cartZeroRaw = cartCountRaw; poleZeroRaw = poleCountRaw; interrupts();
  resetDynamicState();
}

static void updateMeasuredState(float dt, uint32_t sampleUs) {
  measuredCartCount = readCartCount();
  float cartCount = (float)measuredCartCount;
  float rawCartVel = (cartCount - lastCartCountRel) * CART_METERS_PER_COUNT / dt;
  float cartAlpha = constrain(dt / (CART_VEL_FILTER_TAU_S + dt), 0.0f, 1.0f);
  cartVelMpsFilt += cartAlpha * (rawCartVel - cartVelMpsFilt);
  lastCartCountRel = cartCount;

  measuredPoleCount = readPoleCountConvention();
  float poleAngle = wrapPi((float)measuredPoleCount * 2.0f * PI / POLE_COUNTS_PER_REV);
  float rawPoleVel = wrapPi(poleAngle - lastPoleAngleRad) / dt;
  float poleAlpha = constrain(dt / (POLE_VEL_FILTER_TAU_S + dt), 0.0f, 1.0f);
  poleVelRadSFilt += poleAlpha * (rawPoleVel - poleVelRadSFilt);
  lastPoleAngleRad = poleAngle;
  lastMeasuredSampleUs = sampleUs;
}

static bool applyDirectPwmSafety() {
  long cartCount = readCartCount();
  float poleAngle = readPoleAngleRad();
  if (labs(cartCount) >= CART_HARD_LIMIT_COUNTS || (fabsf(poleAngle) >= POLE_HARD_DISABLE_LIMIT_RAD && !actuatorTestMode)) {
    hardFaultLatched = true;
    motorEnabled = false;
  }
  expireRequestedCommand(millis());
  RequestedCommandState request = snapshotRequestedCommand();
  int command = request.pwm;
  lastPwmCommand = command;
  bool outwardBlocked = (cartCount >= CART_SOFT_LIMIT_COUNTS && command > 0) ||
                        (cartCount <= -CART_SOFT_LIMIT_COUNTS && command < 0);
  if (!motorEnabled || hardFaultLatched || outwardBlocked) command = 0;
  writeDriverPwm(command);
  if (request.sequence != lastSequenceApplied) {
    sequenceAppliedRxUs = request.rxUs;
    sequenceAppliedFirstWriteUs = lastPwmWriteUs;
    lastSequenceApplied = request.sequence;
  }
  return outwardBlocked;
}

static void pushRawSample(bool softOverride) {
  if (!streamRaw500Hz) return;
  LogSample s;
  s.runId = runId;
  s.sampleUs = lastMeasuredSampleUs;
  s.sequenceId = lastSequenceApplied;
  s.rxUs = sequenceAppliedRxUs;
  s.writeUs = sequenceAppliedFirstWriteUs;
  s.pwmCommand = lastPwmCommand;
  s.pwmApplied = lastPwmApplied;
  s.driverPwm = lastDriverPwm;
  s.cartCount = measuredCartCount;
  s.cartPosM = (float)s.cartCount * CART_METERS_PER_COUNT;
  s.cartVelMps = cartVelMpsFilt;
  s.poleCount = measuredPoleCount;
  s.poleAngleRad = lastPoleAngleRad;
  s.poleVelRadS = poleVelRadSFilt;
  s.enabled = motorEnabled ? 1 : 0;
  s.softRailOverride = softOverride ? 1 : 0;
  s.hardFault = hardFaultLatched ? 1 : 0;
  s.loopCount = controlLoopCount;
  s.droppedSamples = droppedSamples;
  if (xQueueSend(rawLogQueue, &s, 0) != pdPASS) droppedSamples++;
}

static bool tryPrintSample(const LogSample &s) {
  char line[256];
  int length = snprintf(line, sizeof(line),
    "RAW,%u,%u,%u,%u,%u,%d,%d,%d,%ld,%.7f,%.7f,%ld,%.7f,%.7f,%u,%u,%u,%u,%u\n",
    s.runId, s.sampleUs, s.sequenceId, s.rxUs, s.writeUs, s.pwmCommand, s.pwmApplied, s.driverPwm,
    s.cartCount, s.cartPosM, s.cartVelMps, s.poleCount, s.poleAngleRad, s.poleVelRadS,
    s.enabled, s.softRailOverride, s.hardFault, s.loopCount, s.droppedSamples);
  if (length <= 0 || (size_t)length >= sizeof(line)) return false;
  // A diagnostic RAW line must never block the latency-sensitive serial task.
  // Leave it queued if the UART TX buffer cannot accept the whole line now.
  if (Serial.availableForWrite() < length) return false;
  return Serial.write((const uint8_t *)line, (size_t)length) == (size_t)length;
}

static void printMetadata() {
  Serial.printf("V3_META,firmware=%s,schema=%u,pwm_bits=%u,pwm_hw_max=%d,pwm_right=%d,pwm_left=%d,dead_right=%d,dead_left=%d,cart_soft_limit_counts=%ld,cart_hard_limit_counts=%ld\n",
    FIRMWARE_VERSION, LOG_SCHEMA_VERSION, PWM_RES_BITS, PWM_MAX_HW, PWM_LIMIT_RIGHT, PWM_LIMIT_LEFT,
    DEADZONE_RIGHT_MEASURED, DEADZONE_LEFT_MEASURED, CART_SOFT_LIMIT_COUNTS, CART_HARD_LIMIT_COUNTS);
  Serial.printf("V3_META,control_hz=500,policy_hz=50,serial_baud=%u,control_core=%d,serial_core=%d,raw_lines_per_io_pass=%u,zero_mode=coast,motor_sign=%d,cart_sign=%d,pole_sign=%d\n",
    SERIAL_BAUD, CONTROL_TASK_CORE, SERIAL_TASK_CORE, RAW_LINES_PER_IO_PASS,
    MOTOR_SIGN, CART_SIGN, POLE_SIGN);
  Serial.printf("V3_META,host_marker_pin=%d,host_marker_edge=rising\n", PIN_HOST_MARKER);
  Serial.println("V3_HEADER,run_id,sample_us,sequence_id,rx_us,write_us,pwm_command,pwm_applied,driver_pwm,cart_count,cart_pos_m,cart_vel_m_s,pole_count,pole_angle_rad,pole_vel_rad_s,enabled,soft_override,hard_fault,loop_count,dropped_samples");
}

static void processCommand(char *line) {
  uint32_t commandParsedUs = micros();
  if (strcmp(line, "META") == 0) { printMetadata(); return; }
  if (strcmp(line, "ENABLE") == 0) {
    if (!hardFaultLatched && (actuatorTestMode || fabsf(readPoleAngleRad()) <= POLE_ENABLE_LIMIT_RAD)) {
      motorEnabled = true;
      stopRequestedCommand(millis());
      Serial.println("V3_ACK,enabled=1");
    } else Serial.println("V3_REJECT,enable");
    return;
  }
  if (strcmp(line, "DISABLE") == 0 || strcmp(line, "STOP") == 0) {
    motorEnabled = false; stopMotor(); Serial.println("V3_ACK,enabled=0"); return;
  }
  if (strcmp(line, "CLEAR_FAULT") == 0) {
    if (labs(readCartCount()) < CART_SOFT_LIMIT_COUNTS) { hardFaultLatched = false; Serial.println("V3_ACK,fault=0"); }
    else Serial.println("V3_REJECT,clear_fault_cart_not_safe");
    return;
  }
  if (strcmp(line, "TARE") == 0) { motorEnabled = false; stopMotor(); tareAll(); Serial.println("V3_ACK,tare=1"); return; }
  int mode = 0;
  if (sscanf(line, "ACTUATOR_TEST,%d", &mode) == 1) { actuatorTestMode = mode != 0; Serial.printf("V3_ACK,actuator_test=%d\n", actuatorTestMode); return; }
  if (sscanf(line, "RAW_LOG,%d", &mode) == 1) { streamRaw500Hz = mode != 0; Serial.printf("V3_ACK,raw_log=%d\n", streamRaw500Hz); return; }
  if (sscanf(line, "TELEMETRY,%d", &mode) == 1) { streamTelemetry50Hz = mode != 0; Serial.printf("V3_ACK,telemetry=%d\n", streamTelemetry50Hz); return; }
  unsigned long parsedRun = 0;
  if (sscanf(line, "RUN,%lu", &parsedRun) == 1) { runId = (uint32_t)parsedRun; Serial.printf("V3_ACK,run_id=%u\n", runId); return; }
  unsigned long syncId = 0; unsigned long long hostSendUs = 0;
  if (sscanf(line, "SYNC,%lu,%llu", &syncId, &hostSendUs) == 2) {
    uint32_t espTxUs = micros();
    Serial.printf("V3_SYNC_REPLY,sync_id=%lu,host_send_us=%llu,esp_rx_us=%u,esp_tx_us=%u\n",
      syncId, hostSendUs, commandParsedUs, espTxUs);
    return;
  }
  unsigned long sequence = 0; int pwm = 0;
  if (sscanf(line, "PWM,%lu,%d", &sequence, &pwm) == 2) {
    uint32_t rxUs = commandParsedUs;
    int constrainedPwm = constrain(pwm, PWM_LIMIT_LEFT, PWM_LIMIT_RIGHT);
    commitRequestedCommand((uint32_t)sequence, constrainedPwm, rxUs, millis());
    RequestedCommandState committed = snapshotRequestedCommand();
    Serial.printf("V3_ACK,sequence_id=%lu,pwm=%d,rx_us=%u,marker_us=%u,marker_count=%u\n",
      sequence, constrainedPwm, rxUs, committed.markerUs, committed.markerCount);
    return;
  }
  Serial.printf("V3_UNKNOWN,%s\n", line);
}

static void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (commandLength > 0) { commandBuffer[commandLength] = '\0'; processCommand(commandBuffer); commandLength = 0; }
    } else if (commandLength + 1 < sizeof(commandBuffer)) commandBuffer[commandLength++] = c;
    else commandLength = 0;
  }
}

static void serialIoTask(void *parameter) {
  (void)parameter;
  while (true) {
    // RX and deploy telemetry are latency-sensitive.  RAW is diagnostic and
    // is intentionally serviced last with a bounded quota.
    readSerialCommands();
    uint32_t now = micros();
    if (streamTelemetry50Hz && (uint32_t)(now - lastTelemetryUs) >= TELEMETRY_PERIOD_US) {
      lastTelemetryUs = now;
      Serial.printf("STATE,%u,%u,%ld,%.7f,%.7f,%.7f,%.7f,%d,%u,%u\n",
        now, lastSequenceApplied, readCartCount(), (float)readCartCount() * CART_METERS_PER_COUNT,
        cartVelMpsFilt, readPoleAngleRad(), poleVelRadSFilt, lastPwmApplied,
        motorEnabled ? 1 : 0, hardFaultLatched ? 1 : 0);
    }

    LogSample sample;
    uint8_t rawLinesPrinted = 0;
    while (rawLinesPrinted < RAW_LINES_PER_IO_PASS &&
           xQueuePeek(rawLogQueue, &sample, 0) == pdPASS) {
      if (!tryPrintSample(sample)) break;
      xQueueReceive(rawLogQueue, &sample, 0);
      rawLinesPrinted++;
    }
    vTaskDelay(1);
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD); delay(500);
  if (xPortGetCoreID() != CONTROL_TASK_CORE) {
    Serial.printf("V3_ABORT,unexpected_control_core=%d,expected=%d\n", xPortGetCoreID(), CONTROL_TASK_CORE);
    while (true) delay(1000);
  }
  rawLogQueue = xQueueCreate(LOG_CAPACITY, sizeof(LogSample));
  if (rawLogQueue == nullptr) {
    Serial.println("V3_ABORT,raw_queue_allocation_failed"); while (true) delay(1000);
  }
  pinMode(PIN_MOTOR_RPWM, OUTPUT); pinMode(PIN_MOTOR_LPWM, OUTPUT);
  pinMode(PIN_HOST_MARKER, INPUT_PULLDOWN);
  attachInterrupt(digitalPinToInterrupt(PIN_HOST_MARKER), hostMarkerISR, RISING);
  if (!ledcAttach(PIN_MOTOR_RPWM, PWM_FREQ, PWM_RES_BITS) || !ledcAttach(PIN_MOTOR_LPWM, PWM_FREQ, PWM_RES_BITS)) {
    Serial.println("V3_ABORT,ledc_attach_failed"); while (true) delay(1000);
  }
  pinMode(PIN_CART_A, INPUT); pinMode(PIN_CART_B, INPUT);
  pinMode(PIN_POLE_A, INPUT_PULLUP); pinMode(PIN_POLE_B, INPUT_PULLUP);
  cartLastState = ((uint8_t)digitalRead(PIN_CART_A) << 1) | digitalRead(PIN_CART_B);
  poleLastState = ((uint8_t)digitalRead(PIN_POLE_A) << 1) | digitalRead(PIN_POLE_B);
  attachInterrupt(digitalPinToInterrupt(PIN_CART_A), cartISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_CART_B), cartISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_POLE_A), poleISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_POLE_B), poleISR, CHANGE);
  tareAll(); stopMotor(); printMetadata(); Serial.println("READY_V3_DIRECT_PWM");
  xTaskCreatePinnedToCore(serialIoTask, "serial_io", 8192, nullptr, 1, nullptr, SERIAL_TASK_CORE);
}

void loop() {
  uint32_t now = micros();
  if ((uint32_t)(now - lastControlUs) >= CONTROL_PERIOD_US) {
    uint32_t dtUs = now - lastControlUs;
    if (dtUs > CONTROL_PERIOD_US + 500U) controlOverrunCount++;
    lastControlUs = now; controlLoopCount++;
    float dt = constrain((float)dtUs * 1.0e-6f, 0.001f, 0.010f);
    updateMeasuredState(dt, now);
    bool softOverride = applyDirectPwmSafety();
    pushRawSample(softOverride);
  }
}
