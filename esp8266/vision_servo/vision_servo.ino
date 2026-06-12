/*
 * BENAX Single-Speaker Face Tracking - ESP8266 Servo Controller
 *
 * Motor ONLY moves while vision_node.py is running and sending MQTT commands.
 * When vision node stops (no MQTT for 3s), servo stops and holds position.
 *
 * Wiring (NodeMCU / ESP8266):
 *   D5 (GPIO14)  -> Servo signal
 *   VIN (5V)     -> Servo power (external 5V recommended)
 *   GND          -> Servo ground (common GND with ESP8266)
 *
 * MQTT commands (JSON "status" field):
 *   MOVE_LEFT  - track speaker left
 *   MOVE_RIGHT - track speaker right
 *   CENTERED   - hold position
 *   NO_FACE    - search sweep (only while vision node is active)
 */

#include <ESP8266WiFi.h>
#include <PubSubClient.h>
#include <Servo.h>

// ============ USER CONFIG ============
const char* WIFI_SSID     = "ok";
const char* WIFI_PASSWORD = "aine@2008";
const char* MQTT_BROKER_IP = "192.168.1.157";  // PC WiFi IP from ipconfig
// =====================================

const int MQTT_PORT = 1883;
const char* CLIENT_ID = "esp8266_dragonfly";
const char* TOPIC_MOVEMENT  = "vision/dragonfly/movement";
const char* TOPIC_HEARTBEAT = "vision/dragonfly/heartbeat";

// Vision publishes every 100ms; 3s silence means vision node has stopped.
const unsigned long SESSION_TIMEOUT_MS = 3000;

Servo myServo;
const int SERVO_PIN = D5;

const int SERVO_MIN_ANGLE = 0;
const int SERVO_MAX_ANGLE = 180;
const int TRACK_STEP_DEG  = 3;
const int SWEEP_STEP_DEG  = 2;
const int SWEEP_INTERVAL_MS = 80;

int currentAngle = 90;

bool sessionActive = false;
bool isSearching = false;
bool servoAttached = false;
unsigned long lastSweepTime = 0;
unsigned long lastMqttTime = 0;
unsigned long lastNoFaceLog = 0;
int sweepStep = SWEEP_STEP_DEG;

WiFiClient espClient;
PubSubClient client(espClient);

char mqttPayload[256];

// Only MQTT from vision_node keeps the session alive — not sweep steps.
void touchMqtt() {
  lastMqttTime = millis();
}

void drainMqtt(int passes = 12) {
  if (!client.connected()) {
    return;
  }
  for (int i = 0; i < passes; i++) {
    client.loop();
    yield();
  }
}

void attachServo() {
  if (!servoAttached) {
    myServo.attach(SERVO_PIN);
    servoAttached = true;
  }
}

void detachServo() {
  if (servoAttached) {
    myServo.detach();
    servoAttached = false;
  }
}

void pulseServoAngle(int angle) {
  angle = constrain(angle, SERVO_MIN_ANGLE, SERVO_MAX_ANGLE);
  currentAngle = angle;
  attachServo();
  myServo.write(currentAngle);
  delay(3);
  detachServo();
  yield();
}

void setup_wifi() {
  delay(10);
  Serial.println();
  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleepMode(WIFI_NONE_SLEEP);

  WiFi.disconnect();
  delay(100);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  const unsigned long WIFI_TIMEOUT_MS = 30000;
  unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    yield();
    if (millis() - start > WIFI_TIMEOUT_MS) {
      Serial.println("\nWiFi FAILED - restarting in 5s...");
      delay(5000);
      ESP.restart();
    }
  }

  Serial.println();
  Serial.print("WiFi connected. ESP IP: ");
  Serial.println(WiFi.localIP());
  Serial.print("MQTT broker (PC): ");
  Serial.println(MQTT_BROKER_IP);
}

void moveServo(int delta) {
  pulseServoAngle(currentAngle + delta);
  Serial.printf("[SERVO] angle=%d\n", currentAngle);
  drainMqtt();
}

String extractStatus(const String& message) {
  int key = message.indexOf("\"status\"");
  if (key < 0) return "";
  int colon = message.indexOf(':', key);
  if (colon < 0) return "";
  int q1 = message.indexOf('"', colon + 1);
  if (q1 < 0) return "";
  int q2 = message.indexOf('"', q1 + 1);
  if (q2 < 0) return "";
  return message.substring(q1 + 1, q2);
}

void handleCommand(const String& message) {
  touchMqtt();
  sessionActive = true;

  String status = extractStatus(message);
  if (status.length() == 0) {
    Serial.println("[MQTT] RX (no status field)");
    return;
  }

  if (status == "NO_FACE") {
    unsigned long now = millis();
    if (!isSearching || (now - lastNoFaceLog > 2000)) {
      lastNoFaceLog = now;
      Serial.println("[MQTT] NO_FACE -> search sweep");
    }
    isSearching = true;
  }
  else if (status == "MOVE_LEFT") {
    isSearching = false;
    Serial.printf("[MQTT] status=%s\n", status.c_str());
    moveServo(-TRACK_STEP_DEG);
  }
  else if (status == "MOVE_RIGHT") {
    isSearching = false;
    Serial.printf("[MQTT] status=%s\n", status.c_str());
    moveServo(TRACK_STEP_DEG);
  }
  else if (status == "CENTERED") {
    isSearching = false;
    detachServo();
    Serial.println("[MQTT] CENTERED - holding position");
  }
}

void callback(char* topic, byte* payload, unsigned int length) {
  unsigned int n = length;
  if (n >= sizeof(mqttPayload)) {
    n = sizeof(mqttPayload) - 1;
  }
  memcpy(mqttPayload, payload, n);
  mqttPayload[n] = '\0';
  handleCommand(String(mqttPayload));
}

void stopSession() {
  if (!sessionActive && !isSearching) {
    return;
  }
  sessionActive = false;
  isSearching = false;
  lastMqttTime = 0;
  detachServo();
  Serial.println("[SESSION] Vision node stopped - motor IDLE (holding position)");
}

bool sessionTimedOut(unsigned long now) {
  if (!sessionActive || lastMqttTime == 0) {
    return false;
  }
  if (now < lastMqttTime) {
    return false;
  }
  return (now - lastMqttTime) > SESSION_TIMEOUT_MS;
}

void reconnect() {
  if (client.connected()) {
    return;
  }
  Serial.print("MQTT connecting to ");
  Serial.print(MQTT_BROKER_IP);
  Serial.print("...");
  if (client.connect(CLIENT_ID)) {
    Serial.println(" connected");
    if (client.subscribe(TOPIC_MOVEMENT)) {
      Serial.printf("Subscribed: %s\n", TOPIC_MOVEMENT);
    } else {
      Serial.println("Subscribe FAILED");
    }
    drainMqtt();
  } else {
    Serial.printf(" failed (rc=%d)\n", client.state());
  }
}

void setup() {
  Serial.begin(115200);
  delay(100);
  Serial.println("\n=== BENAX Face Tracking Servo Controller ===");

  setup_wifi();

  client.setServer(MQTT_BROKER_IP, MQTT_PORT);
  client.setCallback(callback);
  client.setBufferSize(512);
  client.setKeepAlive(30);
  client.setSocketTimeout(15);

  Serial.printf("Servo on D5, center=%d (detached between pulses)\n", currentAngle);
  Serial.println("[SERVO] Idle until vision_node.py sends MQTT commands");

  reconnect();
}

void loop() {
  static unsigned long lastMqttRetry = 0;

  drainMqtt();

  unsigned long now = millis();

  if (!client.connected()) {
    if (now - lastMqttRetry > 3000) {
      lastMqttRetry = now;
      reconnect();
    }
    yield();
    return;
  }

  if (sessionTimedOut(now)) {
    stopSession();
  }

  if (sessionActive && isSearching) {
    if (now - lastSweepTime > SWEEP_INTERVAL_MS) {
      lastSweepTime = now;

      currentAngle += sweepStep;
      if (currentAngle >= SERVO_MAX_ANGLE) {
        currentAngle = SERVO_MAX_ANGLE;
        sweepStep = -SWEEP_STEP_DEG;
      } else if (currentAngle <= SERVO_MIN_ANGLE) {
        currentAngle = SERVO_MIN_ANGLE;
        sweepStep = SWEEP_STEP_DEG;
      }

      pulseServoAngle(currentAngle);

      static unsigned long lastSweepLog = 0;
      if (now - lastSweepLog > 1000) {
        lastSweepLog = now;
        Serial.printf("[SWEEP] angle=%d\n", currentAngle);
      }

      drainMqtt();
    }
  }

  static unsigned long lastHeartbeat = 0;
  if (now - lastHeartbeat > 5000) {
    lastHeartbeat = now;
    String heartbeat = "{\"node\":\"esp8266\",\"status\":\"ONLINE\",\"sessionActive\":";
    heartbeat += sessionActive ? "true" : "false";
    heartbeat += ",\"searching\":";
    heartbeat += isSearching ? "true" : "false";
    heartbeat += ",\"angle\":" + String(currentAngle) + "}";
    client.publish(TOPIC_HEARTBEAT, heartbeat.c_str());
    drainMqtt(4);
  }

  yield();
}
