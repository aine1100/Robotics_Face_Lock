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

// Stop motor if no command from vision_node.py for this long
const unsigned long SESSION_TIMEOUT_MS = 8000;

Servo myServo;
const int SERVO_PIN = D5;

const int SERVO_MIN_ANGLE = 0;
const int SERVO_MAX_ANGLE = 180;
const int TRACK_STEP_DEG  = 3;
const int SWEEP_STEP_DEG  = 2;

int currentAngle = 90;

bool sessionActive = false;   // true only while vision node is publishing
bool isSearching = false;     // true only on NO_FACE during active session
unsigned long lastSweepTime = 0;
unsigned long lastMqttCommandTime = 0;
int sweepStep = SWEEP_STEP_DEG;

WiFiClient espClient;
PubSubClient client(espClient);

void setup_wifi() {
  delay(10);
  Serial.println();
  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  delay(100);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  const unsigned long WIFI_TIMEOUT_MS = 30000;
  unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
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

  // Servo PWM timers can starve WiFi — keep radio fully awake.
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
}

void moveServo(int delta) {
  currentAngle += delta;
  if (currentAngle < SERVO_MIN_ANGLE) currentAngle = SERVO_MIN_ANGLE;
  if (currentAngle > SERVO_MAX_ANGLE) currentAngle = SERVO_MAX_ANGLE;
  myServo.write(currentAngle);
  Serial.printf("[SERVO] angle=%d\n", currentAngle);
  yield();
}

String extractStatus(const String& message) {
  int key = message.indexOf("\"status\"");
  if (key < 0) {
    return "";
  }
  int colon = message.indexOf(':', key);
  if (colon < 0) {
    return "";
  }
  int q1 = message.indexOf('"', colon + 1);
  if (q1 < 0) {
    return "";
  }
  int q2 = message.indexOf('"', q1 + 1);
  if (q2 < 0) {
    return "";
  }
  return message.substring(q1 + 1, q2);
}

void handleCommand(const String& message) {
  lastMqttCommandTime = millis();
  sessionActive = true;

  String status = extractStatus(message);
  if (status.length() == 0) {
    return;
  }

  if (status == "NO_FACE") {
    if (!isSearching) {
      Serial.println("[SERVO] NO_FACE - search sweep (vision node active)");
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
    Serial.println("[SERVO] CENTERED - holding position");
  }
}

void callback(char* topic, byte* payload, unsigned int length) {
  String message = "";
  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }
  handleCommand(message);
}

void stopSession() {
  if (!sessionActive && !isSearching) {
    return;
  }
  sessionActive = false;
  isSearching = false;
  Serial.println("[SESSION] Vision node stopped - motor IDLE (holding position)");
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
    client.subscribe(TOPIC_MOVEMENT);
    Serial.printf("Subscribed: %s\n", TOPIC_MOVEMENT);
  } else {
    Serial.printf(" failed (rc=%d)\n", client.state());
  }
}

void setup() {
  Serial.begin(115200);
  Serial.println("\n=== BENAX Face Tracking Servo Controller ===");

  myServo.attach(SERVO_PIN);
  myServo.write(currentAngle);
  Serial.printf("Servo on D5, center=%d\n", currentAngle);
  Serial.println("[SERVO] Idle until vision_node.py sends MQTT commands");

  setup_wifi();
  client.setServer(MQTT_BROKER_IP, MQTT_PORT);
  client.setCallback(callback);
  client.setBufferSize(1024);
  client.setKeepAlive(30);
}

void loop() {
  unsigned long now = millis();
  static unsigned long lastMqttRetry = 0;

  // Always service MQTT first — especially during servo sweep.
  if (client.connected()) {
    client.loop();
  } else if (now - lastMqttRetry > 5000) {
    lastMqttRetry = now;
    reconnect();
  }

  // Vision node publishes every ~100ms; if silent for 8s, session is over
  if (sessionActive && lastMqttCommandTime > 0 &&
      (now - lastMqttCommandTime > SESSION_TIMEOUT_MS)) {
    stopSession();
  }

  // Search sweep ONLY while vision node is running AND sending NO_FACE
  if (sessionActive && isSearching) {
    if (now - lastSweepTime > 50) {
      lastSweepTime = now;
      currentAngle += sweepStep;

      if (currentAngle >= SERVO_MAX_ANGLE) {
        currentAngle = SERVO_MAX_ANGLE;
        sweepStep = -SWEEP_STEP_DEG;
      } else if (currentAngle <= SERVO_MIN_ANGLE) {
        currentAngle = SERVO_MIN_ANGLE;
        sweepStep = SWEEP_STEP_DEG;
      }
      myServo.write(currentAngle);

      static unsigned long lastSweepLog = 0;
      if (now - lastSweepLog > 1000) {
        lastSweepLog = now;
        Serial.printf("[SWEEP] angle=%d\n", currentAngle);
      }

      // Servo PWM can block WiFi — yield and drain MQTT after each move.
      for (int i = 0; i < 8; i++) {
        yield();
        if (client.connected()) {
          client.loop();
        }
      }
    }
  }

  static unsigned long lastHeartbeat = 0;
  if (client.connected() && (now - lastHeartbeat > 5000)) {
    lastHeartbeat = now;
    String heartbeat = "{\"node\":\"esp8266\",\"status\":\"ONLINE\",\"sessionActive\":";
    heartbeat += sessionActive ? "true" : "false";
    heartbeat += ",\"angle\":" + String(currentAngle) + "}";
    client.publish(TOPIC_HEARTBEAT, heartbeat.c_str());
  }
}
