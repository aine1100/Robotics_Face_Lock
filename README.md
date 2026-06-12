# Face Recognition with ArcFace ONNX — Single-Speaker Camera Tracking

AI-powered camera control system that locks onto one enrolled speaker, tracks them in real time, and drives a servo via MQTT.

## System Architecture

```
USB Camera → Python Vision Node → Mosquitto (localhost:1883) → ESP8266 → Servo
                                      ↓
                              Node Backend → Web Dashboard
```


| Component       | Role                                      | Default                     |
| --------------- | ----------------------------------------- | --------------------------- |
| **Vision Node** | Face detect, speaker lock, motor commands | `python src/vision_node.py` |
| **Mosquitto**   | MQTT broker                               | `localhost:1883`            |
| **Backend**     | MQTT → WebSocket relay + dashboard        | `http://localhost:8080`     |
| **ESP8266**     | Servo control from MQTT                   | `vision/dragonfly/movement` |


## Pipeline Flow

```mermaid
flowchart LR
    A[Camera] --> B[Detect Faces]
    B --> C[ArcFace Embed]
    C --> D{Match Enrolled Speaker?}
    D -->|No| E[Ignore Others]
    D -->|Yes| F[Speaker Lock]
    F --> G[Track Face Center]
    G --> H{Position Error}
    H -->|Left| I[MOVE_LEFT]
    H -->|Right| J[MOVE_RIGHT]
    H -->|Center| K[CENTERED]
    D -->|Lost| L[NO_FACE / Search]
    I --> M[MQTT]
    J --> M
    K --> M
    L --> M
    M --> N[ESP8266 Servo]
    M --> O[Session CSV Logs]
    M --> P[Dashboard]
```



## Project Structure

```
face-mqtt-servo-v2/
├── src/
│   ├── vision_node.py      # Main tracking + MQTT publisher
│   ├── face_locking.py     # Single-identity speaker lock
│   ├── session_logger.py   # Structured exam evidence logs
│   ├── enroll.py           # Speaker enrollment
│   └── recognize.py        # ArcFace recognition
├── backend/                # MQTT → WebSocket relay
├── dashboard/              # Live web UI
├── esp8266/vision_servo/   # Arduino firmware (ESP8266)
├── logs/sessions/          # Runtime session logs (auto-created)
├── data/db/                # Enrolled face database
└── models/                 # embedder_arcface.onnx
```

## Quick Start (Fully Local)

### 1. Install dependencies

```bash
pip install -r requirements.txt
cd backend && npm install && cd ..
```

### 2. Enroll the speaker (one-time)

```bash
python -m src.enroll
```

Enter your name when prompted, capture ~15 samples (SPACE), then press `s` to save.

### 3. Start Mosquitto

**Important (Windows):** If the Mosquitto Windows service is already running, stop it first so you do not end up with two brokers on port 1883 (vision node and ESP would talk to different brokers):

```powershell
net stop mosquitto
mosquitto -c mosquitto.conf -v
```

The vision node defaults to your PC **LAN IP** (same address as `MQTT_BROKER_IP` in the Arduino sketch). Verify with `ipconfig`.

### 4. Start backend (Terminal 2)

```bash
cd backend
npm start
```

Dashboard: **[http://localhost:8080](http://localhost:8080)**

### 5. Start vision node (Terminal 3)

```bash
python src/vision_node.py --name YOUR_NAME
```

Use the same name you enrolled with (e.g. `aine`).

### 6. Flash ESP8266 (optional hardware)

1. Open `esp8266/vision_servo/vision_servo.ino` in Arduino IDE
2. Set `WIFI_SSID`, `WIFI_PASSWORD`, and `MQTT_BROKER_IP` (your PC's LAN IP)
3. Upload to ESP8266
4. Wire servo: **D5 (GPIO14)** → signal, **VIN/GND** → power

## MQTT Topics


| Topic                        | Payload                                                                                                       |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `vision/dragonfly/movement`  | `{ "status": "MOVE_LEFT|MOVE_RIGHT|CENTERED|NO_FACE", "confidence": 0.71, "target": "aine", "locked": true }` |
| `vision/dragonfly/heartbeat` | `{ "node": "pc_vision", "status": "ONLINE" }`                                                                 |


## Session Logging (Exam Evidence)

Each vision node run creates a folder under `logs/sessions/`:

```
logs/sessions/20260612_143001_aine/
├── motor_commands.csv   # speaker, confidence, motor command, lock state, timestamps
├── actions.txt          # LOCK_ACQUIRED, LOCK_LOST, blinks, smiles
└── session_info.json    # session summary (written on exit)
```

**motor_commands.csv columns:** `timestamp`, `iso_time`, `speaker_id`, `confidence`, `motor_command`, `locked`, `lock_state`

Logs are written on command change and every 5 seconds while running. Press `q` in the vision window to end the session and save `session_info.json`.

## Hardware Wiring (ESP8266)


| ESP8266     | Servo                                                    |
| ----------- | -------------------------------------------------------- |
| D5 (GPIO14) | Signal (orange)                                          |
| VIN (5V)    | Power (red) — use external supply for high-torque servos |
| GND         | Ground (brown)                                           |


## Validation Scenarios


| Scenario                        | Expected behavior                                              |
| ------------------------------- | -------------------------------------------------------------- |
| Multiple faces in frame         | Only enrolled speaker is locked; others labeled Unknown        |
| Speaker moves left/right        | `MOVE_LEFT` / `MOVE_RIGHT` published; servo follows            |
| Speaker centered                | `CENTERED`; servo holds position                               |
| Speaker occluded / leaves frame | `NO_FACE`; servo enters search sweep; re-acquires same speaker |
| Session evidence                | CSV + actions log in `logs/sessions/`                          |


## Face Locking

1. **Search** — scans for the enrolled speaker
2. **Lock** — tracks only that identity, ignores all others
3. **Re-acquire** — if lost briefly, holds position; if lost >10 frames, returns to search

OpenCV overlay shows: `SPEAKER`, `CONF`, `CMD`, `STATE` in real time