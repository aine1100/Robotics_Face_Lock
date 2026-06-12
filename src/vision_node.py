"""
vision_node.py
Vision Node for Distributed Vision-Control System.
Tracks enrolled speaker and publishes movement commands via MQTT.
Topic: vision/dragonfly/movement
"""

import time
import argparse
import base64
import cv2
import json
import numpy as np
import threading
try:
    import paho.mqtt.client as mqtt
except Exception as e:
    mqtt = None
    _MQTT_IMPORT_ERROR = e
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.haar_5pt import Haar5ptDetector
from src.recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
from src.face_locking import FaceLockSystem, LockState
from src.session_logger import SessionLogger
from src.camera import open_camera

DEFAULT_BROKER = "localhost"
PORT = 1883
TEAM_ID = "dragonfly"
TOPIC_MOVEMENT = f"vision/{TEAM_ID}/movement"
TOPIC_HEARTBEAT = f"vision/{TEAM_ID}/heartbeat"
TOPIC_PREVIEW = f"vision/{TEAM_ID}/preview"
PREVIEW_INTERVAL_S = 0.33  # ~3 fps — dashboard only, not sent to ESP
LOCK_SETTLE_FRAMES = 18   # hold CENTERED briefly after acquire (~0.6s) — stops sweep without jerking
TRACK_DEADBAND = 0.35     # center band — face must be clearly off-center to move
TRACK_CONFIRM_FRAMES = 8  # consecutive frames before MOVE_LEFT/RIGHT (filters detection jitter)
CX_SMOOTH_ALPHA = 0.25    # EMA on face X — dampens bbox wobble when user is still


def get_lan_ip() -> str:
    """Return this PC's LAN IP so vision node and ESP8266 use the same broker."""
    import socket

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def resolve_broker(explicit: str | None) -> str:
    if explicit and explicit != "localhost":
        return explicit
    # Local Mosquitto on this PC — ESP connects via LAN IP, vision via localhost (same broker).
    return "127.0.0.1"


def _draw_hud(vis, target_name: str, status: str, confidence: float, lock_state: LockState):
    lock_label = "LOCKED" if lock_state == LockState.LOCKED else "SEARCHING"
    lines = [
        f"SPEAKER: {target_name}",
        f"CONF: {confidence:.2f}",
        f"CMD: {status}",
        f"STATE: {lock_label}",
    ]
    y = vis.shape[0] - 20 - (len(lines) - 1) * 28
    for line in lines:
        cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        y += 28


class VisionNode:
    def __init__(self, broker, port, target_name):
        if mqtt is None:
            raise RuntimeError(
                f"paho-mqtt import failed: {_MQTT_IMPORT_ERROR}\n"
                "Install dependencies with: pip install -r requirements.txt"
            )

        self.session_logger = SessionLogger(
            speaker_id=target_name,
            broker=broker,
            mqtt_topic=TOPIC_MOVEMENT,
        )
        self.target_name = target_name

        self.client = mqtt.Client(client_id=f"{TEAM_ID}_vision_node")
        self.client.on_connect = self.on_connect
        self._mqtt_connected = threading.Event()
        self.client.connect(broker, port, 60)
        self.client.loop_start()
        if not self._mqtt_connected.wait(timeout=5.0):
            print("WARNING: MQTT broker did not connect within 5s")

        print("Initializing Face Recognition...")
        self.det = Haar5ptDetector(min_size=(70, 70))
        self.embedder = ArcFaceEmbedderONNX(input_size=(112, 112))

        db_path = Path(__file__).parent.parent / "data/db/face_db.npz"
        if not db_path.exists():
            print(f"ERROR: Face DB not found at {db_path}. Run enroll.py first!")
            sys.exit(1)

        db = load_db_npz(db_path)
        has_match = any(
            target_name.lower() in k.lower() or k.lower() in target_name.lower()
            for k in db.keys()
        )
        if not has_match:
            print(f"WARNING: Target '{target_name}' not in database. Available: {list(db.keys())}")

        self.matcher = FaceDBMatcher(db, dist_thresh=0.60)
        self.system = FaceLockSystem(
            target_name, self.matcher, self.det, session_logger=self.session_logger
        )

        self.running = True
        self.last_heartbeat = 0
        self.mqtt_topic = TOPIC_MOVEMENT
        self.snapshot_sent = False
        self._last_preview_time = 0.0
        self._locked_frames = 0
        self._last_speaker_confidence = 0.0
        self._prev_lock_state = LockState.SEARCHING
        self._cx_smooth: float | None = None
        self._track_left_streak = 0
        self._track_right_streak = 0
        self._mqtt_lock = threading.Lock()
        self._mqtt_state = {
            "status": "NO_FACE",
            "confidence": 0.0,
            "locked": False,
            "lock_state": "SEARCHING",
        }
        self._publisher_thread = threading.Thread(target=self._mqtt_publish_loop, daemon=True)
        self._publisher_thread.start()

    def on_connect(self, client, userdata, flags, rc):
        print(f"Connected to MQTT Broker with result code {rc}")
        if rc == 0:
            self._mqtt_connected.set()
        self.publish_heartbeat()

    def _reset_tracking_filters(self) -> None:
        self._cx_smooth = None
        self._track_left_streak = 0
        self._track_right_streak = 0

    def _tracking_status(self, cx_norm: float) -> str:
        """Motor command from smoothed face X with deadband + frame confirmation."""
        if self._locked_frames <= LOCK_SETTLE_FRAMES:
            self._track_left_streak = 0
            self._track_right_streak = 0
            return "CENTERED"

        if self._locked_frames == LOCK_SETTLE_FRAMES + 1:
            self._cx_smooth = cx_norm

        if self._cx_smooth is None:
            self._cx_smooth = cx_norm
        else:
            self._cx_smooth = CX_SMOOTH_ALPHA * cx_norm + (1.0 - CX_SMOOTH_ALPHA) * self._cx_smooth

        low = TRACK_DEADBAND
        high = 1.0 - TRACK_DEADBAND

        if self._cx_smooth < low:
            self._track_left_streak += 1
            self._track_right_streak = 0
        elif self._cx_smooth > high:
            self._track_right_streak += 1
            self._track_left_streak = 0
        else:
            self._track_left_streak = 0
            self._track_right_streak = 0
            return "CENTERED"

        if self._track_left_streak >= TRACK_CONFIRM_FRAMES:
            return "MOVE_LEFT"
        if self._track_right_streak >= TRACK_CONFIRM_FRAMES:
            return "MOVE_RIGHT"
        return "CENTERED"

    def _set_mqtt_state(self, status, confidence, locked, lock_state):
        with self._mqtt_lock:
            self._mqtt_state = {
                "status": status,
                "confidence": confidence,
                "locked": locked,
                "lock_state": lock_state,
            }

    def _mqtt_publish_loop(self):
        """Publish at 10 Hz so ESP session stays alive even when face inference is slow."""
        last_log = 0.0
        while self.running:
            with self._mqtt_lock:
                state = dict(self._mqtt_state)

            self.publish_movement(
                state["status"],
                confidence=state["confidence"],
                target=self.target_name,
                locked=state["locked"],
            )

            now = time.time()
            if now - last_log >= 2.0:
                last_log = now
                print(
                    f"MQTT keepalive: {state['status']} | conf={state['confidence']:.2f} | "
                    f"locked={state['locked']}"
                )

            if now - self.last_heartbeat > 5:
                self.publish_heartbeat()
                self.last_heartbeat = now

            time.sleep(0.1)

    def publish_movement(self, status, confidence=1.0, target=None, locked=False, face_image=None, actions=None):
        # Lightweight payload for ESP8266 (PubSubClient buffer is small).
        # Never send face images on the movement topic — they block the servo.
        payload = {
            "status": status,
            "confidence": confidence,
            "speaker_confidence": confidence,
            "target": target,
            "locked": locked,
            "timestamp": time.time(),
        }

        msg = json.dumps(payload)
        self.client.publish(self.mqtt_topic, msg)

    def publish_preview(
        self,
        face_crop: np.ndarray,
        status: str,
        confidence: float,
        locked: bool,
        lock_state: str,
    ) -> None:
        """Face snapshot for dashboard on a separate topic (keeps ESP movement payloads small)."""
        if face_crop is None or face_crop.size == 0:
            return

        now = time.time()
        if now - self._last_preview_time < PREVIEW_INTERVAL_S:
            return
        self._last_preview_time = now

        ok, buffer = cv2.imencode(".jpg", face_crop, [cv2.IMWRITE_JPEG_QUALITY, 65])
        if not ok:
            return

        payload = {
            "type": "preview",
            "target": self.target_name,
            "status": status,
            "confidence": confidence,
            "speaker_confidence": confidence,
            "locked": locked,
            "lock_state": lock_state,
            "face_image": base64.b64encode(buffer).decode("utf-8"),
            "timestamp": now,
        }
        self.client.publish(TOPIC_PREVIEW, json.dumps(payload))

    def publish_heartbeat(self):
        payload = {
            "node": "pc_vision",
            "status": "ONLINE",
            "timestamp": time.time(),
        }
        self.client.publish(TOPIC_HEARTBEAT, json.dumps(payload))

    def run(self):
        cap = open_camera()

        print(f"Vision Node Started. Tracking target: {self.system.target_name}")
        print(f"Publishing to {TOPIC_MOVEMENT}")
        print(f"Session logs: {self.session_logger.session_dir}")

        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                H, W = frame.shape[:2]

                vis, target_face, lock_state = self.system.process_frame(frame, self.embedder)

                status = "NO_FACE"
                face_crop = None

                if lock_state == LockState.SEARCHING:
                    status = "NO_FACE"
                    if self.snapshot_sent:
                        self.snapshot_sent = False
                        print("[UNLOCKED] Target lost - snapshot flag reset")

                    if self.system.last_faces:
                        f = self.system.last_faces[0]
                        x1, y1, x2, y2 = int(f.x1), int(f.y1), int(f.x2), int(f.y2)
                        pad = 20
                        x1 = max(0, x1 - pad)
                        y1 = max(0, y1 - pad)
                        x2 = min(W, x2 + pad)
                        y2 = min(H, y2 + pad)
                        face_crop = frame[y1:y2, x1:x2]
                elif lock_state == LockState.LOCKED:
                    if target_face:
                        self._locked_frames += 1
                        f = target_face
                        x1, y1, x2, y2 = int(f.x1), int(f.y1), int(f.x2), int(f.y2)
                        pad = 20
                        x1 = max(0, x1 - pad)
                        y1 = max(0, y1 - pad)
                        x2 = min(W, x2 + pad)
                        y2 = min(H, y2 + pad)
                        face_crop = frame[y1:y2, x1:x2]
                        if not self.snapshot_sent:
                            self.snapshot_sent = True
                            print("[CAMERA] Face locked - sending live stream")

                        cx = (f.x1 + f.x2) / 2.0
                        cx_norm = cx / W
                        status = self._tracking_status(cx_norm)
                    else:
                        # Brief drop — hold position, don't re-trigger ESP search sweep
                        status = "CENTERED"

                if self._prev_lock_state == LockState.LOCKED and lock_state == LockState.SEARCHING:
                    self._last_speaker_confidence = 0.0
                self._prev_lock_state = lock_state

                if lock_state == LockState.SEARCHING:
                    self._locked_frames = 0
                    self._reset_tracking_filters()

                sim = self.system.last_similarity
                if target_face is not None and sim > 0:
                    self._last_speaker_confidence = sim
                speaker_confidence = (
                    self._last_speaker_confidence
                    if lock_state == LockState.LOCKED
                    else sim
                )

                _draw_hud(vis, self.system.target_name, status, speaker_confidence, lock_state)

                lock_label = "LOCKED" if lock_state == LockState.LOCKED else "SEARCHING"
                is_locked = lock_state == LockState.LOCKED
                self._set_mqtt_state(status, speaker_confidence, is_locked, lock_label)

                self.session_logger.log_motor_command(
                    motor_command=status,
                    confidence=speaker_confidence,
                    locked=is_locked,
                    lock_state=lock_label,
                )

                if face_crop is not None and lock_state == LockState.LOCKED:
                    self.publish_preview(
                        face_crop,
                        status,
                        speaker_confidence,
                        locked=True,
                        lock_state=lock_label,
                    )

                cv2.imshow("Vision Node (Locked)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            self.running = False
            self._publisher_thread.join(timeout=1.0)
            cap.release()
            cv2.destroyAllWindows()
            self.client.loop_stop()
            self.session_logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--broker",
        type=str,
        default=DEFAULT_BROKER,
        help="MQTT broker address (default: LAN IP so ESP8266 receives commands)",
    )
    parser.add_argument("--name", type=str, default="andrew", help="Target name to lock onto")
    args = parser.parse_args()

    broker = resolve_broker(args.broker if args.broker != DEFAULT_BROKER else None)
    print(f"MQTT broker: {broker}  |  topic: {TOPIC_MOVEMENT}")

    node = VisionNode(broker, PORT, args.name)
    node.run()
