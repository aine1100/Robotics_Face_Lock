"""
session_logger.py
Structured operational logging for exam evidence.

Writes under logs/sessions/<timestamp>_<speaker>/
  - motor_commands.csv  speaker, confidence, motor command, lock state
  - actions.txt         lock events, blinks, smiles (from face locking)
  - session_info.json   session metadata (written on close)
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Optional


LOGS_ROOT = Path(__file__).parent.parent / "logs" / "sessions"


class SessionLogger:
    MOTOR_FIELDS = [
        "timestamp",
        "iso_time",
        "speaker_id",
        "speaker_confidence",
        "motor_command",
        "locked",
        "lock_state",
    ]

    def __init__(self, speaker_id: str, broker: str = "localhost", mqtt_topic: str = ""):
        self.speaker_id = speaker_id
        self.broker = broker
        self.mqtt_topic = mqtt_topic
        self.started_at = time.time()

        safe_name = "".join(c for c in speaker_id if c.isalnum() or c in "-_") or "speaker"
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.session_dir = LOGS_ROOT / f"{ts}_{safe_name}"
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.motor_csv = self.session_dir / "motor_commands.csv"
        self.actions_txt = self.session_dir / "actions.txt"
        self.session_info = self.session_dir / "session_info.json"

        self._motor_file = open(self.motor_csv, "w", newline="", encoding="utf-8")
        self._motor_writer = csv.DictWriter(self._motor_file, fieldnames=self.MOTOR_FIELDS)
        self._motor_writer.writeheader()
        self._motor_file.flush()

        self._last_logged_command: Optional[str] = None
        self._last_logged_confidence: Optional[float] = None
        self._last_log_time = 0.0
        self._motor_row_count = 0
        self._action_count = 0

        print(f"[SessionLogger] Logging to {self.session_dir}")

    @property
    def actions_path(self) -> Path:
        return self.actions_txt

    def log_action(self, action_type: str, details: str) -> None:
        now = time.time()
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))} | {action_type} | {details}\n"
        with open(self.actions_txt, "a", encoding="utf-8") as f:
            f.write(line)
        self._action_count += 1

    def log_motor_command(
        self,
        motor_command: str,
        confidence: float,
        locked: bool,
        lock_state: str,
        *,
        force: bool = False,
    ) -> bool:
        """
        Log motor command on status change or every 5 s while running.
        Returns True if a row was written.
        """
        now = time.time()
        changed = motor_command != self._last_logged_command
        conf_changed = (
            self._last_logged_confidence is None
            or abs(confidence - self._last_logged_confidence) >= 0.05
        )
        periodic = (now - self._last_log_time) >= 5.0

        if not force and not changed and not conf_changed and not periodic:
            return False

        row = {
            "timestamp": f"{now:.3f}",
            "iso_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "speaker_id": self.speaker_id,
            "speaker_confidence": f"{confidence:.4f}",
            "motor_command": motor_command,
            "locked": str(locked).lower(),
            "lock_state": lock_state,
        }
        self._motor_writer.writerow(row)
        self._motor_file.flush()

        self._last_logged_command = motor_command
        self._last_logged_confidence = confidence
        self._last_log_time = now
        self._motor_row_count += 1
        return True

    def close(self) -> None:
        if self._motor_file.closed:
            return

        self._motor_file.close()
        ended_at = time.time()
        info = {
            "speaker_id": self.speaker_id,
            "broker": self.broker,
            "mqtt_topic": self.mqtt_topic,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started_at)),
            "ended_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ended_at)),
            "duration_seconds": round(ended_at - self.started_at, 1),
            "motor_command_rows": self._motor_row_count,
            "action_rows": self._action_count,
            "session_dir": str(self.session_dir),
        }
        self.session_info.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[SessionLogger] Session saved: {self.session_dir}")
