# src/camera.py
"""
Camera helpers for Windows USB webcams.

On Windows, the default OpenCV backend (MSMF) often opens the Wed Camera
but returns black frames. DirectShow (CAP_DSHOW) fixes this.
"""
from __future__ import annotations

import sys
from typing import Iterable, List, Optional

import cv2

DEFAULT_CAMERA_INDEX = 1
DEFAULT_CAMERA_INDICES = (1, 2, 3)


def _try_open(index: int) -> Optional[cv2.VideoCapture]:
    backends: List[int] = []
    if sys.platform == "win32":
        backends.append(cv2.CAP_DSHOW)
    backends.append(0)  # default fallback

    for backend in backends:
        cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return None


def _warmup(cap: cv2.VideoCapture, frames: int = 10) -> None:
    for _ in range(frames):
        cap.read()


def open_camera(
    index: Optional[int] = None,
    indices: Iterable[int] = DEFAULT_CAMERA_INDICES,
    warmup_frames: int = 10,
) -> cv2.VideoCapture:
    """
    Open a camera by index or try a list of indices.
    Returns an opened VideoCapture or raises RuntimeError.
    """
    if index is not None:
        cap = _try_open(index)
        if cap is None:
            raise RuntimeError(f"Failed to open camera index {index}.")
        _warmup(cap, warmup_frames)
        print(f"[camera] Using index {index} (DirectShow on Windows)")
        return cap

    tried = list(indices)
    for idx in tried:
        cap = _try_open(idx)
        if cap is not None:
            _warmup(cap, warmup_frames)
            print(f"[camera] Using index {idx} (DirectShow on Windows)")
            return cap

    raise RuntimeError(f"Failed to open camera. Tried indices: {tried}")


def main():
    cap = open_camera(DEFAULT_CAMERA_INDEX)

    print("Camera test. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame.")
            break

        if frame.mean() < 2:
            cv2.putText(
                frame,
                "BLACK FRAME - close other apps using the camera",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        cv2.imshow("Camera Test", frame)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
