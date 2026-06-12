# src/haar_5pt.py
"""
Haar face detection + practical 5-point landmarks (MediaPipe Face Landmarker).
Pipeline:
- Prefer MediaPipe Face Landmarker (Tasks API) on the full frame for accurate 5pt.
- Fall back to legacy FaceMesh if available.
- Fall back to Haar + estimated 5pt only as last resort.
Run:
python -m src.haar_5pt
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

_MODEL_DIR = Path(__file__).parent.parent / "models"
_LANDMARKER_MODEL = _MODEL_DIR / "face_landmarker.task"
_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

_MP_IMPORT_ERROR = None
try:
    import mediapipe as mp
except Exception as e:
    mp = None
    _MP_IMPORT_ERROR = e


# -------------------------
# Data
# -------------------------
@dataclass
class FaceKpsBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    kps: np.ndarray
    # (5,2) float32


# -------------------------
# Helpers
# -------------------------
def _estimate_norm_5pt(
    kps_5x2: np.ndarray,
    out_size: Tuple[int, int] = (112, 112),
) -> np.ndarray:
    """
    Build 2x3 affine matrix that maps your 5pts to ArcFace-style template.
    kps order must be: [Leye, Reye, Nose, Lmouth, Rmouth]
    """
    k = kps_5x2.astype(np.float32)

    # ArcFace 112x112 template (InsightFace standard)
    dst = np.array(
        [
            [38.2946, 51.6963],  # left eye
            [73.5318, 51.5014],  # right eye
            [56.0252, 71.7366],  # nose
            [41.5493, 92.3655],  # left mouth
            [70.7299, 92.2041],  # right mouth
        ],
        dtype=np.float32,
    )

    out_w, out_h = int(out_size[0]), int(out_size[1])

    if (out_w, out_h) != (112, 112):
        sx = out_w / 112.0
        sy = out_h / 112.0
        dst = dst * np.array([sx, sy], dtype=np.float32)

    M, _ = cv2.estimateAffinePartial2D(k, dst, method=cv2.LMEDS)
    if M is None:
        M = cv2.getAffineTransform(
            np.array([k[0], k[1], k[2]], dtype=np.float32),
            np.array([dst[0], dst[1], dst[2]], dtype=np.float32),
        )

    return M.astype(np.float32)


def align_face_5pt(
    frame_bgr: np.ndarray,
    kps_5x2: np.ndarray,
    out_size: Tuple[int, int] = (112, 112),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (aligned_bgr, M)
    """
    M = _estimate_norm_5pt(kps_5x2, out_size=out_size)
    out_w, out_h = int(out_size[0]), int(out_size[1])

    aligned = cv2.warpAffine(
        frame_bgr,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return aligned, M


def _clip_box_xyxy(b: np.ndarray, W: int, H: int) -> np.ndarray:
    bb = b.astype(np.float32).copy()
    bb[0] = np.clip(bb[0], 0, W - 1)
    bb[1] = np.clip(bb[1], 0, H - 1)
    bb[2] = np.clip(bb[2], 0, W - 1)
    bb[3] = np.clip(bb[3], 0, H - 1)
    return bb


def _bbox_from_5pt(
    kps: np.ndarray,
    pad_x: float = 0.55,
    pad_y_top: float = 0.85,
    pad_y_bot: float = 1.15,
) -> np.ndarray:
    """
    Build a face bbox from 5 keypoints with asymmetric padding.
    """
    k = kps.astype(np.float32)

    x_min = float(np.min(k[:, 0]))
    x_max = float(np.max(k[:, 0]))
    y_min = float(np.min(k[:, 1]))
    y_max = float(np.max(k[:, 1]))

    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)

    x1 = x_min - pad_x * w
    x2 = x_max + pad_x * w
    y1 = y_min - pad_y_top * h
    y2 = y_max + pad_y_bot * h

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _approx_5pt_from_haar_box(x: int, y: int, w: int, h: int) -> np.ndarray:
    """
    Approximate 5 keypoints from a Haar face box when FaceMesh is unavailable.
    """
    x = float(x)
    y = float(y)
    w = float(w)
    h = float(h)
    return np.array(
        [
            [x + 0.32 * w, y + 0.40 * h],  # left eye
            [x + 0.68 * w, y + 0.40 * h],  # right eye
            [x + 0.50 * w, y + 0.58 * h],  # nose tip
            [x + 0.38 * w, y + 0.74 * h],  # left mouth
            [x + 0.62 * w, y + 0.74 * h],  # right mouth
        ],
        dtype=np.float32,
    )


def _ema(prev: Optional[np.ndarray], cur: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None:
        return cur.astype(np.float32)
    return (alpha * prev + (1.0 - alpha) * cur).astype(np.float32)


def _kps_span_ok(kps: np.ndarray, min_eye_dist: float = 12.0) -> bool:
    """
    Quick sanity filter on 5pt geometry
    """
    k = kps.astype(np.float32)
    le, re, no, lm, rm = k

    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < min_eye_dist:
        return False

    if not (lm[1] > no[1] and rm[1] > no[1]):
        return False

    return True


def _normalize_kps_order(kps: np.ndarray) -> np.ndarray:
    kps = kps.astype(np.float32).copy()
    if kps[0, 0] > kps[1, 0]:
        kps[[0, 1]] = kps[[1, 0]]
    if kps[3, 0] > kps[4, 0]:
        kps[[3, 4]] = kps[[4, 3]]
    return kps


def _landmarks_to_kps5(lm_list, W: int, H: int, idxs: List[int]) -> np.ndarray:
    pts = [[lm_list[i].x * W, lm_list[i].y * H] for i in idxs]
    return _normalize_kps_order(np.array(pts, dtype=np.float32))


def _ensure_landmarker_model() -> Path:
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if _LANDMARKER_MODEL.exists() and _LANDMARKER_MODEL.stat().st_size > 0:
        return _LANDMARKER_MODEL
    print(f"[haar_5pt] Downloading Face Landmarker model to {_LANDMARKER_MODEL} ...")
    urllib.request.urlretrieve(_LANDMARKER_URL, _LANDMARKER_MODEL)
    return _LANDMARKER_MODEL


class _LandmarkPoint:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class _LegacyMeshResults:
    def __init__(self, multi_face_landmarks: List[Any]):
        self.multi_face_landmarks = multi_face_landmarks


class _FaceLandmarkerBackend:
    """MediaPipe Tasks API adapter (mediapipe >= 0.10.31)."""

    def __init__(self, max_num_faces: int = 10):
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        model_path = _ensure_landmarker_model()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0
        self.IDX_LEFT_EYE = 33
        self.IDX_RIGHT_EYE = 263
        self.IDX_NOSE_TIP = 1
        self.IDX_MOUTH_LEFT = 61
        self.IDX_MOUTH_RIGHT = 291

    def process(self, rgb: np.ndarray) -> Optional[_LegacyMeshResults]:
        self._timestamp_ms += 33
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)
        if not result.face_landmarks:
            return None

        wrapped = []
        for face in result.face_landmarks:
            wrapped.append(
                type("FaceLandmarks", (), {"landmark": [_LandmarkPoint(p.x, p.y, p.z) for p in face]})()
            )
        return _LegacyMeshResults(wrapped)

    def close(self) -> None:
        self._landmarker.close()


def _create_face_mesh_backend(max_num_faces: int = 10, debug: bool = False):
    if mp is None:
        if debug and _MP_IMPORT_ERROR is not None:
            print(f"[haar_5pt] mediapipe import failed: {_MP_IMPORT_ERROR}")
        return None

    try:
        from mediapipe import solutions as mp_solutions  # type: ignore[attr-defined]
        if not hasattr(mp, "solutions"):
            mp.solutions = mp_solutions  # type: ignore[assignment]
        backend = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        if debug:
            print("[haar_5pt] Using legacy MediaPipe FaceMesh")
        return backend
    except Exception:
        pass

    try:
        backend = _FaceLandmarkerBackend(max_num_faces=max_num_faces)
        if debug:
            print("[haar_5pt] Using MediaPipe Face Landmarker (Tasks API)")
        return backend
    except Exception as e:
        if debug:
            print(f"[haar_5pt] Face Landmarker unavailable: {e}")
        return None


def _faces_from_mesh_backend(
    backend,
    frame_bgr: np.ndarray,
    idxs: List[int],
    max_faces: int,
    min_eye_dist: float = 10.0,
) -> Tuple[List[FaceKpsBox], Optional[Any]]:
    H, W = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = backend.process(rgb)
    if res is None or not res.multi_face_landmarks:
        return [], None

    results: List[FaceKpsBox] = []
    for lm_list in res.multi_face_landmarks:
        kps = _landmarks_to_kps5(lm_list.landmark, W, H, idxs)
        if not _kps_span_ok(kps, min_eye_dist=min_eye_dist):
            continue

        box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
        box = _clip_box_xyxy(box, W, H)
        x1, y1, x2, y2 = box.tolist()
        results.append(
            FaceKpsBox(
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
                score=1.0,
                kps=kps,
            )
        )

    results.sort(key=lambda f: (f.x2 - f.x1) * (f.y2 - f.y1), reverse=True)
    return results[:max_faces], res


# -------------------------
# Detector
# -------------------------
class Haar5ptDetector:
    def __init__(
        self,
        haar_xml: Optional[str] = None,
        min_size: Tuple[int, int] = (60, 60),
        smooth_alpha: float = 0.80,
        debug: bool = True,
    ):
        self.debug = bool(debug)
        self.min_size = tuple(map(int, min_size))
        self.smooth_alpha = float(smooth_alpha)

        if haar_xml is None:
            haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        self.face_cascade = cv2.CascadeClassifier(haar_xml)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {haar_xml}")

        self.mp_face_mesh = _create_face_mesh_backend(max_num_faces=10, debug=self.debug)

        self.IDX_LEFT_EYE = 33
        self.IDX_RIGHT_EYE = 263
        self.IDX_NOSE_TIP = 1
        self.IDX_MOUTH_LEFT = 61
        self.IDX_MOUTH_RIGHT = 291
        self._landmark_idxs = [
            self.IDX_LEFT_EYE,
            self.IDX_RIGHT_EYE,
            self.IDX_NOSE_TIP,
            self.IDX_MOUTH_LEFT,
            self.IDX_MOUTH_RIGHT,
        ]

        if self.mp_face_mesh is None and self.debug:
            print(
                "[haar_5pt] MediaPipe landmarks unavailable; "
                "falling back to Haar-only 5pt estimation (less accurate)."
            )

        self._prev_box: Optional[np.ndarray] = None
        self._prev_kps: Optional[np.ndarray] = None

    def _haar_faces(self, gray: np.ndarray) -> np.ndarray:
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=self.min_size,
        )

        if faces is None or len(faces) == 0:
            return np.zeros((0, 4), dtype=np.int32)

        return faces.astype(np.int32)

    def _facemesh_5pt(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self.mp_face_mesh is None:
            return None
        faces, _ = _faces_from_mesh_backend(
            self.mp_face_mesh,
            frame_bgr,
            self._landmark_idxs,
            max_faces=1,
            min_eye_dist=10.0,
        )
        if not faces:
            return None
        return faces[0].kps

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 1) -> List[FaceKpsBox]:
        H, W = frame_bgr.shape[:2]

        if self.mp_face_mesh is not None:
            faces, _ = _faces_from_mesh_backend(
                self.mp_face_mesh,
                frame_bgr,
                self._landmark_idxs,
                max_faces=max_faces,
                min_eye_dist=10.0,
            )
            if not faces:
                return []

            if len(faces) == 1:
                f = faces[0]
                box_s = _ema(self._prev_box, np.array([f.x1, f.y1, f.x2, f.y2], dtype=np.float32), self.smooth_alpha)
                kps_s = _ema(self._prev_kps, f.kps, self.smooth_alpha)
                self._prev_box = box_s.copy()
                self._prev_kps = kps_s.copy()
                return [
                    FaceKpsBox(
                        x1=int(round(box_s[0])),
                        y1=int(round(box_s[1])),
                        x2=int(round(box_s[2])),
                        y2=int(round(box_s[3])),
                        score=f.score,
                        kps=kps_s.astype(np.float32),
                    )
                ]
            return faces

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        haar_faces = self._haar_faces(gray)
        if haar_faces.shape[0] == 0:
            return []

        areas = haar_faces[:, 2] * haar_faces[:, 3]
        i = int(np.argmax(areas))
        x, y, w, h = haar_faces[i].tolist()
        kps = _approx_5pt_from_haar_box(x, y, w, h)

        if not _kps_span_ok(kps, min_eye_dist=max(10.0, 0.18 * w)):
            if self.debug:
                print("[haar_5pt] 5pt geometry sanity failed -> reject")
            return []

        box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
        box = _clip_box_xyxy(box, W, H)

        box_s = _ema(self._prev_box, box, self.smooth_alpha)
        kps_s = _ema(self._prev_kps, kps, self.smooth_alpha)

        self._prev_box = box_s.copy()
        self._prev_kps = kps_s.copy()

        x1, y1, x2, y2 = box_s.tolist()
        return [
            FaceKpsBox(
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
                score=1.0,
                kps=kps_s.astype(np.float32),
            )
        ][:max_faces]

    def detect_with_mesh(self, frame_bgr: np.ndarray, max_faces: int = 1) -> Tuple[List[FaceKpsBox], Optional[any]]:
        if self.mp_face_mesh is not None:
            return _faces_from_mesh_backend(
                self.mp_face_mesh,
                frame_bgr,
                self._landmark_idxs,
                max_faces=max_faces,
                min_eye_dist=10.0,
            )

        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        haar_faces = self._haar_faces(gray)
        if haar_faces.shape[0] == 0:
            return [], None

        areas = haar_faces[:, 2] * haar_faces[:, 3]
        order = np.argsort(areas)[::-1]
        haar_faces = haar_faces[order][:max_faces]
        results = []
        for x, y, w, h in haar_faces:
            kps = _approx_5pt_from_haar_box(int(x), int(y), int(w), int(h))
            box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
            box = _clip_box_xyxy(box, W, H)
            x1, y1, x2, y2 = box.tolist()
            results.append(
                FaceKpsBox(
                    x1=int(round(x1)),
                    y1=int(round(y1)),
                    x2=int(round(x2)),
                    y2=int(round(y2)),
                    score=1.0,
                    kps=kps.astype(np.float32),
                )
            )
        return results, None


# -------------------------
# Demo
# -------------------------
def main():
    from .camera import open_camera

    cap = open_camera(1)

    det = Haar5ptDetector(
        min_size=(70, 70),
        smooth_alpha=0.80,
        debug=True,
    )

    print("Haar + 5pt (FaceMesh) test. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        faces = det.detect(frame, max_faces=1)
        vis = frame.copy()

        if faces:
            f = faces[0]
            cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), (0, 255, 0), 2)

            for x, y in f.kps.astype(int):
                cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 0), -1)

            cv2.putText(
                vis,
                "OK",
                (f.x1, max(0, f.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                vis,
                "no face",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

        cv2.imshow("haar_5pt", vis)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
