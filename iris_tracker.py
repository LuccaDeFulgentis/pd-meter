"""Prototype: detect both irises with MediaPipe Face Landmarker and show
the distance between their centers in pixels.

Kept for reference; pd_meter.py builds on this.

Keys: Q/ESC quit.
"""
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

import config

MODEL_PATH = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

# The Face Landmarker model returns 478 points: 468 face-mesh points plus
# 5 per iris. Each iris is [center, then 4 points on its edge].
IRIS_A = [468, 469, 470, 471, 472]   # subject's right eye
IRIS_B = [473, 474, 475, 476, 477]   # subject's left eye


def ensure_model():
    """Download the model file once (about 3.6 MB) if it is not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def create_landmarker():
    # VIDEO mode: synchronous call per frame that also uses the previous
    # frame to track the face, which is steadier than IMAGE mode and
    # simpler than the async LIVE_STREAM mode.
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)


def open_camera():
    # CAP_DSHOW opens much faster than the default backend on Windows.
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {config.CAMERA_INDEX}.")
    # Ask for MJPG (compressed) frames. Many webcams only reach 10-15 FPS at
    # 1280x720 in their default uncompressed format because of USB bandwidth,
    # but 30 FPS in MJPG. Set it before the resolution: some drivers ignore
    # it otherwise. The camera may refuse; the printout below shows what it chose.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fmt = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
    print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, format {fmt}, "
          f"reported FPS {cap.get(cv2.CAP_PROP_FPS):.0f}")
    return cap


def iris_points(landmarks, indices, width, height):
    """Return the iris landmarks as an (5, 2) array of pixel coordinates.

    MediaPipe gives x and y normalized to 0..1 of the image size, so
    multiply by width and height to get pixels.
    """
    return np.array([(landmarks[i].x * width, landmarks[i].y * height) for i in indices])


def draw_iris(img, pts):
    center = pts[0]
    # Radius = mean distance from the center to the 4 edge points.
    radius = np.linalg.norm(pts[1:] - center, axis=1).mean()
    cv2.circle(img, tuple(np.round(center).astype(int)), int(round(radius)), (0, 255, 255), 1)
    cv2.circle(img, tuple(np.round(center).astype(int)), 2, (0, 0, 255), -1)


def draw_text(img, lines, color=(0, 255, 0)):
    for i, text in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    ensure_model()
    landmarker = create_landmarker()
    cap = open_camera()
    start = time.monotonic()
    last = start
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break
        h, w = frame.shape[:2]

        # MediaPipe expects RGB; OpenCV delivers BGR.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs a timestamp in ms that always increases.
        timestamp_ms = int((time.monotonic() - start) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # The frame is not mirrored, so the subject's right eye appears on
        # the left of the image. Mirroring would only change the display.
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            a = iris_points(lm, IRIS_A, w, h)
            b = iris_points(lm, IRIS_B, w, h)
            draw_iris(frame, a)
            draw_iris(frame, b)
            ca, cb = tuple(np.round(a[0]).astype(int)), tuple(np.round(b[0]).astype(int))
            cv2.line(frame, ca, cb, (255, 0, 255), 1)
            dist_px = np.linalg.norm(a[0] - b[0])
            lines = [f"Iris distance: {dist_px:.1f} px"]
            color = (0, 255, 0)
        else:
            lines = ["No face"]
            color = (0, 0, 255)

        # FPS, smoothed so the number is readable.
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now
        lines.append(f"FPS: {fps:.0f}")
        draw_text(frame, lines, color)

        cv2.imshow("iris tracker", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
