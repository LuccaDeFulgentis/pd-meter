"""Live pupillary distance (PD) in mm, using an ArUco marker for scale.

Builds on iris_tracker.py. Hold the marker flat on the forehead, centered
between the eyebrows, and look past the camera at a point 6 m or more away.

Two scale methods are shown side by side:
  marker: mm/px from the ArUco marker's measured side length
  iris:   mm/px assuming an average iris diameter (config.IRIS_DIAMETER_MM)

Keys:
  M      take a measurement (config.MEASURE_SECONDS) and save it to the CSV
  D      toggle marker debug view
  S      save the raw frame to debug/ (shows your face: keep it local)
  Q/ESC  quit

Usage: python pd_meter.py --subject S01 --glasses n --lighting normal
(anything left out is asked for at startup)
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

import config
from iris_tracker import (IRIS_A, IRIS_B, create_landmarker, draw_iris,
                          ensure_model, iris_points, open_camera)

GREEN = (0, 255, 0)
RED = (0, 0, 255)


def load_calibration():
    try:
        data = np.load(config.CALIB_FILE)
    except FileNotFoundError:
        sys.exit(f"{config.CALIB_FILE} not found. Run calibrate.py first.")
    size = tuple(int(v) for v in data["image_size"])
    return data["camera_matrix"], data["dist_coeffs"], size


def undistort(points, camera_matrix, dist_coeffs):
    """Map raw pixel positions to where a distortion-free lens would put them.

    Design choice: MediaPipe and ArUco run on the raw frame, and only the
    few points we measure with are corrected. That is cheaper than
    undistorting every whole frame and avoids blurring the image by
    resampling it. P=camera_matrix keeps the result in pixels (without it,
    undistortPoints returns normalized camera coordinates).
    """
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, camera_matrix, dist_coeffs,
                               P=camera_matrix).reshape(-1, 2)


def create_marker_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.MARKER_DICT))
    params = cv2.aruco.DetectorParameters()
    # Refine the marker corners to sub-pixel accuracy. The scale comes
    # straight from the corner positions, so this matters: the marker is
    # only ~57 px wide at 40 cm, and a 1 px error in its side would be a
    # ~2% (~1.2 mm) error in PD.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    # Read the cells more robustly. At 40 cm each cell is only ~9 px, and a
    # hand-drawn marker has wobbly cell edges. Defaults are 4 and 0.13.
    # In a simulation of a hand-drawn marker at this size, detection went
    # from 76% of frames to 98-99% with these, with no wrong IDs:
    # - sample each cell at 8x8 px instead of 4x4 after removing perspective
    params.perspectiveRemovePixelPerCell = 8
    # - ignore the outer 30% of each cell, where wobbly edges and blur are,
    #   and decide the bit from the cell's middle
    params.perspectiveRemoveIgnoredMarginPerCell = 0.3
    # errorCorrectionRate is left at its default: loosening it did not help
    # in the simulation and only makes wrong detections more likely.
    return cv2.aruco.ArucoDetector(dictionary, params)


def find_marker(detector, gray):
    """Return (corners of our marker as (4, 2) raw px or None, rejected squares).

    Rejected squares are shapes the detector found but could not decode as
    a marker; drawing them shows whether a miss comes from finding the
    square (lighting, blur, no white margin) or from reading its cells
    (drawing errors, glare, too small).
    """
    corners, ids, rejected = detector.detectMarkers(gray)
    if ids is not None:
        for marker_corners, marker_id in zip(corners, ids.ravel()):
            if marker_id == config.MARKER_ID:     # ignore any other marker
                return marker_corners.reshape(4, 2), rejected
    return None, rejected


def marker_mm_per_px(corners):
    """Scale at the marker's depth: real side length / side length in pixels.

    Uses the average of the 4 sides, which evens out small corner errors
    and slight tilt of the marker (a tilted side looks shorter).
    """
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return config.MARKER_SIDE_MM / sides.mean()


def head_tilt_deg(center_1, center_2):
    """Angle of the line between the iris centers, in degrees (0 = level).

    Sorting by x makes the result independent of which eye is which.
    Image y points down, so a positive angle means the eye on the right of
    the image is lower. For the warning only the size matters.
    """
    left, right = sorted([center_1, center_2], key=lambda p: p[0])
    dx, dy = right - left
    return float(np.degrees(np.arctan2(dy, dx)))


def iris_diameter_px(points):
    """Horizontal iris diameter in px from 5 undistorted iris landmarks.

    MediaPipe orders the 4 edge points right, top, left, bottom (checked on
    a real frame), so points 1 and 3 span the horizontal diameter. The
    horizontal one is used because the eyelids often cover the top and
    bottom of the iris, and because 11.7 mm is a horizontal average.
    """
    return float(np.linalg.norm(points[1] - points[3]))


def summarize(samples):
    """Turn per-frame (pd_marker_mm, pd_iris_mm) samples into one result.

    Design choice: median, not mean. A few bad frames (blink, motion blur,
    a misplaced landmark) would pull the mean; the median ignores them as
    long as most frames are good.
    """
    data = np.array(samples)
    return {
        "pd_marker_mm": float(np.median(data[:, 0])),
        "pd_iris_mm": float(np.median(data[:, 1])),
        "std_marker_mm": float(np.std(data[:, 0])),
        "std_iris_mm": float(np.std(data[:, 1])),
    }


CSV_FIELDS = ["timestamp", "subject", "pd_marker_mm", "pd_iris_mm", "std_marker_mm",
              "std_iris_mm", "frames_used", "frames_total", "glasses", "lighting"]


def save_measurement(row):
    """Append one measurement to the CSV, writing the header if the file is new."""
    path = config.MEASUREMENTS_CSV
    os.makedirs(os.path.dirname(path), exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description="Live PD meter")
    parser.add_argument("--subject", help="subject ID, e.g. S01 (never a name)")
    parser.add_argument("--glasses", choices=["y", "n"], help="wearing glasses?")
    parser.add_argument("--lighting", help="short lighting note, e.g. normal, dim")
    args = parser.parse_args()
    # Ask for anything not given on the command line.
    while not args.subject:
        args.subject = input("Subject ID (e.g. S01): ").strip()
    while args.glasses not in ("y", "n"):
        args.glasses = input("Glasses (y/n): ").strip().lower()
    while not args.lighting:
        args.lighting = input("Lighting note (e.g. normal, dim): ").strip()
    return args


def draw_lines(img, items, top=30):
    """Draw (text, color) pairs as an outlined text block."""
    for i, (text, color) in enumerate(items):
        y = top + i * 28
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    args = parse_args()
    if config.MARKER_SIDE_MM is None:
        sys.exit("Set MARKER_SIDE_MM in config.py (measure the marker) first.")
    camera_matrix, dist_coeffs, calib_size = load_calibration()

    ensure_model()
    landmarker = create_landmarker()
    detector = create_marker_detector()
    cap = open_camera()

    start = last = time.monotonic()
    fps = 0.0
    size_checked = False
    show_rejected = False
    # Measurement state: while measure_until is set, frames are collected.
    measure_until = None
    samples, frames_total = [], 0
    last_result = ("Press M to measure", GREEN)
    print(f"Subject {args.subject}, glasses {args.glasses}, lighting '{args.lighting}'. "
          f"Press M in the video window to measure.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break
        raw = frame.copy()          # unannotated copy for the S key
        h, w = frame.shape[:2]
        if not size_checked:
            # The calibration only describes the camera at the resolution it
            # was made at; at any other size the numbers would be wrong.
            if (w, h) != calib_size:
                sys.exit(f"Camera gives {w}x{h} but {config.CALIB_FILE} is for "
                         f"{calib_size[0]}x{calib_size[1]}. Recalibrate or change config.")
            size_checked = True

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        marker, rejected = find_marker(detector, gray)
        if show_rejected:
            # Red: squares found but not decoded as our marker.
            for cand in rejected:
                cv2.polylines(frame, [np.round(cand).astype(np.int32)], True, RED, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((time.monotonic() - start) * 1000))

        info, warnings = [], []

        mm_per_px = None
        if marker is not None:
            cv2.polylines(frame, [np.round(marker).astype(np.int32)], True, (255, 200, 0), 2)
            mm_per_px = marker_mm_per_px(undistort(marker, camera_matrix, dist_coeffs))
        else:
            warnings.append("MARKER NOT FOUND")

        if result.face_landmarks:
            lm = result.face_landmarks[0]
            a = iris_points(lm, IRIS_A, w, h)
            b = iris_points(lm, IRIS_B, w, h)
            draw_iris(frame, a)
            draw_iris(frame, b)
            cv2.line(frame, tuple(np.round(a[0]).astype(int)),
                     tuple(np.round(b[0]).astype(int)), (255, 0, 255), 1)

            # Undistort all 10 iris points, then measure between the centers.
            ua = undistort(a, camera_matrix, dist_coeffs)
            ub = undistort(b, camera_matrix, dist_coeffs)
            c1, c2 = ua[0], ub[0]
            pd_px = float(np.linalg.norm(c1 - c2))
            tilt = head_tilt_deg(c1, c2)

            # Iris method: the iris itself is the ruler. Average both eyes'
            # diameters to halve the landmark noise. The iris sits at eye
            # depth, so unlike the marker this has no depth offset, but it
            # assumes this person's iris is exactly average.
            iris_px = (iris_diameter_px(ua) + iris_diameter_px(ub)) / 2
            pd_iris = pd_px * config.IRIS_DIAMETER_MM / iris_px

            if mm_per_px is not None:
                # Assumes the marker is at the same depth as the pupils.
                pd_marker = pd_px * mm_per_px
                info.append((f"PD (marker): {pd_marker:.1f} mm", GREEN))
            else:
                pd_marker = None
                info.append(("PD (marker): -- mm (no marker)", RED))
            info.append((f"PD (iris):   {pd_iris:.1f} mm", GREEN))
            info.append((f"PD: {pd_px:.1f} px   iris: {iris_px:.1f} px", GREEN))
            info.append((f"Head tilt: {tilt:+.1f} deg", GREEN))
            if abs(tilt) > config.TILT_WARN_DEG:
                warnings.append(f"HEAD TILT over {config.TILT_WARN_DEG:.0f} deg: level your head")
        else:
            warnings.append("NO FACE")
            pd_marker = None

        if measure_until is not None:
            frames_total += 1
            # Spec: keep only frames with both a face and the marker, so the
            # two methods are compared on exactly the same frames. Tilted
            # frames are kept: tilting the head in the image plane rotates
            # the line between the eyes but does not change its length.
            if pd_marker is not None:
                samples.append((pd_marker, pd_iris))
            if time.monotonic() >= measure_until:
                measure_until = None
                if len(samples) < config.MIN_MEASURE_FRAMES:
                    last_result = (f"Measurement FAILED: {len(samples)}/{frames_total} usable "
                                   f"frames (need {config.MIN_MEASURE_FRAMES}). Not saved.", RED)
                    print(last_result[0])
                else:
                    s = summarize(samples)
                    row = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                           "subject": args.subject,
                           "pd_marker_mm": f"{s['pd_marker_mm']:.2f}",
                           "pd_iris_mm": f"{s['pd_iris_mm']:.2f}",
                           "std_marker_mm": f"{s['std_marker_mm']:.2f}",
                           "std_iris_mm": f"{s['std_iris_mm']:.2f}",
                           "frames_used": len(samples),
                           "frames_total": frames_total,
                           "glasses": args.glasses,
                           "lighting": args.lighting}
                    save_measurement(row)
                    text = (f"Saved: marker {s['pd_marker_mm']:.1f} mm "
                            f"(sd {s['std_marker_mm']:.2f}), iris {s['pd_iris_mm']:.1f} mm "
                            f"(sd {s['std_iris_mm']:.2f}), {len(samples)}/{frames_total} frames")
                    last_result = (text, GREEN)
                    print(f"[{args.subject}] {text}")

        info.append((f"Scale: {mm_per_px:.4f} mm/px" if mm_per_px else "Scale: --", GREEN))
        info.append((f"Marker: {'yes' if marker is not None else 'no'}",
                     GREEN if marker is not None else RED))

        now = time.monotonic()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now
        info.append((f"FPS: {fps:.0f}", GREEN))
        if measure_until is not None:
            info.append((f"MEASURING... {measure_until - now:.1f} s  "
                         f"({len(samples)} frames) hold still", (0, 255, 255)))
        else:
            info.append(last_result)

        draw_lines(frame, info)
        draw_lines(frame, [(text, RED) for text in warnings], top=h - 20 - 28 * (len(warnings) - 1))
        if show_rejected:
            draw_lines(frame, [(f"DEBUG: {len(rejected)} rejected squares (red)", RED)],
                       top=30 + 28 * len(info))
        cv2.imshow("PD meter", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m") and measure_until is None:
            measure_until = time.monotonic() + config.MEASURE_SECONDS
            samples, frames_total = [], 0
        if key == ord("d"):
            show_rejected = not show_rejected
        if key == ord("s"):
            # Saves the camera image (it shows your face): keep it local,
            # do not commit debug/ to GitHub.
            os.makedirs("debug", exist_ok=True)
            name = os.path.join("debug", time.strftime("frame_%H%M%S.png"))
            cv2.imwrite(name, raw)
            print(f"Saved {name} (marker {'found' if marker is not None else 'NOT found'})")

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
