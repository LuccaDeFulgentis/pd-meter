"""Camera calibration with a printed checkerboard.

Keys:
  SPACE  capture the current frame (only if all corners are found)
  U      undo the last capture
  C      run calibration (needs config.MIN_CALIB_FRAMES captures)
  D      after calibrating: toggle undistorted view to check the result
  Q/ESC  quit

Output: calib.npz with camera_matrix, dist_coeffs, image_size and errors.
"""
import sys

import cv2
import numpy as np

import config

PATTERN = (config.CHECKERBOARD_COLS, config.CHECKERBOARD_ROWS)

# Live-preview detection flags. FAST_CHECK quickly rejects frames with no
# board, which keeps the preview smooth when the board is out of view.
DETECT_FLAGS = (cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK)

# Sub-pixel refinement: stop after 30 iterations or when a corner moves
# less than 0.001 px. Corners from findChessboardCorners are only ~1 px
# accurate; refining them matters for a low reprojection error.
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def board_object_points():
    """3D corner positions on the flat board, in mm, with Z = 0.

    Order matches findChessboardCorners: row by row, left to right.
    The square size only sets the units of the board pose; the camera
    matrix and distortion come out the same for any value, but using the
    real size keeps everything in mm.
    """
    cols, rows = PATTERN
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)   # (0,0), (1,0), ...
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = grid * config.SQUARE_SIZE_MM
    return points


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


def run_calibration(image_points, image_size):
    """Run cv2.calibrateCamera and report the reprojection error."""
    obj = board_object_points()
    object_points = [obj] * len(image_points)

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None)

    # Reprojection error: project the known board corners through the
    # fitted model and measure how far they land from the detected corners.
    # calibrateCamera returns the RMS of these distances; we also compute the
    # plain mean (in px) and the per-frame mean, to spot bad captures.
    per_frame = []
    for img_pts, rvec, tvec in zip(image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        dist = np.linalg.norm(img_pts.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
        per_frame.append(dist.mean())
    per_frame = np.array(per_frame)
    mean_error = per_frame.mean()   # every frame has the same corner count

    print(f"\nCalibrated from {len(image_points)} frames at {image_size[0]}x{image_size[1]}")
    print(f"Mean reprojection error: {mean_error:.3f} px")
    print(f"RMS reprojection error:  {rms:.3f} px (from cv2.calibrateCamera)")
    print("Per-frame mean error (px):",
          " ".join(f"{i + 1}:{e:.2f}" for i, e in enumerate(per_frame)))
    worst = int(per_frame.argmax())
    print(f"Worst frame: {worst + 1} ({per_frame[worst]:.3f} px)")
    print("Camera matrix:\n", np.round(camera_matrix, 2))
    print("Distortion (k1 k2 p1 p2 k3):", np.round(dist_coeffs.ravel(), 4))

    np.savez(config.CALIB_FILE,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             image_size=np.array(image_size),
             mean_error_px=mean_error,
             rms_error_px=rms,
             per_frame_error_px=per_frame)
    print(f"Saved {config.CALIB_FILE}")
    return camera_matrix, dist_coeffs


def draw_text(img, lines, color=(0, 255, 0)):
    for i, text in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    if config.SQUARE_SIZE_MM is None:
        sys.exit("Set SQUARE_SIZE_MM in config.py (measure the printed squares) first.")

    cap = open_camera()
    image_points = []        # one (N, 1, 2) array of corners per captured frame
    image_size = None        # (width, height), must be the same for all frames
    calibration = None       # (camera_matrix, dist_coeffs) once calibrated
    show_undistorted = False
    message = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break
        h, w = frame.shape[:2]
        if image_size is None:
            image_size = (w, h)
            if image_size != (config.FRAME_WIDTH, config.FRAME_HEIGHT):
                print(f"Note: camera gave {w}x{h}, not the requested "
                      f"{config.FRAME_WIDTH}x{config.FRAME_HEIGHT}. Calibrating at {w}x{h}.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, DETECT_FLAGS)

        if calibration is not None and show_undistorted:
            view = cv2.undistort(frame, *calibration)
        else:
            view = frame.copy()
            if found:
                cv2.drawChessboardCorners(view, PATTERN, corners, found)

        status = "board: FOUND" if found else "board: not found"
        lines = [f"{status}   captured: {len(image_points)}/{config.MIN_CALIB_FRAMES}+",
                 "SPACE capture  U undo  C calibrate  Q quit"]
        if calibration is not None:
            lines.append("D toggle undistorted view" +
                         ("  [UNDISTORTED]" if show_undistorted else ""))
        if message:
            lines.append(message)
        draw_text(view, lines, (0, 255, 0) if found else (0, 0, 255))
        cv2.imshow("calibrate", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
                image_points.append(corners)
                message = f"Captured frame {len(image_points)}. Move the board to a new angle/position."
            else:
                message = "Not saved: not all corners found."
        elif key == ord("u") and image_points:
            image_points.pop()
            message = f"Removed last capture ({len(image_points)} left)."
        elif key == ord("c"):
            if len(image_points) < config.MIN_CALIB_FRAMES:
                message = f"Need at least {config.MIN_CALIB_FRAMES} captures."
            else:
                calibration = run_calibration(image_points, image_size)
                message = f"Calibrated and saved to {config.CALIB_FILE}. See terminal."
        elif key == ord("d") and calibration is not None:
            show_undistorted = not show_undistorted

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
