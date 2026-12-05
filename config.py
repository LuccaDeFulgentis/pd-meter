"""Settings shared by all scripts. Edit the values marked MEASURE after printing."""

# --- Camera ---
CAMERA_INDEX = 0          # 0 = first webcam; try 1, 2... if the wrong camera opens
FRAME_WIDTH = 1280        # requested resolution; the camera may give a different one.
FRAME_HEIGHT = 720        # Calibration is only valid at the resolution it was made at.

# --- Calibration checkerboard ---
# Count INNER corners (where four squares meet), not squares.
# A board of 10 x 7 squares has 9 x 6 inner corners.
CHECKERBOARD_COLS = 9
CHECKERBOARD_ROWS = 6
# MEASURE: side of one printed square in mm. Measure across several squares
# with a ruler and divide, e.g. 8 squares = 200.0 mm -> 25.0 mm.
SQUARE_SIZE_MM = 19.05     # measured 0.75 in on the iPad screen (0.75 x 25.4)
MIN_CALIB_FRAMES = 15     # spec: 15-20 frames at varied angles and positions
CALIB_FILE = "calib.npz"

# --- ArUco scale marker (used from M2 on) ---
# Note: a MIRRORED copy of this marker is not in DICT_4X4_50; it is ID 871
# of DICT_4X4_1000. If a hand-drawn copy comes out mirrored, use that.
# (Our scripts do not mirror the video, but many camera apps do.)
MARKER_DICT = "DICT_4X4_50"
MARKER_ID = 0
# MEASURE: real printed side length of the black marker square, in mm.
MARKER_SIDE_MM = 30.0     # hand-drawn marker, 6 cells of 5 mm

# --- Iris-diameter scale method (comparison) ---
# Average adult horizontal visible iris diameter. Real irises vary by about
# +/-0.5 mm, which limits this method to roughly +/-4% (about +/-2.5 mm PD).
IRIS_DIAMETER_MM = 11.7

# --- Measurement ---
MEASURE_SECONDS = 2.0     # how long M collects frames
MIN_MEASURE_FRAMES = 10   # fewer usable frames than this -> measurement rejected
MEASUREMENTS_CSV = "data/measurements.csv"
TILT_WARN_DEG = 5.0       # warn when the line between the irises tilts more than this
