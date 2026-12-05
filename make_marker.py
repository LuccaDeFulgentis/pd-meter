"""Generate the ArUco scale marker (set and ID from config.py) as marker.png.

Print it (or draw a copy by hand), tape it to stiff card, then measure the
real side length of the BLACK square with a ruler and put it in
config.MARKER_SIDE_MM. Never trust the printer's scaling.

Also prints the marker as a cell grid so it can be copied by hand.
"""
import cv2

import config

DICTIONARY = getattr(cv2.aruco, config.MARKER_DICT)
MARKER_ID = config.MARKER_ID
CELLS = 6            # 4x4 data cells + a 1-cell black border on each side
CELL_PX = 100        # image resolution per cell
QUIET_CELLS = 2      # white margin; the detector needs light around the black border


def main():
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)

    # Rendering at exactly 1 px per cell gives the cell pattern directly.
    cells = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, CELLS)
    print(f"ArUco {config.MARKER_DICT}, ID {MARKER_ID}: {CELLS}x{CELLS} cells "
          f"(# = black, . = white). Row 1 is the top.")
    print("     " + " ".join(str(c + 1) for c in range(CELLS)))
    for r, row in enumerate(cells):
        print(f"  {r + 1}  " + " ".join("#" if v == 0 else "." for v in row))

    # Full-resolution image for printing. INTER_NEAREST scaling keeps the
    # cell edges perfectly sharp.
    marker = cv2.resize(cells, (CELLS * CELL_PX, CELLS * CELL_PX),
                        interpolation=cv2.INTER_NEAREST)
    pad = QUIET_CELLS * CELL_PX
    image = cv2.copyMakeBorder(marker, pad, pad, pad, pad,
                               cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite("marker.png", image)
    print("\nSaved marker.png. Print it about 30 mm wide (5 mm cells), "
          "then measure the black square and set MARKER_SIDE_MM in config.py.")

    # Self-check: the saved image must be detected as the right ID.
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    _, ids, _ = detector.detectMarkers(image)
    ok = ids is not None and MARKER_ID in ids.ravel()
    print("Self-check detection:", "OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
