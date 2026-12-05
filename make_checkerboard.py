"""Generate checkerboard.png for calibration, sized from config.py.

Show it full screen on a tablet, phone or monitor (or print it). The board
size in config counts INNER corners, so the image has one more square in
each direction. A white margin is added because the detector needs a light
border around the board; a black viewer background would hide it.

With 9x6 inner corners the image is 12x9 squares including the margin,
which is 4:3 and fills an iPad screen in landscape.
"""
import cv2
import numpy as np

import config

SQUARE_PX = 200            # large enough to stay sharp on a high-resolution tablet
MARGIN_PX = SQUARE_PX      # white border on every side


def main():
    cols = config.CHECKERBOARD_COLS + 1    # squares across
    rows = config.CHECKERBOARD_ROWS + 1    # squares down
    board = np.full((rows * SQUARE_PX, cols * SQUARE_PX), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y, x = r * SQUARE_PX, c * SQUARE_PX
                board[y:y + SQUARE_PX, x:x + SQUARE_PX] = 0
    image = cv2.copyMakeBorder(board, MARGIN_PX, MARGIN_PX, MARGIN_PX, MARGIN_PX,
                               cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite("checkerboard.png", image)
    h, w = image.shape
    print(f"Saved checkerboard.png ({w}x{h} px): {cols}x{rows} squares, "
          f"{config.CHECKERBOARD_COLS}x{config.CHECKERBOARD_ROWS} inner corners")


if __name__ == "__main__":
    main()
