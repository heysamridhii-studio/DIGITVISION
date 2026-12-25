"""
preprocessing.py
----------------
Everything that turns an image into the 28x28 input expected by ann_model.keras.

The ANN was trained on MNIST, so it expects:
    * a 28x28 grayscale image
    * a WHITE digit on a BLACK background
    * pixel values between 0 and 1

Pipeline used in this project:
    1. Load image and convert to grayscale
    2. Threshold (Otsu) and invert if needed -> white digit on black background
    3. Crop to the digit, resize so the longest side is 20 px, place it in a 28x28 frame
    4. Centre the digit by its centre of mass (same way MNIST was built)
    5. Normalize pixel values to 0-1
"""

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1600          # very large images are shrunk so processing stays fast
MIN_FOREGROUND_PIXELS = 10

# Blue box detection (OpenCV HSV: hue runs 0-179)
BLUE_LOW = np.array([90, 60, 40], dtype=np.uint8)
BLUE_HIGH = np.array([135, 255, 255], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_image(file):
    """Open an uploaded file and return an RGB PIL image.

    Raises ValueError with a friendly message if the file is not a valid image.
    """
    try:
        image = Image.open(file)
        image.load()
    except Exception:
        raise ValueError(
            "This file could not be read as an image. "
            "Please upload a valid PNG, JPG or JPEG file."
        )

    image = ImageOps.exif_transpose(image)  # respect phone-camera rotation

    # Transparent PNGs: place them on a white background
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        white.alpha_composite(image)
        image = white

    image = image.convert("RGB")

    # Shrink very large images
    width, height = image.size
    if max(width, height) > MAX_SIDE:
        scale = MAX_SIDE / max(width, height)
        image = image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)

    return image


def to_gray(rgb_image):
    """PIL RGB image -> grayscale NumPy array (uint8)."""
    return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)


def canvas_to_gray(image_data):
    """Convert the RGBA array returned by the drawing canvas to grayscale.

    The canvas returns transparent pixels where nothing is drawn, so the
    image is first placed on a white background.
    """
    rgba = image_data.astype("float32")
    alpha = rgba[:, :, 3:4] / 255.0
    rgb = rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
    return cv2.cvtColor(rgb.astype("uint8"), cv2.COLOR_RGB2GRAY)


# ---------------------------------------------------------------------------
# Thresholding
# ---------------------------------------------------------------------------
def _cut_seams(blue, rgb):
    """Separate boxes that almost touch.

    Between two such boxes runs a thin light line, often still slightly blue. A
    column that is much lighter than the box over nearly the whole height is such
    a seam (digits never fill a box that far), so it is removed from the blue mask.
    """
    whiteness = rgb.min(axis=2)
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cut = blue.copy()
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Only a solid rectangular block can be merged boxes (not a pen stroke)
        filled = np.zeros(blue.shape, dtype=np.uint8)
        cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
        if min(w, h) < 20 or cv2.countNonZero(filled) < 0.88 * w * h:
            continue
        area = whiteness[y:y + h, x:x + w]
        background = float(np.median(area[blue[y:y + h, x:x + w] > 0]))
        middle = area[h // 10:h - h // 10]                  # ignore rounded corners
        light = (middle > background + 50).mean(axis=0)
        for column in np.flatnonzero(light > 0.9):
            cut[y:y + h, max(0, x + column - 1):x + column + 2] = 0
    return cut


def find_blue_boxes(rgb):
    """Find solid blue rectangles (also rounded ones) in an RGB array, left to right.

    Returns a list of dictionaries:
        rect    - (x, y, w, h) of the rectangle
        inside  - mask of the rectangle's interior (full image size)
        blue    - share of the rectangle that is blue
    Blue pen strokes are not rectangular and solid enough to pass these checks.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    blue = _cut_seams(blue, rgb)
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 20:
            continue
        inside = np.zeros(blue.shape, dtype=np.uint8)
        cv2.drawContours(inside, [contour], -1, 255, cv2.FILLED)
        area = cv2.countNonZero(inside)
        share = cv2.countNonZero(cv2.bitwise_and(blue, inside)) / area
        if area / (w * h) < 0.88 or share < 0.55:
            continue
        # Shrink a little so the soft edge of the box is never read as a digit
        k = 2 * max(1, int(round(0.02 * h))) + 1
        inside = cv2.erode(inside, np.ones((k, k), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        boxes.append({"rect": (x, y, w, h), "inside": inside, "blue": share})
    return sorted(boxes, key=lambda box: box["rect"])


def white_digit_mask(rgb, box):
    """Mask (full image size) of the white digits inside one blue box."""
    # The smallest of R, G, B is high for white and low for blue
    whiteness = rgb.min(axis=2)
    values = whiteness[box["inside"] > 0]
    mask = np.zeros(whiteness.shape, dtype=np.uint8)
    if values.size == 0:
        return mask

    otsu, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Demand real contrast with the background, so an empty box stays empty
    threshold = max(otsu, float(np.median(values)) + 50)
    mask[(whiteness > threshold) & (box["inside"] > 0)] = 255
    return mask


def make_mask(image):
    """Image -> binary mask with the digit(s) WHITE on a BLACK background.

    `image` is a grayscale array, or an RGB array. Only an RGB array can be
    checked for blue boxes: if there are any, just the white digits inside them
    are kept. Otherwise the grayscale method below is used.

    The background colour is guessed from the image border. If the border is
    light (dark ink on paper) the image is inverted. This is the "inversion"
    step of the pipeline.
    """
    if image.ndim == 3:
        boxes = find_blue_boxes(image)
        if boxes:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for box in boxes:
                mask |= white_digit_mask(image, box)
            if cv2.countNonZero(mask):
                return mask
            # A large, plain blue block is an empty box, not a digit
            if any(b["rect"][2] >= 0.6 * b["rect"][3] and b["blue"] > 0.95 for b in boxes):
                return mask
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    kernel = 5 if min(gray.shape) >= 100 else 3
    blurred = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    border = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
    dark_on_light = np.median(border) > 127

    mode = cv2.THRESH_BINARY_INV if dark_on_light else cv2.THRESH_BINARY
    _, mask = cv2.threshold(blurred, 0, 255, mode + cv2.THRESH_OTSU)
    return mask


def has_digit(mask):
    """True if the mask contains enough white pixels to be a digit."""
    minimum = max(MIN_FOREGROUND_PIXELS, int(0.0003 * mask.size))
    return cv2.countNonZero(mask) >= minimum


# ---------------------------------------------------------------------------
# Mask -> 28x28 model input
# ---------------------------------------------------------------------------
def _thicken_if_thin(digit):
    """MNIST strokes are fairly thick. Very thin pen strokes are thickened a little."""
    if digit.min() > 0:            # a completely solid bar has no edge to measure from
        return digit
    distance = cv2.distanceTransform(digit, cv2.DIST_L2, 3)
    stroke_width = 4.0 * distance[digit > 0].mean()       # rough stroke width
    target = 0.12 * max(digit.shape)                      # MNIST: about 12% of digit height
    radius = int(round((target - stroke_width) / 2))
    if radius >= 1:
        digit = cv2.copyMakeBorder(digit, radius, radius, radius, radius, cv2.BORDER_CONSTANT, value=0)
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        digit = cv2.dilate(digit, shape)
    return digit


def mask_to_model_input(mask):
    """Binary mask (white digit on black) -> float32 array of shape (28, 28), values 0-1.

    Raises ValueError if the mask contains no digit.
    """
    points = cv2.findNonZero(mask)
    if points is None:
        raise ValueError("No digit found in the image.")

    # Crop tightly around the digit
    x, y, w, h = cv2.boundingRect(points)
    digit = mask[y:y + h, x:x + w]
    digit = _thicken_if_thin(digit)

    # Resize so the longest side is 20 px (aspect ratio is kept)
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Place it in the middle of a 28x28 black frame
    frame = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    frame[top:top + new_h, left:left + new_w] = digit

    # Move the centre of mass to the centre of the frame (MNIST style)
    moments = cv2.moments(frame)
    if moments["m00"] > 0:
        centre_x = moments["m10"] / moments["m00"]
        centre_y = moments["m01"] / moments["m00"]
        shift_x = int(round(13.5 - centre_x))
        shift_y = int(round(13.5 - centre_y))
        matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        frame = cv2.warpAffine(frame, matrix, (28, 28))

    # Normalize to 0-1
    return frame.astype("float32") / 255.0


def preprocess_gray(gray):
    """Full pipeline for ONE digit image.

    Returns (mask, model_input). Raises ValueError if no digit is found.
    """
    mask = make_mask(gray)
    if not has_digit(mask):
        raise ValueError("No digit could be detected in the image.")
    return mask, mask_to_model_input(mask)
