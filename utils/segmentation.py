"""
segmentation.py
---------------
Separates the digits of a number image using simple OpenCV steps:

    threshold -> find contours -> bounding boxes -> merge broken parts -> sort left to right

White digits inside blue boxes are searched box by box, and every box forms one
group (for example 14), so the original grouping can be shown.
"""

import cv2
import numpy as np

from utils.preprocessing import make_mask, has_digit, find_blue_boxes


def _x_overlap(a, b):
    """Horizontal overlap between two boxes (x, y, w, h) as a share of the narrower box."""
    left = max(a[0], b[0])
    right = min(a[0] + a[2], b[0] + b[2])
    return max(0, right - left) / max(1, min(a[2], b[2]))


def _merge_boxes(boxes):
    """Merge boxes that sit on top of each other (e.g. a digit drawn in two pieces)."""
    merged = []
    for box in sorted(boxes):
        if merged and _x_overlap(merged[-1], box) > 0.5:
            x1, y1, w1, h1 = merged[-1]
            x2, y2, w2, h2 = box
            x, y = min(x1, x2), min(y1, y2)
            right, bottom = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
            merged[-1] = (x, y, right - x, bottom - y)
        else:
            merged.append(box)
    return merged


def find_digit_boxes(mask):
    """Return bounding boxes (x, y, w, h) of the digits, sorted left to right."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    if not boxes:
        return []

    # Remove tiny specks of noise
    largest_area = max(w * h for _, _, w, h in boxes)
    boxes = [b for b in boxes if b[2] * b[3] >= max(12, 0.003 * largest_area)]

    boxes = _merge_boxes(boxes)

    # Remove small leftovers that are much shorter than the real digits
    tallest = max(h for _, _, _, h in boxes)
    boxes = [b for b in boxes if b[3] >= 0.3 * tallest]

    return sorted(boxes)


def _split_touching(mask, box):
    """Split a box that is too wide for one printed digit at its thinnest columns.

    A cut is only made where little ink crosses the column. Otherwise the box is
    returned unchanged (and the "unusually wide" warning is shown).
    """
    x, y, w, h = box
    if w <= 1.05 * h:
        return [box]

    ink = np.count_nonzero(mask[y:y + h, x:x + w], axis=0)
    parts = max(2, int(round(w / (0.65 * h))))
    cuts = [0]
    for i in range(1, parts):
        centre, reach = i * w // parts, max(1, w // (4 * parts))
        start = max(cuts[-1] + 1, centre - reach)
        end = min(w - 1, centre + reach + 1)
        if start >= end:
            return [box]
        cut = start + int(np.argmin(ink[start:end]))
        if ink[cut] > 0.25 * h:
            return [box]
        cuts.append(cut)
    cuts.append(w)

    pieces = []
    for left, right in zip(cuts, cuts[1:]):
        points = cv2.findNonZero(mask[y:y + h, x + left:x + right])
        if points is not None:
            px, py, pw, ph = cv2.boundingRect(points)
            pieces.append((x + left + px, y + py, pw, ph))
    return pieces


def find_boxed_digits(mask, blue_boxes):
    """Digits inside blue boxes. Returns (digit boxes, group number of every digit)."""
    digits, groups = [], []
    for group, blue_box in enumerate(blue_boxes):
        bx, by, bw, bh = blue_box["rect"]
        part = cv2.bitwise_and(mask[by:by + bh, bx:bx + bw], blue_box["inside"][by:by + bh, bx:bx + bw])
        if cv2.countNonZero(part) == 0:
            continue
        # Noise is judged against the box it sits in: a digit is a fair share of its height
        found = [b for b in find_digit_boxes(part) if b[3] >= 0.2 * bh]
        for box in found:
            for x, y, w, h in _split_touching(part, box):
                digits.append((bx + x, by + y, w, h))
                groups.append(group)
    return digits, groups


def segment_digits(rgb_image):
    """Split an image into single digits.

    Returns a dictionary:
        boxes      - list of (x, y, w, h), left to right
        masks      - white-on-black mask crop of every digit (input for the ANN)
        crops      - original-image crop of every digit (for display)
        annotated  - original image with numbered boxes drawn on it
        groups     - group number of every digit (one group per blue box)
        warnings   - list of text warnings about unreliable separation
    """
    rgb = np.array(rgb_image)
    mask = make_mask(rgb)
    blue_boxes = find_blue_boxes(rgb)

    result = {"boxes": [], "masks": [], "crops": [], "groups": [], "annotated": rgb.copy(), "warnings": []}

    if not has_digit(mask):
        result["warnings"].append(
            "No digits could be detected. Use a clear image with dark digits on a light background, "
            "or white digits in blue boxes."
        )
        return result

    boxes, groups = find_boxed_digits(mask, blue_boxes)
    if not boxes:                                   # ordinary image without blue boxes
        boxes = find_digit_boxes(mask)
        groups = [0] * len(boxes)
    if not boxes:
        result["warnings"].append("No digits could be detected in this image.")
        return result

    # Crop every digit
    pad = 6
    height, width = mask.shape
    line_width = max(2, int(round(max(height, width) / 300)))
    for number, (x, y, w, h) in enumerate(boxes, start=1):
        result["masks"].append(mask[y:y + h, x:x + w])
        crop = rgb[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        result["crops"].append(crop)

        cv2.rectangle(result["annotated"], (x, y), (x + w, y + h), (109, 91, 208), line_width)
        cv2.putText(result["annotated"], str(number), (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, line_width / 3.5), (109, 91, 208), line_width)
    result["boxes"] = boxes
    result["groups"] = groups

    # ----- Reliability checks -----
    heights = [h for _, _, _, h in boxes]
    widths = [w for _, _, w, _ in boxes]

    # 1. Digits on more than one line
    centres = [y + h / 2 for _, y, _, h in boxes]
    if max(centres) - min(centres) > 0.6 * float(np.median(heights)):
        result["warnings"].append(
            "The digits do not sit on one line. Sequence mode reads a single line of digits only."
        )

    # 2. Touching digits (box much wider than a normal digit)
    wide = [str(i + 1) for i, (w, h) in enumerate(zip(widths, heights))
            if w / h > 1.15 or (len(boxes) > 2 and w > 1.8 * float(np.median(widths)) and w / h > 0.9)]
    if wide:
        result["warnings"].append(
            "Digit " + ", ".join(wide) + " looks unusually wide. Touching digits may be merged into one, "
            "so the final number could be incomplete."
        )

    # 3. Only one digit
    if len(boxes) == 1:
        result["warnings"].append(
            "Only one digit was detected. If the image contains more, the digits may be touching."
        )

    return result
