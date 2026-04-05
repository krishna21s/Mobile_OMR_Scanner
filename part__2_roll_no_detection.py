import cv2
import numpy as np
import json
import os

"""
Detect 10-digit roll number from the warped OMR (omr_corrected_warp.jpg).
Digits on the sheet are arranged top-to-bottom as: 1,2,3,4,5,6,7,8,9,0
(i.e., row 0 -> digit 1, ..., row 8 -> digit 9, row 9 -> digit 0)

Debug outputs in debug_roll/.
"""

DEBUG_DIR = "debug_roll"
ROLL_IMAGE = "omr_corrected_warp.jpg"

# Block detection (reuse your working logic)
MIN_ROLL_RECT_AREA_RATIO = 0.03
RECT_APPROX_EPS = 0.02

# Contour filtering inside roll block - RELAXED for better detection
MIN_AREA_FRAC = 0.0001  # vs ROI area (reduced)
MAX_AREA_FRAC = 0.006  # increased to allow larger bubbles
MIN_CIRCULARITY = 0.35  # reduced - filled bubbles can be less circular
MAX_ASPECT = 2.0  # increased tolerance


# Fill thresholds
ABS_THRESHOLD = 0.50
REL_THRESHOLD = 0.08
SPREAD_MIN = 0.10
SPREAD_STRICT = 0.25

NUM_COLS = 10
NUM_ROWS = 10
ROW_TO_DIGIT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]  # row index -> digit printed on sheet


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def detect_roll_block(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"Cannot read {path}")
    h, w = img.shape[:2]
    img_area = h * w
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 7
    )
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roll_rect, roll_area = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < img_area * MIN_ROLL_RECT_AREA_RATIO:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, RECT_APPROX_EPS * peri, True)
        if len(approx) == 4:
            x, y, w0, h0 = cv2.boundingRect(approx)
            if y < h * 0.5 and area > roll_area:
                roll_area = area
                roll_rect = (x, y, w0, h0)
    if roll_rect is None:
        raise RuntimeError("Roll-number block NOT detected")
    x, y, rw, rh = roll_rect
    dbg = img.copy()
    cv2.rectangle(dbg, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
    cv2.putText(
        dbg, "ROLL BLOCK", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )
    ensure_dir(DEBUG_DIR)
    cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_block.png"), dbg)
    return img, roll_rect


def auto_grid_from_contours(roi_gray, roi_th):
    h, w = roi_gray.shape
    roi_area = h * w
    contours, _ = cv2.findContours(roi_th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    centers = []
    debug_contours = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR)

    for c in contours:
        area = cv2.contourArea(c)
        if area < roi_area * MIN_AREA_FRAC or area > roi_area * MAX_AREA_FRAC:
            continue
        perim = cv2.arcLength(c, True)
        if perim == 0:
            continue
        circ = 4 * np.pi * area / (perim * perim)
        if circ < MIN_CIRCULARITY:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > MAX_ASPECT:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        centers.append((cx, cy))

        # Debug: draw detected contour
        cv2.drawContours(debug_contours, [c], -1, (0, 255, 0), 1)
        cv2.circle(debug_contours, (int(cx), int(cy)), 3, (0, 0, 255), -1)

    # Save debug image showing detected contours
    cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_contours.png"), debug_contours)
    print(f"  Detected {len(centers)} bubble centers")

    # If too few bubbles detected, use FALLBACK grid estimation
    min_required = int(NUM_ROWS * NUM_COLS * 0.3)  # Need at least 30%

    if len(centers) < min_required:
        print(f"  WARNING: Only {len(centers)} bubbles found, using fallback grid")
        return fallback_grid(roi_gray)

    centers = np.array(centers, dtype=np.float32)

    # Group Y coordinates into rows
    ys = sorted(centers[:, 1])
    gaps_y = np.diff(ys)
    median_gap_y = np.median(gaps_y) if len(gaps_y) > 0 else h / NUM_ROWS
    row_thresh = median_gap_y * 0.5 if median_gap_y > 0 else 10

    row_lines = [[ys[0]]]
    for yv in ys[1:]:
        if abs(yv - np.median(row_lines[-1])) < row_thresh:
            row_lines[-1].append(yv)
        else:
            row_lines.append([yv])
    row_centers = [np.median(r) for r in row_lines]

    # If we don't have exactly NUM_ROWS, interpolate
    if len(row_centers) != NUM_ROWS:
        print(f"  Detected {len(row_centers)} rows, interpolating to {NUM_ROWS}")
        if len(row_centers) >= 2:
            row_centers = np.linspace(min(row_centers), max(row_centers), NUM_ROWS)
        else:
            row_centers = np.linspace(h * 0.05, h * 0.95, NUM_ROWS)

    # Group X coordinates into columns
    xs = sorted(centers[:, 0])
    gaps_x = np.diff(xs)
    median_gap_x = np.median(gaps_x) if len(gaps_x) > 0 else w / NUM_COLS
    col_thresh = median_gap_x * 0.5 if median_gap_x > 0 else 10

    col_lines = [[xs[0]]]
    for xv in xs[1:]:
        if abs(xv - np.median(col_lines[-1])) < col_thresh:
            col_lines[-1].append(xv)
        else:
            col_lines.append([xv])
    col_centers = [np.median(c) for c in col_lines]

    # If we don't have exactly NUM_COLS, interpolate
    if len(col_centers) != NUM_COLS:
        print(f"  Detected {len(col_centers)} cols, interpolating to {NUM_COLS}")
        if len(col_centers) >= 2:
            col_centers = np.linspace(min(col_centers), max(col_centers), NUM_COLS)
        else:
            col_centers = np.linspace(w * 0.05, w * 0.95, NUM_COLS)

    row_centers = np.array(row_centers, dtype=np.float32)
    col_centers = np.array(col_centers, dtype=np.float32)
    row_centers.sort()
    col_centers.sort()

    est_gap = np.median(np.diff(row_centers)) if len(row_centers) > 1 else 20
    bubble_radius = int(np.clip(est_gap * 0.40, 8, 18))
    sample_radius = max(4, int(bubble_radius * 0.65))

    return row_centers, col_centers, bubble_radius, sample_radius, centers


def fallback_grid(roi_gray):
    """
    Fallback grid estimation when contour detection fails.
    Uses fixed ratios based on typical roll number block layout.
    """
    h, w = roi_gray.shape
    print(f"  Using fallback grid for ROI size: {w}x{h}")

    # Typical roll number grid layout ratios
    # Bubbles usually occupy central 90% of the ROI
    margin_x = w * 0.05
    margin_y = h * 0.02

    usable_w = w - 2 * margin_x
    usable_h = h - 2 * margin_y

    col_spacing = usable_w / (NUM_COLS - 1) if NUM_COLS > 1 else usable_w
    row_spacing = usable_h / (NUM_ROWS - 1) if NUM_ROWS > 1 else usable_h

    col_centers = np.array(
        [margin_x + i * col_spacing for i in range(NUM_COLS)], dtype=np.float32
    )
    row_centers = np.array(
        [margin_y + i * row_spacing for i in range(NUM_ROWS)], dtype=np.float32
    )

    bubble_radius = int(min(col_spacing, row_spacing) * 0.40)
    sample_radius = max(4, int(bubble_radius * 0.65))

    # Empty centers array for fallback
    centers = np.array([], dtype=np.float32).reshape(0, 2)

    print(
        f"  Fallback grid: col_spacing={col_spacing:.1f}, row_spacing={row_spacing:.1f}"
    )
    print(f"  Bubble radius: {bubble_radius}, Sample radius: {sample_radius}")

    return row_centers, col_centers, bubble_radius, sample_radius, centers


def decode_roll_block(img, roll_rect, enable_debug=True):
    x, y, w, h = roll_rect
    roi_gray_full = cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)

    # Crop away header/title and top digit boxes and thin borders
    y0 = int(h * 0.20)
    y1 = int(h * 0.98)
    x0 = int(w * 0.02)
    x1 = int(w * 0.98)
    roi_gray = roi_gray_full[y0:y1, x0:x1]
    if roi_gray.size == 0:
        raise RuntimeError("Roll ROI is empty after cropping; adjust ratios.")

    if enable_debug:
        ensure_dir(DEBUG_DIR)
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_roi_gray.png"), roi_gray)
        cv2.imwrite(
            os.path.join(DEBUG_DIR, "debug_roll_roi_gray_full.png"), roi_gray_full
        )

    blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)

    # Try Otsu first
    _, roi_th_otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Also try adaptive threshold (better for varying lighting)
    roi_th_adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
    )

    # Combine both for better bubble detection
    roi_th = cv2.bitwise_or(roi_th_otsu, roi_th_adaptive)

    if enable_debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_roi_th.png"), roi_th)
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_roi_th_otsu.png"), roi_th_otsu)
        cv2.imwrite(
            os.path.join(DEBUG_DIR, "debug_roll_roi_th_adaptive.png"), roi_th_adaptive
        )

    row_centers, col_centers, bubble_radius, sample_radius, detected_centers = (
        auto_grid_from_contours(roi_gray, roi_th)
    )

    roll_digits = []
    debug_grid = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR)

    for col_idx, cx in enumerate(col_centers):
        fills = []
        for row_idx, cy in enumerate(row_centers):
            y1s = int(cy - sample_radius)
            y2s = int(cy + sample_radius)
            x1s = int(cx - sample_radius)
            x2s = int(cx + sample_radius)
            if (
                y1s < 0
                or x1s < 0
                or y2s >= roi_gray.shape[0]
                or x2s >= roi_gray.shape[1]
            ):
                fills.append(0.0)
                continue
            patch = roi_gray[y1s:y2s, x1s:x2s]
            mask = np.zeros_like(patch, dtype=np.uint8)
            cv2.circle(
                mask, (patch.shape[1] // 2, patch.shape[0] // 2), sample_radius, 255, -1
            )
            mean_val = cv2.mean(patch, mask=mask)[0]
            fill_ratio = 1.0 - (mean_val / 255.0)
            fills.append(fill_ratio)

        max_fill = max(fills)
        min_fill = min(fills)
        spread = max_fill - min_fill
        abs_thr = ABS_THRESHOLD
        if spread < SPREAD_MIN:
            abs_thr = 0.45
        elif spread > SPREAD_STRICT:
            abs_thr = 0.52

        marked = [
            r
            for r, f in enumerate(fills)
            if f > abs_thr and (f - min_fill) > REL_THRESHOLD
        ]
        if len(marked) == 0:
            digit_idx = None
        elif len(marked) == 1:
            digit_idx = marked[0]
        else:
            digit_idx = int(np.argmax(fills))

        digit_val = ROW_TO_DIGIT[digit_idx] if digit_idx is not None else -1
        roll_digits.append(digit_val)

        if enable_debug:
            for row_idx, cy in enumerate(row_centers):
                color = (200, 200, 200)
                thickness = 1
                if digit_idx == row_idx:
                    color = (0, 255, 0)
                    thickness = 2
                cv2.circle(
                    debug_grid, (int(cx), int(cy)), bubble_radius, color, thickness
                )
                cv2.putText(
                    debug_grid,
                    f"{fills[row_idx]:.2f}",
                    (int(cx) - 18, int(cy) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 0, 0),
                    1,
                )

    if enable_debug:
        for cx, cy in detected_centers:
            cv2.circle(debug_grid, (int(cx), int(cy)), 2, (0, 0, 255), -1)
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_grid.png"), debug_grid)

    roll_str = "".join(str(d) if d is not None and d >= 0 else "?" for d in roll_digits)
    return roll_str, roll_digits


def detect_roll_block_from_array(img: np.ndarray):
    """
    Detect roll block from image array instead of file path.

    Args:
        img: Warped OMR image as numpy array

    Returns:
        tuple: (img, roll_rect)
    """
    h, w = img.shape[:2]
    img_area = h * w
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 7
    )
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roll_rect, roll_area = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < img_area * MIN_ROLL_RECT_AREA_RATIO:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, RECT_APPROX_EPS * peri, True)
        if len(approx) == 4:
            x, y, w0, h0 = cv2.boundingRect(approx)
            if y < h * 0.5 and area > roll_area:
                roll_area = area
                roll_rect = (x, y, w0, h0)
    if roll_rect is None:
        raise RuntimeError("Roll-number block NOT detected")
    return img, roll_rect


def process_roll_from_array(img: np.ndarray, enable_debug: bool = False):
    """
    Process roll number detection from image array.

    Args:
        img: Warped OMR image as numpy array
        enable_debug: If True, saves debug images

    Returns:
        tuple: (roll_string, roll_digits_list)
    """
    global DEBUG_DIR
    if enable_debug:
        ensure_dir(DEBUG_DIR)

    img, rect = detect_roll_block_from_array(img)

    if enable_debug:
        x, y, rw, rh = rect
        dbg = img.copy()
        cv2.rectangle(dbg, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
        cv2.putText(
            dbg,
            "ROLL BLOCK",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_roll_block.png"), dbg)

    # Use existing decode_roll_block function with debug flag
    roll_str, roll_digits = decode_roll_block(img, rect, enable_debug=enable_debug)
    return roll_str, roll_digits


def main():
    ensure_dir(DEBUG_DIR)
    img, rect = detect_roll_block(ROLL_IMAGE)
    roll_str, roll_digits = decode_roll_block(img, rect)

    result = {"roll_number": roll_str, "digits": roll_digits}
    print(json.dumps(result, indent=2))
    print(f"Roll Number: {roll_str}")
    print(f"Debug saved to: {DEBUG_DIR}/")


if __name__ == "__main__":
    main()
