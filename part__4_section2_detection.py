"""
SECTION-2 DETECTOR for OMR Sheet (Numerical Answer Type)
=========================================================
PRODUCTION-READY VERSION

Design Principles:
1. Anchor-based geometry - all positions relative to detected features
2. Adaptive thresholding - no hardcoded pixel values
3. Normalized coordinates - scale-invariant detection
4. Ellipse-aware bubble detection for sign bubbles
5. Statistical outlier detection for filled bubbles
"""

import cv2
import numpy as np
import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

# =============================================================================
# CONFIGURATION
# =============================================================================
DEBUG_DIR = "debug_section2"
WARP_IMAGE = "omr_corrected_warp.jpg"

QUESTIONS_PER_BLOCK = 5
DIGIT_BOXES_PER_Q = 4
BUBBLE_ROWS = 5


@dataclass
class GeometryConfig:
    """
    Normalized geometry ratios - independent of actual pixel dimensions.
    All values are ratios relative to detected anchor sizes.
    """

    # Bubble sampling radius relative to box width
    bubble_radius_ratio: float = 0.28

    # Column offset (distance from box center to each bubble column)
    col_offset_ratio: float = 0.35

    # Vertical: gap from box bottom to first bubble center
    bubble_start_ratio: float = 0.54

    # Vertical: spacing between bubble row centers
    row_spacing_ratio: float = 0.70

    # Sign bubble: horizontal offset from first box's left edge
    sign_x_offset_ratio: float = 0.52

    # Sign bubble aspect ratio tolerance (width/height) - for oval detection
    sign_aspect_min: float = 0.70
    sign_aspect_max: float = 1.30

    # ADD THIS: Minimum threshold for sign bubble (higher due to printed - symbol)
    sign_min_threshold: float = 0.45  # Increase from default 0.35


# =============================================================================
# ADAPTIVE THRESHOLDING ENGINE
# =============================================================================
class AdaptiveThresholder:
    """
    Adaptive threshold calculator that adjusts based on local image statistics.
    Avoids hardcoded threshold values.
    """

    @staticmethod
    def calculate_fill_threshold(
        fill_values: List[float], min_absolute: float = 0.35, sensitivity: float = 2.0
    ) -> float:
        """
        Calculate adaptive threshold based on statistical analysis of fill values.

        Uses median + k*MAD (Median Absolute Deviation) approach which is
        robust to outliers (filled bubbles).
        """
        if not fill_values or len(fill_values) < 2:
            return min_absolute

        arr = np.array(fill_values)
        median = np.median(arr)
        mad = np.median(np.abs(arr - median))

        # Threshold = median + sensitivity * MAD
        # This adapts to the local "unfilled" baseline
        adaptive_threshold = median + sensitivity * max(mad, 0.05)

        # Ensure minimum threshold
        return max(adaptive_threshold, min_absolute)

    @staticmethod
    def detect_filled_statistical(
        fills: List[float], baseline_fills: Optional[List[float]] = None
    ) -> Optional[int]:
        """
        Detect filled bubble using statistical outlier detection.

        Strategy:
        1. If baseline provided, use it to establish "unfilled" reference
        2. Otherwise, assume most bubbles are unfilled and find outlier
        3. Use Z-score like approach with MAD for robustness
        """
        if not fills:
            return None

        arr = np.array(fills)
        max_fill = np.max(arr)
        min_fill = np.min(arr)
        spread = max_fill - min_fill

        # Calculate local statistics
        median = np.median(arr)
        mad = np.median(np.abs(arr - median))

        # Dynamic threshold based on spread
        if spread < 0.08:
            # Very uniform - likely all unfilled
            if max_fill < 0.40:
                return None
            # Or all similarly dark (unusual)
            threshold = 0.45
        else:
            # Normal case - use adaptive threshold
            threshold = median + max(1.5 * mad, 0.10)

        # Find candidates above threshold
        marked = []
        for idx, fill in enumerate(arr):
            # Must be significantly above the minimum
            relative_diff = fill - min_fill
            is_outlier = relative_diff > 0.12
            is_dark_enough = fill > max(threshold, 0.38)

            if is_dark_enough and is_outlier:
                marked.append((idx, fill))

        if len(marked) == 0:
            return None
        elif len(marked) == 1:
            return marked[0][0]
        else:
            # Multiple candidates - return darkest
            return max(marked, key=lambda x: x[1])[0]


# =============================================================================
# GEOMETRY ENGINE - ANCHOR-BASED POSITIONING
# =============================================================================
class GeometryEngine:
    """
    Handles all position calculations using relative/normalized coordinates.
    Never uses absolute pixel positions - always relative to detected anchors.
    """

    def __init__(self, config: GeometryConfig):
        self.config = config

    def compute_bubble_positions(
        self, box_cx: int, box_bottom: int, box_width: float, box_height: float
    ) -> Dict:
        """
        Compute all bubble positions relative to a detected digit box.

        Returns dict with:
        - col1_x: X position for left column (digits 1-5)
        - col2_x: X position for right column (digits 6-0)
        - row_ys: List of Y positions for each row
        - bubble_radius: Sampling radius
        """
        bubble_radius = int(box_width * self.config.bubble_radius_ratio)
        col_offset = int(box_width * self.config.col_offset_ratio)

        col1_x = int(box_cx - col_offset)
        col2_x = int(box_cx + col_offset)

        # First bubble Y position
        start_y = int(box_bottom + box_height * self.config.bubble_start_ratio)
        row_spacing = int(box_height * self.config.row_spacing_ratio)

        row_ys = [start_y + i * row_spacing for i in range(BUBBLE_ROWS)]

        return {
            "col1_x": col1_x,
            "col2_x": col2_x,
            "row_ys": row_ys,
            "bubble_radius": bubble_radius,
            "row_spacing": row_spacing,
        }

    def compute_sign_position(
        self,
        first_box_x: int,
        first_box_bottom: int,
        box_width: float,
        box_height: float,
        row_spacing: int,
    ) -> Tuple[int, int, int]:
        """
        Compute sign bubble position relative to first digit box.

        Returns: (sign_x, sign_y, sign_radius)
        """
        sign_radius = int(box_width * self.config.bubble_radius_ratio)

        # X: to the left of first box
        sign_x = int(first_box_x - box_width * self.config.sign_x_offset_ratio)
        sign_x = max(sign_radius + 2, sign_x)

        # Y: aligned with middle row (row 3, index 2)
        start_y = int(first_box_bottom + box_height * self.config.bubble_start_ratio)
        sign_y = start_y + 2 * row_spacing

        return sign_x, sign_y, sign_radius


# =============================================================================
# DIGIT BOX DETECTOR - ROBUST SQUARE DETECTION
# =============================================================================
class DigitBoxDetector:
    """
    Detects square digit boxes using contour analysis with shape filtering.
    """

    def __init__(self, debug_dir: str = DEBUG_DIR):
        self.debug_dir = debug_dir

    def detect(
        self, block_gray: np.ndarray, debug_prefix: str = ""
    ) -> List[List[Dict]]:
        """
        Detect digit boxes and group them by row.

        Returns: List of rows, each row is a list of box dicts
        """
        h, w = block_gray.shape

        # Adaptive size expectations based on block width
        expected_size = w * 0.11
        min_size = int(expected_size * 0.50)
        max_size = int(expected_size * 1.80)

        # Adaptive thresholding for varying lighting
        blurred = cv2.GaussianBlur(block_gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
        )

        # Also try Otsu for comparison
        _, binary_otsu = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Combine both approaches
        binary_combined = cv2.bitwise_or(binary, binary_otsu)

        contours, _ = cv2.findContours(
            binary_combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        debug_img = cv2.cvtColor(block_gray, cv2.COLOR_GRAY2BGR)

        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)

            # Size filter (relative)
            if not (min_size <= cw <= max_size and min_size <= ch <= max_size):
                continue

            # Aspect ratio (squares)
            aspect = cw / float(ch)
            if not (0.65 < aspect < 1.55):
                continue

            # Shape analysis
            area = cv2.contourArea(c)
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue

            # Circularity: circles ≈ 1.0, squares ≈ 0.785
            circularity = 4 * np.pi * area / (perimeter * perimeter)

            # Filter out circles (bubbles) - MORE STRICT threshold
            if circularity > 0.82:
                continue

            # NEW: Polygon approximation check - squares have ~4 corners
            epsilon = 0.04 * perimeter
            approx = cv2.approxPolyDP(c, epsilon, True)
            num_vertices = len(approx)

            # Squares should approximate to 4-6 vertices
            # Circles approximate to many more vertices (8+)
            if num_vertices < 4 or num_vertices > 6:
                continue

            # Solidity check
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
            solidity = area / hull_area

            # Boxes should have high solidity
            if solidity < 0.7:
                continue

            # Rectangularity: how well it fills its bounding box
            rect_area = cw * ch
            rectangularity = area / rect_area
            if rectangularity < 0.4:
                continue

            # NEW: Position filter - boxes should be in the TOP portion of each question area
            # This helps reject bubbles which are always BELOW the boxes
            # Skip this for now as it's complex - the above filters should be enough

            cx, cy = x + cw // 2, y + ch // 2
            candidates.append(
                {
                    "x": x,
                    "y": y,
                    "w": cw,
                    "h": ch,
                    "cx": cx,
                    "cy": cy,
                    "circularity": circularity,
                    "solidity": solidity,
                    "num_vertices": num_vertices,  # Store for debugging
                }
            )

            cv2.rectangle(debug_img, (x, y), (x + cw, y + ch), (0, 255, 0), 1)

        if debug_prefix:
            cv2.imwrite(
                os.path.join(self.debug_dir, f"{debug_prefix}_boxes.png"), debug_img
            )

        # Group into rows
        return self._group_into_rows(candidates, expected_size)


    def _group_into_rows(
        self, candidates: List[Dict], expected_size: float
    ) -> List[List[Dict]]:
        """Group detected boxes into rows by Y coordinate."""
        if not candidates:
            return []

        candidates.sort(key=lambda c: c["cy"])
        row_threshold = expected_size * 1.2

        rows = []
        current_row = [candidates[0]]

        for cand in candidates[1:]:
            if (
                abs(cand["cy"] - np.mean([c["cy"] for c in current_row]))
                < row_threshold
            ):
                current_row.append(cand)
            else:
                rows.append(current_row)
                current_row = [cand]
        rows.append(current_row)

        # Validate and filter rows
        valid_rows = []
        for row in rows:
            row.sort(key=lambda c: c["cx"])

            if len(row) >= 3:  # Accept 3-4 boxes
                # Take rightmost 4 if more than 4
                if len(row) > 4:
                    row = sorted(row, key=lambda c: c["w"] * c["h"], reverse=True)[:4]
                    row.sort(key=lambda c: c["cx"])
                valid_rows.append(row[:4])

        valid_rows.sort(key=lambda r: r[0]["cy"])
        return valid_rows


# =============================================================================
# BUBBLE SAMPLER - HANDLES CIRCULAR AND ELLIPTICAL BUBBLES
# =============================================================================
class BubbleSampler:
    """
    Samples bubble fill ratios with support for both circular and elliptical shapes.
    """

    @staticmethod
    def sample_circular(gray: np.ndarray, cx: int, cy: int, radius: int) -> float:
        """Sample fill ratio for circular bubble."""
        h, w = gray.shape
        y1, y2 = max(0, cy - radius), min(h, cy + radius)
        x1, x2 = max(0, cx - radius), min(w, cx + radius)

        if y2 <= y1 or x2 <= x1:
            return 0.0

        sample = gray[y1:y2, x1:x2]
        mask = np.zeros_like(sample, dtype=np.uint8)
        center = ((x2 - x1) // 2, (y2 - y1) // 2)
        cv2.circle(mask, center, min(radius, center[0], center[1]), 255, -1)

        if mask.sum() == 0:
            return 0.0

        mean_val = cv2.mean(sample, mask=mask)[0]
        return 1.0 - (mean_val / 255.0)

    @staticmethod
    def sample_elliptical(
        gray: np.ndarray, cx: int, cy: int, radius: int, aspect_ratio: float = 0.85
    ) -> float:
        """
        Sample fill ratio for elliptical bubble (like sign bubbles).
        aspect_ratio < 1 means narrower horizontally.
        """
        h, w = gray.shape
        rx = int(radius * aspect_ratio)  # Horizontal radius (narrower)
        ry = radius  # Vertical radius

        y1, y2 = max(0, cy - ry), min(h, cy + ry)
        x1, x2 = max(0, cx - rx), min(w, cx + rx)

        if y2 <= y1 or x2 <= x1:
            return 0.0

        sample = gray[y1:y2, x1:x2]
        mask = np.zeros_like(sample, dtype=np.uint8)
        center = ((x2 - x1) // 2, (y2 - y1) // 2)
        axes = (min(rx, center[0]), min(ry, center[1]))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

        if mask.sum() == 0:
            return 0.0

        mean_val = cv2.mean(sample, mask=mask)[0]
        return 1.0 - (mean_val / 255.0)


# =============================================================================
# MAIN SECTION 2 DETECTOR
# =============================================================================
class Section2Detector:
    """
    Production-ready Section 2 detector with:
    - Anchor-based geometry
    - Adaptive thresholding
    - Ellipse-aware sign bubble detection
    """

    def __init__(self, debug: bool = True):
        self.debug = debug
        self.debug_dir = DEBUG_DIR
        self.config = GeometryConfig()
        self.geometry = GeometryEngine(self.config)
        self.box_detector = DigitBoxDetector(self.debug_dir)
        self.thresholder = AdaptiveThresholder()

        if debug:
            os.makedirs(self.debug_dir, exist_ok=True)

    def detect_blocks(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect Section 2 blocks using horizontal bar detection."""
        h, w = gray.shape
        y_start, y_end = int(h * 0.42), int(h * 0.90)

        roi = gray[y_start:y_end, :]

        # Adaptive threshold for bar detection
        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
        horizontal = cv2.dilate(
            horizontal, cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3)), iterations=1
        )

        contours, _ = cv2.findContours(
            horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        bars = []
        min_bar_width = w * 0.08
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if cw < min_bar_width or ch > 25 or cw / max(ch, 1) < 8:
                continue
            bars.append(
                {"y": y_start + y + ch // 2, "cx": x + cw // 2, "x1": x, "x2": x + cw}
            )

        if not bars:
            return self._fallback_blocks(gray)

        # Group bars into columns
        bars.sort(key=lambda b: b["cx"])
        columns = []
        current = [bars[0]]

        for bar in bars[1:]:
            if abs(bar["cx"] - current[0]["cx"]) < w * 0.15:
                current.append(bar)
            else:
                columns.append(current)
                current = [bar]
        columns.append(current)

        # Build blocks from columns
        blocks = []
        half_w = int(w * 0.115)

        for col in columns:
            if len(col) < 2:
                continue
            col.sort(key=lambda b: b["y"])
            cx = (col[0]["cx"] + col[1]["cx"]) // 2

            x1 = max(0, cx - half_w)
            x2 = min(w, cx + half_w)
            y1 = max(0, col[0]["y"] - 8)
            y2 = col[1]["y"] + 8

            blocks.append((x1, y1, x2 - x1, y2 - y1))

        blocks.sort(key=lambda b: b[0])
        return blocks[:3] if len(blocks) >= 3 else self._fallback_blocks(gray)

    def _fallback_blocks(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Fallback block positions if bar detection fails."""
        h, w = gray.shape
        top_y = int(h * 0.45)
        bottom_y = int(h * 0.868)
        bw = int(w * 0.21)
        centers = [int(w * 0.135), int(w * 0.46), int(w * 0.80)]
        return [(max(0, c - bw // 2), top_y, bw, bottom_y - top_y) for c in centers]

    def deskew_block(
        self, block_gray: np.ndarray, block_color: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Detect rotation angle from horizontal bars and deskew the block.
        This is a PRE-PROCESSING step - all existing geometry logic remains unchanged.
        """
        h, w = block_gray.shape

        # Detect angle from horizontal lines (top/bottom bars)
        angle = self._detect_skew_angle(block_gray)

        if angle is None:
            angle = 0.0

        # Clamp angle to reasonable range (avoid wild rotations)
        angle = np.clip(angle, -10, 10)

        if abs(angle) < 0.3:
            # Negligible rotation, skip deskew
            return block_gray, block_color, 0.0

        print(f"    Deskew angle: {angle:.2f}°")

        # Rotate around center
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Apply rotation
        deskewed_gray = cv2.warpAffine(
            block_gray,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        deskewed_color = cv2.warpAffine(
            block_color,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        return deskewed_gray, deskewed_color, angle

    def _detect_skew_angle(self, block_gray: np.ndarray) -> Optional[float]:
        """
        Detect rotation angle from horizontal bars using Hough Line Transform.
        """
        h, w = block_gray.shape

        # Focus on top region where horizontal bar is (first 12% of block)
        top_region = block_gray[0 : int(h * 0.12), :]

        if top_region.size == 0:
            return None

        # Edge detection
        edges = cv2.Canny(top_region, 50, 150, apertureSize=3)

        # Hough Line Transform
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=30,
            minLineLength=int(w * 0.3),
            maxLineGap=10,
        )

        if lines is None:
            return None

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            if dx == 0:
                continue
            angle = np.degrees(np.arctan2(y2 - y1, dx))
            # Only consider near-horizontal lines (within ±15 degrees)
            if abs(angle) < 15:
                angles.append(angle)

        if angles:
            # Use median to be robust to outliers
            return np.median(angles)
        return None

    def process_block(
        self,
        block_gray: np.ndarray,
        block_color: np.ndarray,
        q_start: int,
        subject: str,
    ) -> Tuple[Dict, np.ndarray]:
        """Process a single Section 2 block."""

        # === ADD THIS ONE LINE ===
        block_gray, block_color, _ = self.deskew_block(block_gray, block_color)
        # === END ===

        h, w = block_gray.shape
        results = {}
        debug_img = block_color.copy()

        # Step 1: Detect digit boxes
        box_rows = self.box_detector.detect(block_gray, f"block_{subject}")

        if len(box_rows) < QUESTIONS_PER_BLOCK:
            print(
                f"    WARNING: Detected {len(box_rows)} rows, expected {QUESTIONS_PER_BLOCK}"
            )

        # Step 2: Calculate reference dimensions from detected boxes
        all_boxes = [box for row in box_rows for box in row]
        if all_boxes:
            ref_box_w = np.median([b["w"] for b in all_boxes])
            ref_box_h = np.median([b["h"] for b in all_boxes])
        else:
            ref_box_w = w * 0.10
            ref_box_h = w * 0.10

        print(f"    Reference box size: {ref_box_w:.1f} x {ref_box_h:.1f}")

        # Step 3: Collect baseline fill values for adaptive thresholding
        all_fills = []

        # Step 4: Process each question
        for q_idx in range(QUESTIONS_PER_BLOCK):
            qno = q_start + q_idx

            if q_idx >= len(box_rows):
                results[qno] = "DETECTION_ERROR"
                continue

            row = box_rows[q_idx]
            digit_values = []

            for d_idx in range(min(4, len(row))):
                box = row[d_idx]

                # Draw detected box
                cv2.rectangle(
                    debug_img,
                    (box["x"], box["y"]),
                    (box["x"] + box["w"], box["y"] + box["h"]),
                    (0, 255, 255),
                    2,
                )

                # Compute bubble positions using geometry engine
                positions = self.geometry.compute_bubble_positions(
                    box["cx"], box["y"] + box["h"], ref_box_w, ref_box_h
                )

                col1_fills = []
                col2_fills = []

                for row_idx, row_y in enumerate(positions["row_ys"]):
                    fill1 = BubbleSampler.sample_circular(
                        block_gray,
                        positions["col1_x"],
                        row_y,
                        positions["bubble_radius"],
                    )
                    fill2 = BubbleSampler.sample_circular(
                        block_gray,
                        positions["col2_x"],
                        row_y,
                        positions["bubble_radius"],
                    )

                    col1_fills.append(fill1)
                    col2_fills.append(fill2)
                    all_fills.extend([fill1, fill2])

                    # Debug visualization
                    r = positions["bubble_radius"]
                    cv2.circle(
                        debug_img, (positions["col1_x"], row_y), r, (255, 0, 0), 1
                    )
                    cv2.circle(
                        debug_img, (positions["col2_x"], row_y), r, (0, 255, 0), 1
                    )
                    cv2.putText(
                        debug_img,
                        f"{fill1:.2f}",
                        (positions["col1_x"] - 14, row_y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.20,
                        (255, 0, 0),
                        1,
                    )
                    cv2.putText(
                        debug_img,
                        f"{fill2:.2f}",
                        (positions["col2_x"] + 2, row_y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.20,
                        (0, 255, 0),
                        1,
                    )

                # Detect filled bubbles using adaptive method
                idx1 = self.thresholder.detect_filled_statistical(col1_fills)
                idx2 = self.thresholder.detect_filled_statistical(col2_fills)

                # Determine digit value
                if idx1 is not None and idx2 is None:
                    digit_val = idx1 + 1
                elif idx2 is not None and idx1 is None:
                    digit_val = (idx2 + 6) % 10
                elif idx1 is not None and idx2 is not None:
                    digit_val = (
                        idx1 + 1
                        if max(col1_fills) > max(col2_fills)
                        else (idx2 + 6) % 10
                    )
                else:
                    digit_val = None

                digit_values.append(digit_val)

            # Pad if less than 4 boxes detected
            while len(digit_values) < 4:
                digit_values.append(None)

            # Sign bubble detection (elliptical)
            if row:
                first_box = row[0]
                sign_x, sign_y, sign_r = self.geometry.compute_sign_position(
                    first_box["x"],
                    first_box["y"] + first_box["h"],
                    ref_box_w,
                    ref_box_h,
                    positions["row_spacing"],
                )

                # Use elliptical sampling for sign bubble
                sign_fill = BubbleSampler.sample_elliptical(
                    block_gray, sign_x, sign_y, sign_r, aspect_ratio=0.85
                )

                # Adaptive threshold for sign
                sign_threshold = self.thresholder.calculate_fill_threshold(
                    all_fills, min_absolute=0.45, sensitivity=2.0
                )
                is_negative = sign_fill > sign_threshold

                # Debug
                sign_color = (0, 0, 255) if is_negative else (128, 128, 128)
                cv2.ellipse(
                    debug_img,
                    (sign_x, sign_y),
                    (int(sign_r * 0.85), sign_r),
                    0,
                    0,
                    360,
                    sign_color,
                    2,
                )
                cv2.putText(
                    debug_img,
                    f"S:{sign_fill:.2f}",
                    (sign_x - 20, sign_y - sign_r - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.25,
                    sign_color,
                    1,
                )
            else:
                is_negative = False

            # Build answer
            answer = self._build_number(digit_values, is_negative)
            results[qno] = answer

            # Debug label
            if row:
                cv2.putText(
                    debug_img,
                    f"Q{qno}={answer}",
                    (5, row[0]["cy"]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1,
                )

            print(f"    Q{qno}: {digit_values} neg={is_negative} -> {answer}")

        return results, debug_img

    def _build_number(self, digits: List[Optional[int]], is_negative: bool) -> str:
        """Build number string from digits."""
        parts = [str(d) if d is not None else "" for d in digits]
        num_str = "".join(parts).strip()

        if not num_str:
            return "BLANK"
        return f"-{num_str}" if is_negative else num_str

    def run(self, image_path: str) -> Dict:
        """Main entry point."""
        img = cv2.imread(image_path)
        if img is None:
            raise RuntimeError(f"Cannot read {image_path}")

        return self.run_from_array(img)
    
    def run_from_array(self, img: np.ndarray) -> Dict:
        """Run detection from image array instead of file path."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print(f"Image: {img.shape[1]}x{img.shape[0]}")

        blocks = self.detect_blocks(gray)
        print(f"Detected {len(blocks)} blocks")

        q_starts = [21, 46, 71]
        subjects = ["PHYSICS_II", "CHEMISTRY_II", "MATHS_II"]

        all_results = {}
        debug_full = img.copy()

        for (x, y, w, h), q_start, subject in zip(blocks, q_starts, subjects):
            print(f"\n{'='*50}")
            print(f"{subject} (Q{q_start}-{q_start + 4})")
            print(f"{'='*50}")

            block_gray = gray[y : y + h, x : x + w]
            block_color = img[y : y + h, x : x + w].copy()

            if self.debug:
                cv2.imwrite(
                    os.path.join(self.debug_dir, f"block_{subject}_gray.png"),
                    block_gray,
                )

            results, debug_block = self.process_block(
                block_gray, block_color, q_start, subject
            )
            all_results.update(results)

            if self.debug:
                cv2.imwrite(
                    os.path.join(self.debug_dir, f"grid_{subject}.png"), debug_block
                )

            cv2.rectangle(debug_full, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                debug_full,
                subject,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        if self.debug:
            cv2.imwrite(os.path.join(self.debug_dir, "section2_final.png"), debug_full)

        print("\n" + "=" * 60)
        print("SECTION 2 RESULTS:")
        print("=" * 60)
        print(json.dumps(all_results, indent=2))

        return all_results


# =============================================================================
# ENTRY POINT
# =============================================================================
def run():
    detector = Section2Detector(debug=True)
    return detector.run(WARP_IMAGE)


if __name__ == "__main__":
    run()
