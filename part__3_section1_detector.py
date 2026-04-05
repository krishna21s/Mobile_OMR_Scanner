import cv2
import numpy as np
import json
import os


class Section1Detector:
    """
    Production-grade detector for SECTION-I (MCQ) blocks.

    DEBUG VERSION with extensive visualization and diagnostics.
    """

    def __init__(self, debug=True, output_dir="debug_output"):
        self.debug = debug
        self.output_dir = output_dir
        if debug and not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def detect_section1_blocks(self, warped):
        """Detect the 3 Section-I rectangular blocks."""
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)

        kernel = np.ones((3, 3), np.uint8)
        thick_edges = cv2.dilate(edges, kernel, iterations=3)

        contours, _ = cv2.findContours(
            thick_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        h, w = gray.shape
        rects = []

        for c in contours:
            area = cv2.contourArea(c)
            if area < (h * w) * 0.005:
                continue

            x, y, rw, rh = cv2.boundingRect(c)
            aspect = rh / float(rw)

            if aspect < 2.0:
                continue
            if y > h * 0.6:
                continue

            rects.append((x, y, rw, rh))

        rects = sorted(rects, key=lambda r: r[0])

        if len(rects) > 3:
            rects.sort(key=lambda r: r[2] * r[3], reverse=True)
            rects = rects[:3]
            rects.sort(key=lambda r: r[0])

        return rects

    def _find_first_bubble_row(self, roi_gray, expected_cols=4):
        """
        Find the Y coordinate of the first row of bubbles using edge detection.
        This helps auto-calibrate the grid.
        """
        # Use Canny to find bubble edges
        blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # Sum edges horizontally to find rows with bubble activity
        row_sums = np.sum(edges, axis=1)

        # Smooth the row sums
        kernel_size = 15
        smoothed = np.convolve(
            row_sums, np.ones(kernel_size) / kernel_size, mode="same"
        )

        # Find peaks (rows with lots of edge activity = bubble rows)
        threshold = np.max(smoothed) * 0.3

        # Find first row above threshold
        for i, val in enumerate(smoothed):
            if val > threshold:
                return i

        return 0

    def _analyze_bubble_positions(self, roi_gray, subject_name):
        """
        Analyze the ROI to find actual bubble positions using Hough Circles.
        """
        blurred = cv2.GaussianBlur(roi_gray, (9, 9), 2)

        # Detect circles
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=20,
            param1=50,
            param2=30,
            minRadius=12,
            maxRadius=25,
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))

            if self.debug:
                debug_circles = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR)
                for c in circles[0]:
                    cv2.circle(debug_circles, (c[0], c[1]), c[2], (0, 255, 0), 2)
                cv2.imwrite(
                    f"{self.output_dir}/hough_circles_{subject_name}.png", debug_circles
                )

            return circles[0]

        return None

    def evaluate_section1(
        self, warped, gray, rect, start_q, subject_name, num_questions=20
    ):
        """
        Evaluate Section-1 bubbles with extensive debugging.
        """
        results = {}

        block_x, block_y, block_w, block_h = rect

        # Extract ROI for this block
        roi_gray = gray[block_y : block_y + block_h, block_x : block_x + block_w]
        roi_color = warped[
            block_y : block_y + block_h, block_x : block_x + block_w
        ].copy()

        if self.debug:
            cv2.imwrite(f"{self.output_dir}/roi_{subject_name}_gray.png", roi_gray)

        # ============================================================
        # STEP 1: Find actual bubble positions using Hough Circles
        # ============================================================
        circles = self._analyze_bubble_positions(roi_gray, subject_name)

        # ============================================================
        # STEP 2: Calculate grid parameters from detected circles or use calibrated values
        # ============================================================

        if circles is not None and len(circles) >= 40:
            # Use detected circles to calibrate
            xs = sorted([c[0] for c in circles])
            ys = sorted([c[1] for c in circles])

            # Find column positions (should be 4 clusters)
            # Simple approach: find the 4 most common X regions
            x_hist, x_bins = np.histogram(xs, bins=20)

            # Find the minimum and maximum X of bubbles
            min_x = np.percentile(xs, 5)
            max_x = np.percentile(xs, 95)

            # Find the minimum Y (first row)
            min_y = np.percentile(ys, 2)
            max_y = np.percentile(ys, 98)

            # Calculate spacing
            col_spacing = (max_x - min_x) / 3  # 4 columns = 3 gaps
            row_spacing = (max_y - min_y) / 19  # 20 rows = 19 gaps

            first_col_x = int(min_x)
            first_row_y = int(min_y)

            # Average radius
            bubble_radius = int(np.median([c[2] for c in circles]))

            if self.debug:
                print(f"  [AUTO-CALIBRATED from {len(circles)} circles]")
                print(f"    X range: {min_x:.0f} to {max_x:.0f}")
                print(f"    Y range: {min_y:.0f} to {max_y:.0f}")
        else:
            # Fallback to manual calibration
            if self.debug:
                print(
                    f"  [USING MANUAL CALIBRATION - only {len(circles) if circles is not None else 0} circles found]"
                )

            # These values are calibrated for the specific template
            # Adjusted based on the template analysis
            first_col_x = int(block_w * 0.33)  # First bubble column
            last_col_x = int(block_w * 0.94)  # Last bubble column
            first_row_y = int(block_h * 0.045)  # First bubble row
            last_row_y = int(block_h * 0.985)  # Last bubble row

            col_spacing = (last_col_x - first_col_x) / 3
            row_spacing = (last_row_y - first_row_y) / 19
            bubble_radius = int(min(col_spacing, row_spacing) * 0.40)

        if self.debug:
            print(f"    Grid start: ({first_col_x}, {first_row_y})")
            print(f"    Spacing: col={col_spacing:.1f}, row={row_spacing:.1f}")
            print(f"    Bubble radius: {bubble_radius}")

        # ============================================================
        # STEP 3: Evaluate each bubble position
        # ============================================================
        debug_roi = roi_color.copy()
        fill_data = []  # Store for analysis

        for row in range(num_questions):
            qno = start_q + row
            row_y = int(first_row_y + row * row_spacing)

            row_fills = []
            bubble_positions = []

            for col in range(4):
                col_x = int(first_col_x + col * col_spacing)
                bubble_positions.append((col_x, row_y))

                # Sample circular region
                sample_radius = max(8, int(bubble_radius * 0.60))

                # Boundary check
                y1 = max(0, row_y - sample_radius)
                y2 = min(roi_gray.shape[0], row_y + sample_radius)
                x1 = max(0, col_x - sample_radius)
                x2 = min(roi_gray.shape[1], col_x + sample_radius)

                if y2 <= y1 or x2 <= x1:
                    row_fills.append(0)
                    continue

                # Extract ROI
                sample = roi_gray[y1:y2, x1:x2]

                # Create circular mask
                mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                cv2.circle(mask, (sample_radius, sample_radius), sample_radius, 255, -1)

                # Resize mask if needed
                if mask.shape != sample.shape:
                    mask = mask[: sample.shape[0], : sample.shape[1]]

                # Calculate mean intensity
                if mask.sum() > 0:
                    mean_val = cv2.mean(sample, mask=mask)[0]
                else:
                    mean_val = np.mean(sample)

                # Convert to fill ratio (0=white/empty, 1=black/filled)
                fill_ratio = 1.0 - (mean_val / 255.0)
                row_fills.append(fill_ratio)

            fill_data.append((qno, row_fills))

            # ============================================================
            # STEP 4: Determine marked answer
            # ============================================================
            max_fill = max(row_fills)
            min_fill = min(row_fills)
            avg_fill = np.mean(row_fills)
            spread = max_fill - min_fill

            # Adaptive thresholding
            # If there's a clear outlier (one bubble much darker), it's marked
            SPREAD_THRESHOLD = 0.15  # Minimum difference between darkest and lightest
            ABSOLUTE_MIN = (
                0.55  # Must be at least this dark to be considered (INCREASED)
            )

            marked = []
            for idx, fill in enumerate(row_fills):
                # Is this bubble significantly darker than the lightest?
                is_outlier = (fill - min_fill) > SPREAD_THRESHOLD
                # Is this bubble dark enough in absolute terms?
                is_dark = fill > ABSOLUTE_MIN
                # Is this the darkest or close to darkest?
                is_max = (max_fill - fill) < 0.05

                if is_dark and (is_outlier or (spread < 0.1 and is_max and fill > 0.6)):
                    marked.append(idx + 1)

            # Determine result
            if len(marked) == 1:
                selected = marked[0]
            elif len(marked) == 0:
                selected = "BLANK"
            else:
                # Multiple marks - return as list (multiple answers allowed in MCQ)
                # Sort the marked options for consistent output
                selected = sorted(marked)

            results[qno] = selected

            # Debug visualization on ROI
            for col, (cx, cy) in enumerate(bubble_positions):
                fill = row_fills[col]
                opt = col + 1

                # Check if this option is selected
                is_selected = False
                if isinstance(selected, list):
                    is_selected = opt in selected
                elif selected != "BLANK":
                    is_selected = opt == selected

                if is_selected:
                    if isinstance(selected, list):
                        color = (0, 165, 255)  # Orange = multiple selected
                    else:
                        color = (0, 255, 0)  # Green = single selected
                    thickness = 2
                else:
                    color = (180, 180, 180)  # Gray
                    thickness = 1

                cv2.circle(debug_roi, (cx, cy), bubble_radius, color, thickness)

                # Show fill value
                cv2.putText(
                    debug_roi,
                    f"{fill:.2f}",
                    (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 0, 0),
                    1,
                )

            # Show question number and result
            cv2.putText(
                debug_roi,
                f"Q{qno}={selected}",
                (5, row_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

        # Save debug ROI
        if self.debug:
            cv2.imwrite(f"{self.output_dir}/grid_{subject_name}.png", debug_roi)

            # Save fill data analysis
            print(f"\n    Fill values for {subject_name}:")
            for qno, fills in fill_data[:5]:  # Show first 5
                print(f"      Q{qno}: {[f'{f:.2f}' for f in fills]} -> {results[qno]}")
            print(f"      ... (see grid_{subject_name}.png for all)")

        return results

    def run(self, warped):
        """Main entry point."""
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        rects = self.detect_section1_blocks(warped)

        if self.debug:
            print(f"Detected {len(rects)} Section-1 blocks")
            for i, r in enumerate(rects):
                print(f"  Block {i}: x={r[0]}, y={r[1]}, w={r[2]}, h={r[3]}")

        all_results = {}

        # Create a single debug image for all sections
        debug_full = warped.copy()

        starts = [1, 26, 51]
        subjects = ["physics", "chemistry", "maths"]

        for idx, (rect, start, subject) in enumerate(zip(rects, starts, subjects)):
            print(f"\n{'='*50}")
            print(f"Processing {subject.upper()} Section-I (Q{start}-{start+19})")
            print(f"{'='*50}")

            results = self.evaluate_section1(warped, gray, rect, start, subject, 20)
            all_results.update(results)

            # Draw block boundary on full debug image
            x, y, w, h = rect
            cv2.rectangle(debug_full, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                debug_full,
                f"{subject.upper()} Q{start}-{start+19}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        if self.debug:
            cv2.imwrite(f"{self.output_dir}/full_debug.png", debug_full)

        return json.dumps(all_results, indent=2), debug_full


# ----------------------------------------------------------------------
# TEST WITH GROUND TRUTH
# ----------------------------------------------------------------------
if __name__ == "__main__":
    img = cv2.imread("omr_corrected_warp.jpg")

    if img is None:
        print("ERROR: Cannot read omr_corrected_warp.jpg")
        exit(1)

    detector = Section1Detector(debug=True, output_dir="debug_output")
    result_json, debug_img = detector.run(img)

    results = json.loads(result_json)

    print("\n" + "=" * 60)
    print("SECTION-1 RESULTS:")
    print("=" * 60)

    # Ground truth for Physics
    ground_truth = {
        1: 2,
        2: 3,
        3: 2,
        4: 4,
        5: 1,
        6: 2,
        7: 3,
        8: 2,
        9: 1,
        10: 4,
        11: 2,
        12: 3,
        13: 1,
        14: 3,
        15: 3,
        16: "BLANK",
        17: 1,
        18: 3,
        19: 4,
        20: 1,
    }

    print("\nPHYSICS VERIFICATION:")
    print("-" * 40)

    correct = 0
    wrong_list = []

    for qno in range(1, 21):
        expected = ground_truth[qno]
        detected = results.get(str(qno), "N/A")

        if isinstance(detected, str) and detected.isdigit():
            detected = int(detected)

        if detected == expected:
            correct += 1
            status = "✓"
        else:
            wrong_list.append(qno)
            status = "✗"

        print(f"  Q{qno:2d}: Expected={expected}, Detected={detected} {status}")

    print(f"\nAccuracy: {correct}/20 = {100*correct/20:.1f}%")
    print(f"Wrong questions: {wrong_list}")

    print(f"\nDebug images saved to: debug_output/")
    print("  - roi_physics_gray.png (grayscale ROI)")
    print("  - hough_circles_physics.png (detected circles)")
    print("  - grid_physics.png (grid overlay with fill values)")
    print("  - full_debug.png (all sections)")
