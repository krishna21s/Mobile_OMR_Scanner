import cv2
import numpy as np
import os

# -------------------------------------------------
# Configurable inputs
# -------------------------------------------------
INPUT_PATH = "omr1.jpg"  # change as needed
OUTPUT_WARP = "omr_corrected_warp.jpg"
DEBUG_DIR = "debug_warp"

# Quality gates
MIN_SIDE_HARD_STOP = 1100  # stop if min(h, w) below this (very low-res)
MIN_SHARPNESS_STOP = 25.0  # variance of Laplacian; stop if blur too high

# Preflight / upscale thresholds (for acceptable-but-low-res)
MIN_SIDE_OK = 1600  # if min(h, w) < this, consider low-res
TARGET_MIN_SIDE = 2400  # upscale so min side reaches this (clamped)
MAX_UPSCALE = 2.5  # safety clamp for scale factor

# Marker detection filters
MIN_AREA_RATIO = 0.0005  # more permissive
ASPECT_TOL = 0.50  # accept aspect ratios in [1-0.5, 1+0.5]
MIN_SOLIDITY = 0.65
MIN_SIZE_FRAC = 0.012  # min box width/height vs min(image_w, image_h), more permissive
MAX_CANDIDATES = 30  # keep top N candidates before quadrant picking


# -------------------------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def sharpness_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def preflight_checks(img: np.ndarray):
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE_HARD_STOP:
        raise RuntimeError(
            f"Image resolution too low ({w}x{h}). Please capture closer/HD."
        )
    sh = sharpness_score(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if sh < MIN_SHARPNESS_STOP:
        raise RuntimeError(f"Image too blurry (sharpness {sh:.1f}). Please recapture.")


def preflight_and_upscale(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    
    # Only save debug images if DEBUG_DIR exists (i.e., debug mode is enabled)
    if os.path.exists(DEBUG_DIR):
        cv2.imwrite(os.path.join(DEBUG_DIR, "preflight_before.png"), img)

    min_side = min(h, w)
    if min_side < MIN_SIDE_OK:
        scale = max(TARGET_MIN_SIDE / float(min_side), 1.0)
        scale = min(scale, MAX_UPSCALE)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        # Mild sharpen after upscale
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img = cv2.addWeighted(img, 1.25, img, -0.25, 0)

    if os.path.exists(DEBUG_DIR):
        cv2.imwrite(os.path.join(DEBUG_DIR, "preflight_after.png"), img)
    return img


# --------- UPDATED SHEET CROP (ONLY THIS PART WAS CHANGED) ----------
def auto_crop_document(img: np.ndarray):
    """
    Find the sheet and crop it out.
    Strategy:
      1) Bright-sheet mask via adaptive threshold (invert) + morphology.
      2) Largest contour as primary crop.
      3) Fallback to Canny+minAreaRect if needed.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 1: Bright-mask (sheet is bright)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Adaptive threshold to isolate bright page
    mask = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 5
    )
    mask_inv = cv2.bitwise_not(mask)
    # Clean and close gaps
    mask_inv = cv2.morphologyEx(
        mask_inv, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2
    )
    mask_inv = cv2.dilate(mask_inv, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dbg = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(dbg, contours, -1, (0, 0, 255), 1)

    best = None
    best_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if (
            area < 0.05 * h * w
        ):  # lower threshold to catch sheet even with big background
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and area > best_area:
            best_area = area
            best = approx

    if best is not None:
        cv2.drawContours(dbg, [best], -1, (0, 255, 0), 3)
        if os.path.exists(DEBUG_DIR):
            cv2.imwrite(os.path.join(DEBUG_DIR, "doc_mask.png"), dbg)

        pts = best.reshape(4, 2).astype(np.float32)
        rect = order_points(pts)
        (tl, tr, br, bl) = rect
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = int(max(widthA, widthB))
        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = int(max(heightA, heightB))

        dst = np.array(
            [
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1],
            ],
            dtype="float32",
        )
        M = cv2.getPerspectiveTransform(rect, dst)
        cropped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))
        if os.path.exists(DEBUG_DIR):
            cv2.imwrite(os.path.join(DEBUG_DIR, "doc_cropped.png"), cropped)
        return cropped

    # Fallback: Canny + largest minAreaRect
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_rect = None
    best_rect_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.05 * h * w:
            continue
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        if area > best_rect_area:
            best_rect_area = area
            best_rect = box

    cv2.drawContours(dbg, contours, -1, (255, 0, 0), 1)
    if best_rect is not None:
        cv2.drawContours(dbg, [best_rect], -1, (0, 255, 255), 3)
        if os.path.exists(DEBUG_DIR):
            cv2.imwrite(os.path.join(DEBUG_DIR, "doc_mask.png"), dbg)
        rect_pts = order_points(best_rect.astype(np.float32))
        (tl, tr, br, bl) = rect_pts
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = int(max(widthA, widthB))
        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = int(max(heightA, heightB))
        dst = np.array(
            [
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1],
            ],
            dtype="float32",
        )
        M = cv2.getPerspectiveTransform(rect_pts, dst)
        cropped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))
        if os.path.exists(DEBUG_DIR):
            cv2.imwrite(os.path.join(DEBUG_DIR, "doc_cropped.png"), cropped)
        return cropped

    if os.path.exists(DEBUG_DIR):
        cv2.imwrite(os.path.join(DEBUG_DIR, "doc_mask.png"), dbg)
    return img  # fallback


# -------------------------------------------------------------------


def collect_candidates(bin_img: np.ndarray, orig: np.ndarray):
    h, w = bin_img.shape[:2]
    img_area = h * w
    min_size = MIN_SIZE_FRAC * min(h, w)

    contours, _ = cv2.findContours(bin_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < img_area * MIN_AREA_RATIO:
            continue

        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        (x, y, bw, bh) = cv2.boundingRect(box)

        if bw < min_size or bh < min_size:
            continue

        aspect = bw / float(bh) if bh > 0 else 0
        aspect_ok = (1 - ASPECT_TOL) <= aspect <= (1 + ASPECT_TOL)

        hull = cv2.convexHull(c)
        solidity = area / cv2.contourArea(hull) if cv2.contourArea(hull) > 0 else 0
        solidity_ok = solidity >= MIN_SOLIDITY

        if not (aspect_ok and solidity_ok):
            continue

        score = area * (2.0 - abs(1 - aspect))
        candidates.append((score, box))

    candidates = sorted(candidates, key=lambda x: x[0], reverse=True)[:MAX_CANDIDATES]
    return [c[1] for c in candidates]


def pick_quadrant_markers(boxes, img_shape):
    h, w = img_shape[:2]
    corners = {
        "tl": np.array([0, 0]),
        "tr": np.array([w, 0]),
        "br": np.array([w, h]),
        "bl": np.array([0, h]),
    }
    chosen = {}
    used = set()

    def box_center(b):
        M = cv2.moments(b)
        return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])

    for key, corner_pt in corners.items():
        best_idx = None
        best_dist = 1e12
        for idx, b in enumerate(boxes):
            if idx in used:
                continue
            c = box_center(b)
            # Corner gating to avoid middle picks
            if key == "tl" and (c[0] > 0.7 * w or c[1] > 0.7 * h):
                continue
            if key == "tr" and (c[0] < 0.3 * w or c[1] > 0.7 * h):
                continue
            if key == "br" and (c[0] < 0.3 * w or c[1] < 0.3 * h):
                continue
            if key == "bl" and (c[0] > 0.7 * w or c[1] < 0.3 * h):
                continue

            dist = np.linalg.norm(corner_pt - c)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is not None:
            chosen[key] = boxes[best_idx]
            used.add(best_idx)

    remaining = [b for i, b in enumerate(boxes) if i not in used]
    for key in ["tl", "tr", "br", "bl"]:
        if key not in chosen and remaining:
            chosen[key] = remaining.pop(0)

    if len(chosen) != 4:
        raise RuntimeError(
            f"Could not pick 4 markers (got {len(chosen)}). Check markers_detected.png"
        )

    ordered = [chosen["tl"], chosen["tr"], chosen["br"], chosen["bl"]]
    return ordered


def warp_from_markers(img: np.ndarray, boxes):
    centers = []
    for b in boxes:
        M = cv2.moments(b)
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        centers.append([cX, cY])

    pts = np.array(centers, dtype="float32")
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    maxWidth = max(maxWidth, 1200)
    maxHeight = max(maxHeight, 1600)

    dst = np.array(
        [
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1],
        ],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warp = cv2.warpPerspective(img, M, (maxWidth, maxHeight))
    return warp, rect


def main():
    ensure_dir(DEBUG_DIR)
    img = cv2.imread(INPUT_PATH)
    if img is None:
        raise RuntimeError(f"Cannot read {INPUT_PATH}")

    preflight_checks(img)  # sharpness + min side gate
    img = preflight_and_upscale(img)
    img = auto_crop_document(img)  # remove background/clipboard if possible

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Contrast boost
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # Binary for markers
    _, thresh = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    cv2.imwrite(os.path.join(DEBUG_DIR, "thresh_markers.png"), thresh)

    candidates = collect_candidates(thresh, img)
    dbg_cand = img.copy()
    for b in candidates:
        cv2.drawContours(dbg_cand, [b], -1, (255, 0, 0), 2)
    cv2.imwrite(os.path.join(DEBUG_DIR, "markers_candidates.png"), dbg_cand)

    if len(candidates) < 4:
        raise RuntimeError(
            f"Found only {len(candidates)} marker candidates. Check markers_candidates.png"
        )

    boxes = pick_quadrant_markers(candidates, img.shape)
    dbg_pick = img.copy()
    for b in boxes:
        cv2.drawContours(dbg_pick, [b], -1, (0, 255, 0), 3)
    cv2.imwrite(os.path.join(DEBUG_DIR, "markers_detected.png"), dbg_pick)

    warp, rect = warp_from_markers(img, boxes)
    cv2.imwrite(OUTPUT_WARP, warp)
    print(f"Warping successful. Saved: {OUTPUT_WARP}")

    dbg_corners = img.copy()
    for i, p in enumerate(rect):
        cv2.circle(dbg_corners, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
        cv2.putText(
            dbg_corners,
            str(i),
            (int(p[0]) + 5, int(p[1]) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
    cv2.imwrite(os.path.join(DEBUG_DIR, "markers_ordered.png"), dbg_corners)
    print(f"Debug images saved to {DEBUG_DIR}/")


def process_image_array(img: np.ndarray, enable_debug: bool = False) -> np.ndarray:
    """
    Process an image array and return the warped image without saving to disk.
    
    Args:
        img: Input image as numpy array (BGR format)
        enable_debug: If True, saves debug images to debug_warp/ directory
        
    Returns:
        Warped image as numpy array
    """
    global DEBUG_DIR
    original_debug_dir = DEBUG_DIR
    
    try:
        if not enable_debug:
            # Use a temporary debug dir that we won't create
            DEBUG_DIR = "temp_debug_warp"
        else:
            ensure_dir(DEBUG_DIR)
            
        preflight_checks(img)  # sharpness + min side gate
        img = preflight_and_upscale(img)
        img = auto_crop_document(img)  # remove background/clipboard if possible

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Contrast boost
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        # Binary for markers
        _, thresh = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
        thresh = cv2.dilate(thresh, kernel, iterations=1)

        if enable_debug:
            cv2.imwrite(os.path.join(DEBUG_DIR, "thresh_markers.png"), thresh)

        candidates = collect_candidates(thresh, img)
        
        if enable_debug:
            dbg_cand = img.copy()
            for b in candidates:
                cv2.drawContours(dbg_cand, [b], -1, (255, 0, 0), 2)
            cv2.imwrite(os.path.join(DEBUG_DIR, "markers_candidates.png"), dbg_cand)

        if len(candidates) < 4:
            raise RuntimeError(
                f"Found only {len(candidates)} marker candidates. Check markers_candidates.png"
            )

        boxes = pick_quadrant_markers(candidates, img.shape)
        
        if enable_debug:
            dbg_pick = img.copy()
            for b in boxes:
                cv2.drawContours(dbg_pick, [b], -1, (0, 255, 0), 3)
            cv2.imwrite(os.path.join(DEBUG_DIR, "markers_detected.png"), dbg_pick)

        warp, rect = warp_from_markers(img, boxes)
        
        if enable_debug:
            cv2.imwrite(OUTPUT_WARP, warp)
            dbg_corners = img.copy()
            for i, p in enumerate(rect):
                cv2.circle(dbg_corners, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
                cv2.putText(
                    dbg_corners,
                    str(i),
                    (int(p[0]) + 5, int(p[1]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
            cv2.imwrite(os.path.join(DEBUG_DIR, "markers_ordered.png"), dbg_corners)
        
        return warp
        
    finally:
        # Restore original DEBUG_DIR
        DEBUG_DIR = original_debug_dir


if __name__ == "__main__":
    main()