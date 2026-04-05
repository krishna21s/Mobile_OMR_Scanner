# OMR Sheet Evaluation System - Complete Technical Documentation

## 📋 Table of Contents

1. [System Overview](#system-overview)
2. [Technology Stack](#technology-stack)
3. [System Architecture](#system-architecture)
4. [Part 1: Image Warping & Alignment](#part-1-image-warping--alignment)
5. [Part 2: Roll Number Detection](#part-2-roll-number-detection)
6. [Part 3: Section 1 MCQ Detection](#part-3-section-1-mcq-detection)
7. [Part 4: Section 2 Numerical Detection](#part-4-section-2-numerical-detection)
8. [API Integration](#api-integration)
9. [Data Flow](#data-flow)
10. [Algorithms Summary](#algorithms-summary)

---

## 🌐 System Overview

The **OMR Sheet Evaluation System** is an automated solution for processing Optical Mark Recognition (OMR) answer sheets. It extracts student information and answers from scanned images of answer sheets used in competitive exams.

### What Does This System Do?

This system takes a photo of an OMR answer sheet and automatically:
1. **Straightens and aligns** the sheet (removes camera angle distortion)
2. **Reads the 10-digit roll number** marked by the student
3. **Detects answers** for 70 multiple-choice questions (Physics, Chemistry, Maths)
4. **Reads numerical answers** for 15 numerical-type questions (5 per subject)

### Real-World Use Case

Imagine students taking an exam where they fill bubbles on a paper sheet. Instead of manually checking each sheet (which takes hours), teachers can:
- Take a photo of the answer sheet with their phone
- Upload it to this API
- Get instant results showing what the student answered

---

## 💻 Technology Stack

### Core Technologies

| Technology | Purpose | Why It's Used |
|------------|---------|---------------|
| **Python 3.x** | Programming Language | Easy to work with, great for image processing |
| **OpenCV** | Computer Vision Library | Industry standard for image processing - detects shapes, edges, and patterns |
| **NumPy** | Numerical Computing | Fast mathematical operations on images (images are just arrays of numbers) |
| **FastAPI** | Web Framework | Creates a modern REST API that other apps can talk to |
| **Uvicorn** | ASGI Server | Runs the API server efficiently |

### Why These Technologies?

- **OpenCV**: Like a smart eye that can "see" patterns in images - it can find circles, rectangles, and detect if something is dark or light
- **NumPy**: Images are stored as grids of numbers (pixels). NumPy makes working with these grids super fast
- **FastAPI**: Makes it easy to upload an image from any device (phone, computer) and get results back instantly

---

## 🏗️ System Architecture

### High-Level Architecture

```mermaid
graph TB
    A[User uploads OMR image] --> B[FastAPI Server]
    B --> C[Part 1: Warping]
    C --> D[Part 2: Roll Number]
    C --> E[Part 3: Section 1 MCQ]
    C --> F[Part 4: Section 2 Numerical]
    D --> G[Combine Results]
    E --> G
    F --> G
    G --> H[Return JSON Response]
```

### Processing Pipeline Flow

```mermaid
flowchart LR
    A[Raw Image] -->|Step 1| B[Warped Image]
    B -->|Step 2| C[Roll Number: 1234567890]
    B -->|Step 3| D[Section 1: Q1=2, Q2=3, ...]
    B -->|Step 4| E[Section 2: Q21=-23, Q22=456, ...]
    C --> F[Final JSON]
    D --> F
    E --> F
```

### File Structure

```
backend/
├── main.py                          # API server (orchestrates everything)
├── part__1_warping.py              # Image correction
├── part__2_roll_no_detection.py    # Roll number extraction
├── part__3_section1_detector.py    # MCQ bubble detection
├── part__4_section2_detection.py   # Numerical answer detection
└── requirements.txt                # Dependencies
```

---

## 📐 Part 1: Image Warping & Alignment

### What Does This Part Do?

When you take a photo with your phone, the answer sheet might be:
- **Tilted** at an angle
- **Curved** due to perspective
- **Cropped** with extra background

**Part 1 fixes all of this** and gives us a perfectly straight, aligned sheet.

### The Process (Step by Step)

#### **Step 1.1: Quality Check (Preflight Checks)**

**What happens:**
- Checks if image is clear enough (not blurry)
- Checks if resolution is sufficient

**Algorithm:**
- **Laplacian Variance** for blur detection
  - Takes the image and calculates how much pixels change between neighbors
  - If variance < 25, image is too blurry → reject
  
**Simple Explanation:**
Think of it like checking if a photo is in focus before printing it. Blurry photos won't work.

```python
# How it detects blur:
# 1. Apply Laplacian filter (enhances edges)
# 2. Calculate variance (spread of pixel values)
# 3. Low variance = no sharp edges = blurry image
sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
```

#### **Step 1.2: Upscaling (If Needed)**

**What happens:**
If the image is too small, it gets enlarged for better detection.

**Algorithm:**
- **Lanczos Interpolation** (smart upscaling that preserves edges)
- Target: minimum 2400 pixels on the shorter side

**Simple Explanation:**
Like zooming in on a photo, but doing it smartly so it doesn't become pixelated.

#### **Step 1.3: Document Cropping**

**What happens:**
Removes background (table, hands, etc.) and isolates just the answer sheet.

**Algorithms Used:**

1. **Adaptive Thresholding**
   - Separates bright areas (paper) from dark areas (background)
   - Uses local neighborhood instead of one global threshold
   
2. **Morphological Operations**
   - **Closing**: Fills small holes in the detected paper region
   - **Dilation**: Expands the paper region slightly

**Simple Explanation:**
Imagine the sheet is bright white and the table is darker. The algorithm says "keep only the big bright rectangle, remove everything else."

```python
# Steps:
# 1. Find bright regions (paper is usually white)
# 2. Close gaps with morphology
# 3. Find largest 4-sided shape = paper
# 4. Crop it out
```

#### **Step 1.4: Corner Marker Detection**

**What happens:**
Finds 4 black square markers at corners of the sheet (like QR code corners).

**Algorithms Used:**

1. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**
   - Enhances contrast in different regions of the image
   - Makes markers stand out better

2. **Otsu's Thresholding**
   - Automatically finds the best threshold to separate markers (dark) from paper (light)
   
3. **Contour Detection**
   - Finds boundaries of all dark shapes
   
4. **Shape Filtering**
   - Checks each shape for:
     - **Aspect ratio**: Must be squarish (width ≈ height)
     - **Solidity**: Must be solid, not hollow (solidity > 0.65)
     - **Size**: Must be at least 1.2% of image size

**Simple Explanation:**
Think of it like playing "Where's Waldo?" but looking for 4 black squares. The algorithm checks size, shape, and position to find them.

#### **Step 1.5: Quadrant Assignment**

**What happens:**
Makes sure we know which marker is in which corner (top-left, top-right, etc.).

**Algorithm:**
- Sorts markers by distance to expected corner positions
- Ensures no marker is picked twice

**Simple Explanation:**
Like assigning seats - each corner gets exactly one marker, and we make sure they're the closest ones to that corner.

#### **Step 1.6: Perspective Transformation**

**What happens:**
Uses the 4 corner positions to "unwarp" the image into a perfect rectangle.

**Algorithm: Perspective Transform (Homography)**

```
Mathematical representation:
[x']   [h11 h12 h13]   [x]
[y'] = [h21 h22 h23] × [y]
[1 ]   [h31 h32  1 ]   [1]
```

**What this means in simple terms:**
- Takes 4 corner points from the tilted image
- Maps them to 4 corners of a rectangle
- Stretches and warps everything in between accordingly

**Simple Explanation:**
Like taking a photo of a piece of paper on a table at an angle, then magically flattening it so it looks like you scanned it perfectly.

### Key Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `MIN_SHARPNESS_STOP` | 25.0 | Minimum blur threshold |
| `MIN_SIDE_OK` | 1600 pixels | Minimum acceptable resolution |
| `ASPECT_TOL` | 0.50 | How much markers can deviate from square |
| `MIN_SOLIDITY` | 0.65 | Minimum "filled-ness" of markers |

### Output

✅ **Perfectly aligned, cropped image** ready for processing

---

## 🔢 Part 2: Roll Number Detection

### What Does This Part Do?

Reads the 10-digit roll number that students mark by filling bubbles arranged in a grid:
- 10 columns (one for each digit position)
- 10 rows per column (digits 1, 2, 3, 4, 5, 6, 7, 8, 9, 0)

### The Process (Step by Step)

#### **Step 2.1: Locate Roll Number Block**

**What happens:**
Finds the rectangular box containing the roll number grid.

**Algorithm:**
- **Adaptive Thresholding** to find dark regions
- **Contour Detection** to find rectangles
- **Area Filter**: Must be > 3% of total image area
- **Position Filter**: Must be in top half of sheet

**Simple Explanation:**
The roll number section is the biggest dark rectangle in the upper part of the sheet. Find it!

#### **Step 2.2: Extract and Clean Roll Number Grid**

**What happens:**
Crops the roll number block and removes header text.

**Algorithm:**
- Crop away top 20% (contains "Roll Number" text)
- Crop away bottom 2% and side 2% (borders)

**Simple Explanation:**
Like cutting away the label and edges of a sticker to get just the important part.

#### **Step 2.3: Detect Bubble Grid**

**What happens:**
Finds positions of all 100 bubbles (10 rows × 10 columns).

**Algorithms Used:**

1. **Combined Thresholding**
   - Uses both Otsu's method AND adaptive threshold
   - Combines results with OR operation for robustness
   
2. **Contour Analysis** to find circles
   - Filters by:
     - **Area**: 0.01% to 0.6% of ROI
     - **Circularity**: > 0.35
     - **Aspect Ratio**: < 2.0

3. **Clustering Algorithm**
   - Groups bubble centers by Y coordinate (rows)
   - Groups bubble centers by X coordinate (columns)
   - Uses median positions to find row/column centers

**Simple Explanation:**
Find all the little circles, then organize them into a neat grid of rows and columns.

**Fallback Strategy:**
If too few bubbles are detected (< 30%), uses geometric estimation:
- Assumes bubbles are evenly spaced
- Calculates positions based on grid dimensions

#### **Step 2.4: Sample Each Bubble's Fill Ratio**

**What happens:**
For each bubble position, measures how dark/filled it is.

**Algorithm:**
1. Extract small square patch around bubble center
2. Create circular mask
3. Calculate **mean intensity** inside the mask
4. Convert to fill ratio: `fill_ratio = 1.0 - (brightness / 255)`

**Simple Explanation:**
- Empty bubble (white) = 0.0 (0% filled)
- Fully filled bubble (black) = 1.0 (100% filled)
- Partially filled = somewhere in between

#### **Step 2.5: Determine Marked Digit**

**What happens:**
For each column, determines which digit (row) was marked.

**Algorithm: Adaptive Dual-Threshold Detection**

```python
# For each column of 10 bubbles:
max_fill = max(all_fills)
min_fill = min(all_fills)
spread = max_fill - min_fill

# Adaptive threshold based on spread
if spread < 0.10:        # Very uniform (all empty or all dark)
    threshold = 0.45
elif spread < 0.25:      # Low contrast
    threshold = 0.45 * spread
else:                     # Good contrast
    threshold = 0.52

# A bubble is marked if:
# 1. It's darker than threshold (absolute)
# 2. AND it's significantly darker than the lightest bubble (relative)
is_marked = (fill > threshold) AND ((fill - min_fill) > 0.08)
```

**Simple Explanation:**
Finds which bubble in each column is darkest AND dark enough to count as filled. Like seeing which checkbox has the most pen marks.

### Key Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `ABS_THRESHOLD` | 0.50 | Bubble must be at least 50% dark |
| `REL_THRESHOLD` | 0.08 | Bubble must be 8% darker than lightest |
| `MIN_CIRCULARITY` | 0.35 | Minimum roundness for bubble detection |
| `NUM_COLS` | 10 | Number of digit positions |
| `NUM_ROWS` | 10 | Number of possible digits |

### Output

✅ **Roll number string** (e.g., "1234567890")  
✅ **Digit array** (e.g., [1, 2, 3, 4, 5, 6, 7, 8, 9, 0])

---

## ✅ Part 3: Section 1 MCQ Detection

### What Does This Part Do?

Detects answers for **70 multiple-choice questions** divided into 3 subjects:
- Physics: Questions 1-20
- Chemistry: Questions 21-45 (wait, that's 25 questions!)
- Maths: Questions 46-70 (wait, that's 25 questions!)

**Actually:** Physics (20Q), Chemistry (25Q), Maths (25Q) = 70 total

Each question has **4 options** (A/B/C/D or 1/2/3/4).

### The Process (Step by Step)

#### **Step 3.1: Detect Section 1 Blocks**

**What happens:**
Finds 3 rectangular blocks (one for each subject).

**Algorithm:**
1. **Canny Edge Detection** to find boundaries
2. **Morphological Dilation** to thicken edges
3. **Contour Detection** to find rectangles
4. **Filters:**
   - Area > 0.5% of image
   - Aspect ratio > 2.0 (tall rectangles)
   - Y position < 60% of image height (upper portion)

**Simple Explanation:**
The 3 subject sections are tall rectangles in the top part of the sheet. Find them and sort them left to right.

#### **Step 3.2: Bubble Position Calibration**

This is where it gets sophisticated! The system uses **two methods** to find bubble positions:

**Method A: Hough Circle Detection (Automatic Calibration)**

**Algorithm:**
1. **Gaussian Blur** to reduce noise
2. **Hough Circle Transform** to detect circular bubbles
   - Detects circles with radius 12-25 pixels
   - Minimum distance between circles: 20 pixels
   
3. **Statistical Position Analysis**
   - Collects X coordinates of all detected circles
   - Uses percentiles (5th and 95th) to find grid boundaries
   - Calculates spacing: [(max_x - min_x) / 3](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__3_section1_detector.py#353-396) for 4 columns
   - Calculates spacing: [(max_y - min_y) / 19](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__3_section1_detector.py#353-396) for 20 rows

**Simple Explanation:**
Like using a metal detector to find buried coins, then figuring out the grid pattern from where you found them.

**Method B: Manual Calibration (Fallback)**

If Hough detection fails:
- Uses **geometric ratios** based on template analysis
- First column X = 33% of block width
- Last column X = 94% of block width
- First row Y = 4.5% of block height
- Last row Y = 98.5% of block height

**Simple Explanation:**
If the automatic method fails, use measurements from the template design.

#### **Step 3.3: Sample Bubble Fill Values**

**What happens:**
For each bubble position, measures how filled it is.

**Algorithm:**
1. Extract patch around (col_x, row_y)
2. Create **circular mask** with radius = 60% of bubble radius
3. Calculate mean intensity inside mask
4. Convert to fill ratio: `fill_ratio = 1.0 - (mean / 255.0)`

**Simple Explanation:**
Same as Part 2 - measure darkness of each bubble.

#### **Step 3.4: Determine Marked Answer**

**What happens:**
For each question (row), determines which option was marked.

**Algorithm: Statistical Outlier Detection with Adaptive Thresholds**

```python
# For each row of 4 bubbles:
max_fill = max(fills)
min_fill = min(fills)
spread = max_fill - min_fill

# A bubble is marked if:
# 1. It's significantly darker than the lightest
is_outlier = (fill - min_fill) > 0.15

# 2. It's dark enough in absolute terms
is_dark = fill > 0.55

# 3. It's the darkest or nearly the darkest
is_max = (max_fill - fill) < 0.05

# Mark if conditions are met
marked = is_dark AND (is_outlier OR (spread < 0.1 AND is_max AND fill > 0.6))
```

**Handling Multiple Marks:**
- If **1 bubble** marked → That's the answer
- If **0 bubbles** marked → Answer is "BLANK"
- If **multiple bubbles** marked → Return as array `[2, 4]` (some MCQs allow multiple correct answers)

**Simple Explanation:**
Find the darkest bubble that's dark enough. If multiple bubbles are equally dark, return all of them. If none are dark enough, it's blank.

### Key Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `SPREAD_THRESHOLD` | 0.15 | Minimum difference between darkest and lightest |
| `ABSOLUTE_MIN` | 0.55 | Minimum darkness to be considered marked |
| `bubble_radius` | 12-25 pixels | Expected bubble size |
| `sample_radius` | 60% of bubble radius | Area to measure |

### Output

✅ **Results dictionary:**
```json
{
  "1": 2,
  "2": 3,
  "3": [2, 4],    // Multiple answers
  "16": "BLANK",  // No answer
  ...
}
```

---

## 🔢 Part 4: Section 2 Numerical Detection

### What Does This Part Do?

Detects answers for **15 numerical-type questions** (5 per subject):
- Physics: Questions 21-25
- Chemistry: Questions 46-50
- Maths: Questions 71-75

Each answer is a **4-digit number** that can be:
- Positive: 0, 1, 123, 9999
- Negative: -1, -23, -567
- Zero: 0

### The Architecture (Object-Oriented Design)

This part uses a sophisticated **modular architecture**:

```mermaid
classDiagram
    Section2Detector --> GeometryEngine
    Section2Detector --> DigitBoxDetector
    Section2Detector --> BubbleSampler
    Section2Detector --> AdaptiveThresholder
    
    class Section2Detector {
        +detect_blocks()
        +process_block()
        +deskew_block()
    }
    
    class GeometryEngine {
        +compute_bubble_positions()
        +compute_sign_position()
    }
    
    class DigitBoxDetector {
        +detect()
    }
    
    class BubbleSampler {
        +sample_circular()
        +sample_elliptical()
    }
    
    class AdaptiveThresholder {
        +calculate_fill_threshold()
        +detect_filled_statistical()
    }
```

### The Process (Step by Step)

#### **Step 4.1: Detect Section 2 Blocks**

**What happens:**
Finds 3 vertical blocks (one per subject) using horizontal bar detection.

**Algorithm: Horizontal Bar Detection**

1. **Otsu Thresholding** on lower portion of image (Y: 42%-90%)
2. **Morphological Opening** with horizontal kernel (50×1)
   - Removes noise, keeps horizontal lines
3. **Dilation** with (20×3) kernel to thicken bars
4. **Contour Detection** to find bars
5. **Filters:**
   - Width > 8% of image width
   - Height < 25 pixels
   - Aspect ratio > 8 (very wide)

**Grouping Algorithm:**
- Sort bars by X position
- Group bars with similar X (within 15% of width)
- Each group = one subject column
- Use top and bottom bars to define block boundaries

**Simple Explanation:**
Each subject section has horizontal lines at top and bottom. Find these lines, and the area between them is the answer area.

**Fallback Strategy:**
If bar detection fails, use **fixed geometric ratios**:
- Block centers at 13.5%, 46%, and 80% of width
- Top at 45% of height, bottom at 86.8% of height

#### **Step 4.2: Deskew Blocks**

**What happens:**
If the sheet is slightly rotated, this corrects it.

**Algorithm: Hough Line Transform**

1. Extract top 12% of block (where horizontal bar is)
2. **Canny Edge Detection**
3. **Hough Line Transform**
   - Detects straight lines in the image
   - Parameters: min length = 30% of width
4. **Angle Calculation**
   - For each line: `angle = arctan((y2-y1)/(x2-x1))`
   - Filter: keep only lines within ±15° of horizontal
5. **Median Angle** for robustness
6. **Rotate Image** using affine transformation

**Simple Explanation:**
If the horizontal bar is slightly tilted, measure the angle and rotate the whole block to straighten it.

#### **Step 4.3: Detect Digit Boxes**

**What happens:**
Finds the 4 square boxes where students write digits (one for each digit position).

**Algorithm: Multi-Feature Contour Filtering**

1. **Combined Thresholding**
   - Adaptive threshold + Otsu threshold
   - OR them together
   
2. **Contour Detection**

3. **Shape Analysis** - each contour is checked for:

   a. **Size Filter**
   ```python
   expected_size = width * 0.11
   min_size = expected_size * 0.50
   max_size = expected_size * 1.80
   ```
   
   b. **Aspect Ratio** (must be square-ish)
   ```python
   aspect = width / height
   valid = 0.65 < aspect < 1.55
   ```
   
   c. **Circularity** (must NOT be circular - filters out bubbles)
   ```python
   circularity = 4π × area / perimeter²
   valid = circularity < 0.82  // Reject circles
   ```
   
   d. **Polygon Approximation** (corners check)
   ```python
   approx = cv2.approxPolyDP(contour, epsilon, True)
   valid = 4 <= len(approx) <= 6  // Squares have 4-6 vertices
   ```
   
   e. **Solidity** (must be filled, not hollow)
   ```python
   solidity = area / convex_hull_area
   valid = solidity > 0.7
   ```
   
   f. **Rectangularity** (must fill bounding box)
   ```python
   rectangularity = area / bounding_box_area
   valid = rectangularity > 0.4
   ```

4. **Row Grouping**
   - Group boxes by Y coordinate
   - Sort each row left to right
   - Keep rows with 3-4 boxes

**Simple Explanation:**
Find all dark shapes, then filter to keep only square boxes (not circles). This cleverly separates digit boxes from answer bubbles.

#### **Step 4.4: Compute Bubble Positions (Geometry Engine)**

**What happens:**
Uses detected box positions to calculate where bubbles should be.

**Algorithm: Anchor-Based Geometry**

All positions are **relative to detected boxes** (not hardcoded pixels):

```python
# Bubble positions below each digit box
bubble_radius = box_width × 0.28
col_offset = box_width × 0.35

# Two columns of bubbles per box
col1_x = box_center_x - col_offset
col2_x = box_center_x + col_offset

# Vertical positions
first_bubble_y = box_bottom + (box_height × 0.54)
row_spacing = box_height × 0.70

# 5 rows (for digits 1,2,3,4,5 in col1 and 6,7,8,9,0 in col2)
row_positions = [first_bubble_y + i × row_spacing for i in range(5)]
```

**Simple Explanation:**
Once we know where the boxes are, we can calculate exactly where bubbles are below them using fixed ratios. Like knowing "the bubbles are always 1 inch below the box."

#### **Step 4.5: Sample Bubble Fill Values**

**What happens:**
Measures how filled each bubble is.

**Two Sampling Methods:**

**Method A: Circular Sampling** (for digit bubbles)
- Same as previous parts
- Circular mask

**Method B: Elliptical Sampling** (for sign bubble)
- Sign bubble might be printed as an oval
- Uses elliptical mask with customizable aspect ratio
```python
horizontal_radius = radius × 0.85  // Narrower
vertical_radius = radius
```

**Simple Explanation:**
The minus sign bubble is oval-shaped, not circular, so we use a stretchy (elliptical) measurement area.

#### **Step 4.6: Detect Filled Bubbles (Adaptive Thresholding)**

**What happens:**
Determines which bubbles are filled using **statistical analysis**.

**Algorithm: Median Absolute Deviation (MAD) Method**

```python
# For each set of bubble fills:
median = np.median(fills)
mad = np.median(|fills - median|)

# Adaptive threshold
threshold = median + (2.0 × max(mad, 0.05))

# Ensure minimum
threshold = max(threshold, 0.38)

# A bubble is filled if:
# 1. Above threshold
is_dark = fill > threshold

# 2. Significantly different from minimum
is_outlier = (fill - min(fills)) > 0.12

# Both conditions must be true
filled = is_dark AND is_outlier
```

**Why MAD instead of standard deviation?**
- MAD is more **robust to outliers**
- In this case, the "outlier" IS what we want to find (the filled bubble)
- Standard deviation would be affected by the filled bubble, making detection harder

**Simple Explanation:**
Instead of using a fixed "50% darkness = filled" rule, we look at all bubbles and find the one that stands out as darker than the rest. This adapts to different lighting conditions.

#### **Step 4.7: Decode Digits**

**What happens:**
Converts bubble selections to digit values.

**Encoding:**
- Column 1: Digits 1, 2, 3, 4, 5 (top to bottom)
- Column 2: Digits 6, 7, 8, 9, 0 (top to bottom)

**Algorithm:**
```python
if filled_row in column1:
    digit = filled_row + 1  // Row 0 → 1, Row 1 → 2, etc.
elif filled_row in column2:
    digit = (filled_row + 6) % 10  // Row 0 → 6, ..., Row 4 → 0
else:
    digit = None  // No bubble filled
```

**Conflict Resolution:**
If both columns have a filled bubble:
```python
// Choose column with darker fill
digit = col1_digit if max(col1_fills) > max(col2_fills) else col2_digit
```

#### **Step 4.8: Detect Sign Bubble**

**What happens:**
Determines if the answer is negative.

**Algorithm:**
1. **Position Calculation**
   ```python
   sign_x = first_box_x - (box_width × 0.52)
   sign_y = first_bubble_y + 2 × row_spacing  // Aligned with middle row
   ```

2. **Elliptical Sampling** (aspect ratio 0.85)

3. **Higher Threshold** for sign bubble
   ```python
   sign_threshold = adaptive_threshold(all_fills, min=0.45, sensitivity=2.0)
   is_negative = sign_fill > sign_threshold
   ```

**Why higher threshold?**
The sign bubble has a printed "-" symbol inside, so it's never completely white even when empty. Needs higher threshold to avoid false positives.

#### **Step 4.9: Build Final Number**

**What happens:**
Combines 4 digits and sign into final answer.

**Algorithm:**
```python
# Combine digits
number_string = "".join([str(d) if d else "" for d in digits])

# Handle blank
if number_string == "":
    return "BLANK"

# Add sign
return f"-{number_string}" if is_negative else number_string
```

**Examples:**
- Digits: [1, 2, 3, None], Sign: False → "123"
- Digits: [0, 5, 6, 7], Sign: True → "-567"
- Digits: [None, None, 2, 3], Sign: False → "23"
- Digits: [None, None, None, None], Sign: False → "BLANK"

### Key Design Principles

| Principle | Implementation | Why? |
|-----------|---------------|------|
| **Anchor-Based** | All positions relative to detected boxes | Scale-invariant (works with any image size) |
| **Adaptive** | Thresholds calculated from image statistics | Works in different lighting conditions |
| **Normalized** | Ratios instead of pixels | Template-independent |
| **Robust** | MAD instead of std deviation | Handles outliers better |
| **Modular** | Separate classes for each function | Easy to maintain and test |

### Output

✅ **Results dictionary:**
```json
{
  "21": -23,
  "22": 1223,
  "23": 0,
  "24": "BLANK",
  "25": 456,
  ...
}
```

---

## 🌐 API Integration

### FastAPI Server (main.py)

The **main.py** file ties everything together into a REST API.

### Architecture Pattern

**Design: Sequential Pipeline Processing**

```python
# Pseudo-code
image = receive_upload()
warped = Part1(image)
roll = Part2(warped)
section1 = Part3(warped)
section2 = Part4(warped)
response = combine(roll, section1, section2)
```

### API Endpoint

#### `POST /process_sheet`

**Input:**
- Multipart form data
- Field name: `file`
- File types: JPG, PNG, etc.

**Processing Steps:**

1. **File Upload Handling**
   ```python
   contents = await file.read()
   nparr = np.frombuffer(contents, np.uint8)
   img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
   ```
   
   **Simple Explanation:** Converts uploaded file bytes into an image array that OpenCV can process.

2. **Part 1: Warping**
   ```python
   warped_img = process_image_array(img, enable_debug=False)
   ```
   
   **Error Handling:**
   - Catches perspective detection failures
   - Returns HTTP 500 with error message

3. **Part 2: Roll Number**
   ```python
   roll_str, roll_digits = process_roll_from_array(warped_img, enable_debug=False)
   ```
   
   **Error Handling:**
   - Catches roll number block detection failures
   - Returns HTTP 500 with error message

4. **Part 3: Section 1**
   ```python
   detector1 = Section1Detector(debug=False)
   result_json, _ = detector1.run(warped_img)
   section1_raw = json.loads(result_json)
   section1_formatted = format_section1_results(section1_raw)
   ```
   
   **Result Formatting:**
   ```python
   # Converts flat structure to nested by subject
   # Input: {1: 2, 2: 3, ..., 20: 1, 21: 4, ...}
   # Output: {
   #   "physics": {1: 2, ..., 20: 1},
   #   "chemistry": {21: 4, ..., 45: 3},
   #   "maths": {46: 1, ..., 70: 2}
   # }
   ```

5. **Part 4: Section 2**
   ```python
   detector2 = Section2Detector(debug=False)
   section2_raw = detector2.run_from_array(warped_img)
   section2_formatted = format_section2_results(section2_raw)
   ```
   
   **Result Formatting:**
   ```python
   # Converts flat to nested by subject
   # Input: {21: -23, 22: 456, ..., 25: 0, 46: 123, ...}
   # Output: {
   #   "physics": {21: -23, ..., 25: 0},
   #   "chemistry": {46: 123, ..., 50: -12},
   #   "maths": {71: 345, ..., 75: 0}
   # }
   ```

6. **Combine Results**
   ```python
   final_result = {
       "roll": roll_str,
       "section1": section1_formatted,
       "section2": section2_formatted
   }
   return JSONResponse(content=final_result)
   ```

### Response Format

```json
{
  "roll": "1234567890",
  "section1": {
    "physics": {
      "1": 2,
      "2": 3,
      "3": [2, 4],
      ...
      "20": 1
    },
    "chemistry": {
      "21": 3,
      ...
      "45": 4
    },
    "maths": {
      "46": 1,
      ...
      "70": 2
    }
  },
  "section2": {
    "physics": {
      "21": -23,
      "22": 1223,
      ...
      "25": 999
    },
    "chemistry": {
      "46": 456,
      ...
      "50": 0
    },
    "maths": {
      "71": 0,
      ...
      "75": -567
    }
  }
}
```

### CORS Configuration

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Accept requests from any domain
    allow_credentials=True,
    allow_methods=["*"],   # Allow all HTTP methods
    allow_headers=["*"],   # Allow all headers
)
```

**Purpose:** Allows web applications from any domain to call this API.

---

## 🔄 Data Flow

### Complete Processing Flow

```mermaid
sequenceDiagram
    participant User
    participant API
    participant Part1
    participant Part2
    participant Part3
    participant Part4
    
    User->>API: Upload OMR image
    API->>Part1: Raw image
    Part1->>Part1: Detect markers
    Part1->>Part1: Warp perspective
    Part1-->>API: Warped image
    
    API->>Part2: Warped image
    Part2->>Part2: Find roll block
    Part2->>Part2: Detect bubbles
    Part2->>Part2: Decode digits
    Part2-->>API: Roll number
    
    API->>Part3: Warped image
    Part3->>Part3: Find MCQ blocks
    Part3->>Part3: Detect bubbles
    Part3->>Part3: Decode answers
    Part3-->>API: Section 1 results
    
    API->>Part4: Warped image
    Part4->>Part4: Find numerical blocks
    Part4->>Part4: Detect boxes
    Part4->>Part4: Detect bubbles
    Part4->>Part4: Decode numbers
    Part4-->>API: Section 2 results
    
    API->>API: Combine results
    API-->>User: JSON response
```

### Memory Flow

All processing happens **in-memory**:

```
Image Upload (bytes)
    ↓ decode
NumPy Array (img)
    ↓ Part 1
NumPy Array (warped)
    ↓ passed to Parts 2,3,4
String/Dict Results
    ↓ format
JSON Response
```

**No temporary files** are created during API processing (debug mode is off).

### Error Handling Flow

```mermaid
graph TD
    A[User uploads image] --> B{Valid image?}
    B -->|No| C[HTTP 400: Invalid image]
    B -->|Yes| D[Part 1: Warping]
    D --> E{Markers found?}
    E -->|No| F[HTTP 500: Warping failed]
    E -->|Yes| G[Part 2: Roll Number]
    G --> H{Roll block found?}
    H -->|No| I[HTTP 500: Roll detection failed]
    H -->|Yes| J[Part 3: Section 1]
    J --> K{MCQ blocks found?}
    K -->|No| L[HTTP 500: Section 1 failed]
    K -->|Yes| M[Part 4: Section 2]
    M --> N{Numerical blocks found?}
    N -->|No| O[HTTP 500: Section 2 failed]
    N -->|Yes| P[HTTP 200: Success]
```

---

## 📊 Algorithms Summary

### Complete Algorithm Reference Table

| Part | Algorithm | Category | Purpose | Complexity |
|------|-----------|----------|---------|----------|
| **Part 1** | Laplacian Variance | Quality Check | Blur detection | O(n×m) |
| | Lanczos Interpolation | Upscaling | Smart resize | O(n×m) |
| | Adaptive Threshold | Segmentation | Paper detection | O(n×m) |
| | Morphological Closing | Morphology | Fill gaps | O(n×m×k) |
| | CLAHE | Contrast Enhancement | Marker visibility | O(n×m) |
| | Otsu's Threshold | Binarization | Optimal threshold | O(n×m) |
| | Contour Detection | Shape Finding | Find markers | O(n) |
| | Solidity Calculation | Shape Analysis | Marker validation | O(n) |
| | Perspective Transform | Geometric | Unwarp image | O(n×m) |
| **Part 2** | Combined Thresholding | Binarization | Bubble detection | O(n×m) |
| | Circularity Check | Shape Analysis | Circle vs square | O(1) |
| | Clustering (Y/X) | Grouping | Grid organization | O(n log n) |
| | Circular Masking | Sampling | Measure fill | O(r²) |
| | Dual Threshold | Decision | Filled detection | O(1) |
| **Part 3** | Canny Edge Detection | Edge Finding | Block boundaries | O(n×m) |
| | Hough Circle Transform | Circle Detection | Auto-calibration | O(n×m×log(m)) |
| | Statistical Percentile | Position Calc | Grid boundaries | O(n log n) |
| | Outlier Detection | Decision | Marked bubble | O(1) |
| **Part 4** | Hough Line Transform | Line Detection | Skew angle | O(n×m×θ) |
| | Affine Transformation | Geometric | Deskew rotation | O(n×m) |
| | Polygon Approximation | Shape Analysis | Square detection | O(n) |
| | MAD Calculation | Statistics | Robust threshold | O(n) |
| | Elliptical Masking | Sampling | Oval bubbles | O(r²) |

### Computational Complexity Analysis

#### Overall System

- **Time Complexity:** O(n×m) where n×m is image dimensions
  - Each part processes the full image once
  - Dominated by pixel-level operations
  
- **Space Complexity:** O(n×m)
  - Stores original image, warped image, and working copies
  - No exponential memory growth

#### Performance Estimates (2000×3000 image)

| Operation | Time (approx) |
|-----------|---------------|
| Image Upload & Decode | 100ms |
| Part 1: Warping | 800ms |
| Part 2: Roll Number | 200ms |
| Part 3: Section 1 | 300ms |
| Part 4: Section 2 | 400ms |
| JSON Formatting | 10ms |
| **Total** | **~2 seconds** |

*Actual times vary based on hardware and image complexity*

---

## 🎯 Key Insights and Design Patterns

### 1. **Progressive Fallback Strategy**

Each part has fallback mechanisms:
- Primary method (sophisticated)
- Fallback method (simpler, more robust)

Example in Part 1:
```
Try: 4-corner marker detection
↓ fail
Try: Largest contour method
↓ fail
Try: Canny + minAreaRect
↓ fail
Return: Original image (graceful degradation)
```

### 2. **Adaptive vs Fixed Thresholding**

The system uses **adaptive thresholds** instead of hardcoded values:

**Why?**
- Lighting varies (indoor/outdoor, flash/no flash)
- Paper quality varies (bright white vs yellowish)
- Pen darkness varies (light pencil vs dark pen)

**How?**
- Calculate thresholds from image statistics
- Use MAD (robust to outliers)
- Combine absolute + relative checks

### 3. **Geometric Invariance**

Parts 2, 3, 4 use **ratios instead of pixels**:

**Bad approach:**
```python
bubble_x = 150  # pixels
bubble_y = 200  # pixels
```

**Good approach (used here):**
```python
bubble_x = box_center + (box_width × 0.35)
bubble_y = box_bottom + (box_height × 0.54)
```

**Benefits:**
- Works with any image size
- Works with any phone/scanner
- Template changes don't break the code

### 4. **Separation of Concerns**

Part 4 demonstrates excellent software architecture:

| Class | Responsibility | Single Purpose |
|-------|---------------|----------------|
| [GeometryEngine](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__4_section2_detection.py#153-218) | Position calculations | "Where are things?" |
| [DigitBoxDetector](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__4_section2_detection.py#223-387) | Find squares | "Find the boxes" |
| [BubbleSampler](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__4_section2_detection.py#392-447) | Measure darkness | "How filled?" |
| [AdaptiveThresholder](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__4_section2_detection.py#65-148) | Decision logic | "Is it marked?" |
| [Section2Detector](file:///c:/Data/01_Projects/Freelance/omr_opencv/backend/part__4_section2_detection.py#452-916) | Orchestration | "Coordinate everything" |

Each class has **one job** and does it well.

### 5. **Statistical Robustness**

Uses **median and MAD** instead of **mean and standard deviation**:

**Why?**
- Median is not affected by extreme values
- MAD is robust to outliers
- In this case, the filled bubble IS an outlier we want to find

**Example:**
```
Empty bubbles: 0.10, 0.12, 0.11, 0.09
Filled bubble: 0.85

Mean = 0.25 (pulled up by filled bubble)
Median = 0.11 (not affected)

Standard deviation = 0.31 (large)
MAD = 0.01 (small)

Threshold using mean: 0.56 (might miss the filled one)
Threshold using median: 0.13 (easily catches it)
```

---

## 🚀 Performance Optimization Techniques

### 1. **In-Memory Processing**

```python
# Instead of:
cv2.imwrite(temp_file)
img = cv2.imread(temp_file)

# Does this:
img = process_directly(array)
```

**Benefits:**
- No disk I/O (100x faster)
- No temp file cleanup needed
- Thread-safe (multiple requests in parallel)

### 2. **Early Stopping**

```python
if sharpness < threshold:
    raise Error("Too blurry")  # Stop immediately
```

**Benefits:**
- Don't waste time on bad images
- Fast user feedback

### 3. **Efficient Contour Handling**

```python
# Instead of checking every pixel:
for pixel in image:
    check(pixel)

# Uses contours (boundaries only):
for contour in contours:
    check(contour)
```

**Benefits:**
- Checks ~1000 points instead of 6 million pixels
- 1000x speedup

### 4. **NumPy Vectorization**

```python
# Instead of:
for i in range(len(fills)):
    if fills[i] > threshold:
        marked.append(i)

# Uses NumPy:
marked = np.where(np.array(fills) > threshold)[0]
```

**Benefits:**
- Written in C internally
- 10-100x faster

---

## 📝 Summary

### What This System Does (Simple Version)

1. **Takes a photo** of a filled OMR answer sheet
2. **Straightens it** like a scanner would
3. **Reads the roll number** automatically
4. **Detects all answers** for MCQs and numerical questions
5. **Returns results** as easy-to-use JSON

### Core Technologies

- **OpenCV**: Computer vision (sees patterns in images)
- **NumPy**: Fast math on images
- **FastAPI**: Web server to accept images and return results

### Key Algorithms

1. **Perspective Transform** - Unwarp tilted photos
2. **Hough Transform** - Find circles and lines
3. **Adaptive Thresholding** - Separate dark from light
4. **Statistical Outlier Detection** - Find filled bubbles
5. **Morphological Operations** - Clean up noise

### Design Excellence

- ✅ **Adaptive** - Works in different lighting
- ✅ **Robust** - Has fallback methods
- ✅ **Scalable** - Works with any image size
- ✅ **Fast** - ~2 seconds per sheet
- ✅ **Accurate** - Statistical methods for reliability
- ✅ **Modular** - Easy to maintain and extend

### Production-Ready Features

- Error handling with meaningful messages
- No debug files saved (memory efficient)
- CORS enabled (works with web frontends)
- RESTful API (standard HTTP)
- JSON responses (easy to parse)

---

## 📚 Further Reading & Resources

### OpenCV Concepts

- **Canny Edge Detection**: Finds boundaries in images
- **Hough Transform**: Detects geometric shapes
- **Morphological Operations**: Image cleaning techniques
- **Thresholding**: Converting grayscale to binary

### Machine Learning Connection

While this system uses **classical computer vision** (no neural networks), the concepts are foundational for ML:
- Feature extraction (contours, shapes)
- Statistical decision making
- Adaptive parameters

### Potential Improvements

1. **Deep Learning Integration**
   - CNN for direct answer recognition
   - Would eliminate manual calibration
   
2. **Handwriting Recognition**
   - For numerical answers written by hand
   
3. **Quality Metrics**
   - Confidence scores for each answer
   
4. **Batch Processing**
   - Process multiple sheets at once

---

**End of Documentation**

This system represents a well-engineered solution combining computer vision algorithms, statistical methods, and software architecture best practices to solve a real-world problem efficiently and accurately.
