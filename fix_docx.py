import docx
from docx.shared import Pt
import sys

def fix_implementation(file_path):
    doc = docx.Document(file_path)
    
    # We inserted 14 paragraphs before the actual empty paragraphs.
    # So paragraphs 75 to 88 are the ones we inserted backwards.
    # We can delete them (by clearing their text) and insert the correct ones.
    
    # Clear out 75 to 114 again to be safe
    for i in range(75, 115):
        if i < len(doc.paragraphs):
            p = doc.paragraphs[i]
            p.text = ""
            
    content = [
        ("MODULES DESCRIPTION", "Heading 3"),
        ("The OMR Sheet Evaluation System consists of four primary modules built as a pipeline to process answer sheets:", "Normal"),
        ("1. Image Warping & Alignment:\nThis module uses Laplacian Variance to check image sharpness, scales up images if necessary using Lanczos Interpolation, and then crops the document to remove background elements via Adaptive Thresholding and Morphological Operations. It then identifies four corner markers using CLAHE and Otsu's Thresholding to compute a Perspective Transform, resulting in a perfectly straight, aligned document image.", "Normal"),
        ("2. Roll Number Detection:\nThe roll number section is located via adaptive thresholding and contour detection. The region is cropped, and a 10x10 grid of bubbles is extracted using combined thresholding and contour analysis. The darkness of each bubble is sampled using circular masks, and an Adaptive Dual-Threshold method determines the filled bubble for each of the 10 digit columns.", "Normal"),
        ("3. Section 1 MCQ Detection:\nThis module processes three sections (Physics, Chemistry, Maths) comprising 70 questions. Canny edge detection pinpoints the blocks, and bubble positions are calibrated either automatically using the Hough Circle Transform or manually based on geometric limits. Circular sampling computes fill values, and statistical outlier detection determines the chosen answer or handles multiple/blank answers.", "Normal"),
        ("4. Section 2 Numerical Detection:\nHandling 15 numerical questions (5 per subject) involves horizontal bar detection to find vertical blocks and the Hough Line Transform to deskew them. Digit boxes are detected via contour analysis filtering for specific aspect ratios and circularity limits. Anchor-based geometry computes the surrounding bubble positions, taking circular samples for digits and elliptical samples for minus signs. Filled bubbles are detected robustly via Median Absolute Deviation (MAD), converting combinations of marks into positive or negative numbers.", "Normal"),
        ("TOOLS AND TECHNOLOGIES USED", "Heading 3"),
        ("The system leverages the following technologies:", "Normal"),
        ("- Python 3.x: Provides a versatile and highly efficient language suited for image processing algorithms.", "Normal"),
        ("- OpenCV: Serves as the core computer vision library for pattern recognition, shape detection, thresholding, and perspective transformations.", "Normal"),
        ("- NumPy: Facilitates exceptionally fast grid calculations on images represented as numerical arrays.", "Normal"),
        ("- FastAPI & Uvicorn: Facilitates the creation of a modern, fast RESTful API endpoint, enabling simple photo upload and instant result delivery.", "Normal"),
        ("IMPLEMENTATION WORKFLOW", "Heading 3"),
        ("The technical implementation connects these modules sequentially into a FastAPI backend server. The client submits a scanned image payload through a POST request. Main.py orchestrates the processing pipeline: it initiates the warping process to correct scanning distortions. The pristine warped image is independently fed into the Roll Number Detector, Section 1 MCQ Detector, and Section 2 Numerical Detector. Their extracted outputs are concatenated and JSON-serialized inside the main orchestrator, which instantly formulates an error-handled HTTP response validating exactly what is contained within the uploaded OMR sheet.", "Normal")
    ]
    
    p = doc.paragraphs[75]
    
    # Insert new paragraphs before paragraph 75 IN FORWARD ORDER
    for text, style in content:
        new_p = p.insert_paragraph_before(text)
        try:
            new_p.style = style
        except:
            pass
            
    doc.save(file_path)
    print("Implementation section fixed.")

if __name__ == "__main__":
    fix_implementation(sys.argv[1])
