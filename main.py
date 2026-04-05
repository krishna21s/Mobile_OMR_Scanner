"""
FastAPI Backend for OMR Sheet Evaluation
=========================================
Single endpoint: POST /process_sheet
Integrates all 4 parts of OMR processing pipeline.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import json
import tempfile
import os
from typing import Dict, Any

# Import the 4 parts
from part__1_warping import process_image_array
from part__2_roll_no_detection import process_roll_from_array
from part__3_section1_detector import Section1Detector
from part__4_section2_detection import Section2Detector

# Initialize FastAPI app
app = FastAPI(
    title="OMR Sheet Evaluation API",
    description="API for processing OMR answer sheets and extracting results",
    version="1.0.0"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def format_section1_results(raw_results: Dict) -> Dict[str, Dict]:
    """
    Convert Section 1 flat results to nested structure by subject.
    
    Input: {1: 3, 2: 4, ..., 25: 2, 26: 1, ...}
    Output: {
        "physics": {1: 3, 2: 4, ..., 20: 1},
        "chemistry": {21: 1, ..., 45: 3},
        "maths": {46: 2, ..., 70: 4}
    }
    """
    physics = {}
    chemistry = {}
    maths = {}
    
    for q_num_str, answer in raw_results.items():
        q_num = int(q_num_str) if isinstance(q_num_str, str) else q_num_str
        
        if 1 <= q_num <= 20:
            physics[q_num] = answer
        elif 21 <= q_num <= 45:
            chemistry[q_num] = answer
        elif 46 <= q_num <= 70:
            maths[q_num] = answer
    
    return {
        "physics": physics,
        "chemistry": chemistry,
        "maths": maths
    }


def format_section2_results(raw_results: Dict) -> Dict[str, Dict]:
    """
    Convert Section 2 flat results to nested structure by subject.
    
    Input: {21: -23, 22: 1223, ..., 46: 456, ...}
    Output: {
        "physics": {21: -23, 22: 1223, ..., 25: 999},
        "chemistry": {46: 456, ..., 50: -12},
        "maths": {71: 0, ..., 75: 345}
    }
    """
    physics = {}
    chemistry = {}
    maths = {}
    
    for q_num_str, answer in raw_results.items():
        q_num = int(q_num_str) if isinstance(q_num_str, str) else q_num_str
        
        if 21 <= q_num <= 25:
            physics[q_num] = answer
        elif 46 <= q_num <= 50:
            chemistry[q_num] = answer
        elif 71 <= q_num <= 75:
            maths[q_num] = answer
    
    return {
        "physics": physics,
        "chemistry": chemistry,
        "maths": maths
    }


@app.get("/")
async def root():
    """API health check endpoint."""
    return {
        "status": "running",
        "message": "OMR Sheet Evaluation API",
        "endpoint": "/process_sheet"
    }


@app.post("/process_sheet")
async def process_sheet(file: UploadFile = File(...)):
    """
    Process an OMR answer sheet and return complete results.
    
    Args:
        file: Uploaded image file (JPG, PNG, etc.)
    
    Returns:
        JSON with structure:
        {
            "roll": "1234567890",
            "section1": {
                "physics": {1: 3, 2: 4, ...},
                "chemistry": {21: 3, ...},
                "maths": {46: 1, ...}
            },
            "section2": {
                "physics": {21: -23, ...},
                "chemistry": {46: 456, ...},
                "maths": {71: 0, ...}
            }
        }
    """
    temp_file_path = None
    
    try:
        # Read uploaded file into memory
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image file. Please upload a valid image."
            )
        
        # =====================================================================
        # PART 1: Warping and Alignment
        # =====================================================================
        print("\n" + "="*60)
        print("PART 1: Warping and Alignment")
        print("="*60)
        
        try:
            warped_img = process_image_array(img, enable_debug=False)
            print("✓ Warping successful")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Warping failed: {str(e)}"
            )
        
        # =====================================================================
        # PART 2: Roll Number Detection
        # =====================================================================
        print("\n" + "="*60)
        print("PART 2: Roll Number Detection")
        print("="*60)
        
        try:
            roll_str, roll_digits = process_roll_from_array(warped_img, enable_debug=False)
            print(f"✓ Roll Number: {roll_str}")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Roll number detection failed: {str(e)}"
            )
        
        # =====================================================================
        # PART 3: Section 1 - MCQ Detection
        # =====================================================================
        print("\n" + "="*60)
        print("PART 3: Section 1 - MCQ Detection")
        print("="*60)
        
        try:
            detector1 = Section1Detector(debug=False, output_dir="temp_debug")
            result_json, _ = detector1.run(warped_img)
            section1_raw = json.loads(result_json)
            section1_formatted = format_section1_results(section1_raw)
            print("✓ Section 1 detection complete")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Section 1 detection failed: {str(e)}"
            )
        
        # =====================================================================
        # PART 4: Section 2 - Numerical Detection
        # =====================================================================
        print("\n" + "="*60)
        print("PART 4: Section 2 - Numerical Detection")
        print("="*60)
        
        try:
            detector2 = Section2Detector(debug=False)
            section2_raw = detector2.run_from_array(warped_img)
            section2_formatted = format_section2_results(section2_raw)
            print("✓ Section 2 detection complete")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Section 2 detection failed: {str(e)}"
            )
        
        # =====================================================================
        # Combine all results
        # =====================================================================
        final_result = {
            "roll": roll_str,
            "section1": section1_formatted,
            "section2": section2_formatted
        }
        
        print("\n" + "="*60)
        print("PROCESSING COMPLETE")
        print("="*60)
        print(f"Roll: {roll_str}")
        print(f"Section 1 Questions: {sum(len(v) for v in section1_formatted.values())}")
        print(f"Section 2 Questions: {sum(len(v) for v in section2_formatted.values())}")
        
        return JSONResponse(content=final_result)
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {str(e)}"
        )
    finally:
        # Clean up temporary file if it exists
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except:
                pass


@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "service": "omr-evaluation-api"
    }


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("Starting OMR Evaluation API Server")
    print("="*60)
    print("Server will be available at: http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    print("="*60 + "\n")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
