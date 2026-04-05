# OMR Sheet Evaluation API

A FastAPI-based backend for automated OMR (Optical Mark Recognition) answer sheet evaluation using OpenCV.

## Features

- **Single Endpoint**: `/process_sheet` handles complete OMR processing
- **4-Part Processing Pipeline**:
  1. **Warping & Alignment**: Corrects perspective and aligns the sheet
  2. **Roll Number Detection**: Extracts 10-digit roll number
  3. **Section 1 (MCQ)**: Detects answers for 70 multiple-choice questions (Physics, Chemistry, Maths)
  4. **Section 2 (Numericals)**: Detects numerical answers for 15 questions (5 per subject)
- **Memory Efficient**: Processes images in-memory without temporary files
- **Production Ready**: No debug images saved during API processing

## Installation

1. **Activate your virtual environment** (if you have one):
   ```bash
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Server

### Start the API server:
```bash
python main.py
```

The server will start at: `http://localhost:8000`

### API Documentation:
Visit `http://localhost:8000/docs` for interactive API documentation (Swagger UI)

## API Usage

### Endpoint: `POST /process_sheet`

Upload an OMR sheet image and receive complete results.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: `file` (image file - JPG, PNG, etc.)

**Response Format:**
```json
{
  "roll": "1234567890",
  "section1": {
    "physics": {
      "1": 3,
      "2": 4,
      "3": [2, 4],
      ...
      "20": 1
    },
    "chemistry": {
      "21": 3,
      "22": 2,
      ...
      "45": 4
    },
    "maths": {
      "46": 1,
      "47": 3,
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
      "47": -12,
      ...
      "50": 0
    },
    "maths": {
      "71": 0,
      "72": 345,
      ...
      "75": -567
    }
  }
}
```

### Example using cURL:
```bash
curl -X POST "http://localhost:8000/process_sheet" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@omr_sheet.jpg"
```

### Example using Python:
```python
import requests

url = "http://localhost:8000/process_sheet"
files = {"file": open("omr_sheet.jpg", "rb")}
response = requests.post(url, files=files)

if response.status_code == 200:
    result = response.json()
    print(f"Roll Number: {result['roll']}")
    print(f"Section 1 Physics Q1: {result['section1']['physics']['1']}")
else:
    print(f"Error: {response.json()['detail']}")
```

### Example using JavaScript (Fetch API):
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('http://localhost:8000/process_sheet', {
  method: 'POST',
  body: formData
})
  .then(response => response.json())
  .then(data => {
    console.log('Roll Number:', data.roll);
    console.log('Results:', data);
  })
  .catch(error => console.error('Error:', error));
```

## Response Details

### Roll Number
- 10-digit string
- Example: `"1234567890"`

### Section 1 (MCQ Answers)
- Question numbers: 1-20 (Physics), 21-45 (Chemistry), 46-70 (Maths)
- Answer values:
  - Single option: Integer (1, 2, 3, or 4)
  - Multiple options: Array (e.g., `[2, 4]`)
  - No answer: `"BLANK"`

### Section 2 (Numerical Answers)
- Question numbers: 21-25 (Physics), 46-50 (Chemistry), 71-75 (Maths)
- Answer values: Integers (positive, negative, or zero)
- Example: `-23`, `1223`, `0`

## Error Handling

The API returns appropriate HTTP status codes:
- `200`: Success
- `400`: Invalid image file
- `500`: Processing error (warping failed, detection failed, etc.)

Error response format:
```json
{
  "detail": "Error message describing what went wrong"
}
```

## Architecture

### File Structure
```
backend/
├── main.py                      # FastAPI application (entry point)
├── part__1_warping.py           # Image warping and alignment
├── part__2_roll_no_detection.py # Roll number detection
├── part__3_section1_detector.py # MCQ answer detection
├── part__4_section2_detection.py# Numerical answer detection
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

### Processing Pipeline

1. **Image Upload** → Receives multipart form data
2. **Part 1: Warping** → `process_image_array()` → Perspective correction
3. **Part 2: Roll Number** → `process_roll_from_array()` → Digit recognition
4. **Part 3: Section 1** → `Section1Detector.run()` → MCQ bubble detection
5. **Part 4: Section 2** → `Section2Detector.run_from_array()` → Numerical digit detection
6. **Result Formatting** → Combines all outputs into structured JSON

### Key Design Decisions

1. **No Logic Changes**: Original 4 parts remain unchanged for stability
2. **In-Memory Processing**: Images passed as numpy arrays (no file I/O)
3. **Debug Mode Off**: API runs without saving debug images
4. **Modular Design**: Each part is independent and testable

## Development

### Running Original Scripts (for testing)
Each part can still be run independently with debug mode:

```bash
# Part 1: Warping
python part__1_warping.py

# Part 2: Roll Number
python part__2_roll_no_detection.py

# Part 3: Section 1 MCQ
python part__3_section1_detector.py

# Part 4: Section 2 Numerical
python part__4_section2_detection.py
```

These will save debug images to their respective debug directories.

### Testing the API

Use the Swagger UI at `http://localhost:8000/docs` to test the API interactively.

## Performance

- **Processing Time**: Typically 3-5 seconds per sheet (depending on image size)
- **Memory Usage**: ~500MB during processing
- **No Disk I/O**: All processing happens in-memory (except initial upload)

## Support

For issues or questions, please check:
1. Image quality is sufficient (not blurry)
2. Image contains all 4 corner markers
3. Sheet is well-lit and clearly visible
4. File format is supported (JPG, PNG, etc.)

## License

Production-ready code. All rights reserved.
