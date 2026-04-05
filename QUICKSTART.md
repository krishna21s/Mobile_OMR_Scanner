# Quick Start Guide

## Step-by-Step Setup

### 1. Activate Virtual Environment (if you have one)
```bash
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the Server
```bash
python main.py
```

You should see:
```
============================================================
Starting OMR Evaluation API Server
============================================================
Server will be available at: http://localhost:8000
API Documentation: http://localhost:8000/docs
============================================================

INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

### 4. Test the API

#### Option A: Use the Interactive Documentation
1. Open browser: http://localhost:8000/docs
2. Click on "POST /process_sheet"
3. Click "Try it out"
4. Choose an OMR image file
5. Click "Execute"
6. See the results!

#### Option B: Use the Test Client Script
```bash
python test_api_client.py omr1.jpg
```

Replace `omr1.jpg` with your actual OMR sheet image path.

#### Option C: Use cURL
```bash
curl -X POST "http://localhost:8000/process_sheet" ^
  -H "accept: application/json" ^
  -H "Content-Type: multipart/form-data" ^
  -F "file=@omr1.jpg"
```

### 5. Understanding the Response

The API returns JSON in this format:
```json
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
```

### 6. Stopping the Server
Press `CTRL+C` in the terminal to stop the server.

## Common Issues

### Issue: "Cannot connect to API"
**Solution**: Make sure the server is running (`python main.py`)

### Issue: "Invalid image file"
**Solution**: Ensure you're uploading a valid image (JPG, PNG, etc.)

### Issue: "Warping failed"
**Solution**: Check image quality - ensure all 4 corner markers are visible

### Issue: "Port 8000 already in use"
**Solution**: Either stop the other process or change port in main.py:
```python
uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
```

## Next Steps

- See [README.md](README.md) for complete documentation
- Test with your OMR sheets
- Integrate with your frontend application
- Customize the response format if needed

## API Endpoints

- `GET /` - Health check
- `GET /health` - Health status
- `POST /process_sheet` - Process OMR sheet (main endpoint)
- `GET /docs` - Interactive API documentation
