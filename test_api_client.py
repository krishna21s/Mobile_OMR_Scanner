"""
Simple test client for OMR Sheet Evaluation API
================================================
This script demonstrates how to use the API from Python.
"""

import requests
import json
import sys
import os

def test_api(image_path: str, api_url: str = "http://localhost:8000/process_sheet"):
    """
    Test the OMR evaluation API with an image file.
    
    Args:
        image_path: Path to the OMR sheet image
        api_url: API endpoint URL
    """
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        return None
    
    print("="*60)
    print("OMR Sheet Evaluation API - Test Client")
    print("="*60)
    print(f"Image: {image_path}")
    print(f"API URL: {api_url}")
    print("="*60)
    
    # Prepare the file
    files = {"file": open(image_path, "rb")}
    
    try:
        # Send POST request
        print("\nSending request...")
        response = requests.post(api_url, files=files)
        
        # Check response status
        if response.status_code == 200:
            result = response.json()
            
            print("\n✓ SUCCESS!")
            print("="*60)
            print(f"Roll Number: {result['roll']}")
            print("="*60)
            
            # Display Section 1 summary
            print("\nSECTION 1 (MCQ) SUMMARY:")
            print("-"*60)
            for subject, answers in result['section1'].items():
                print(f"{subject.upper()}: {len(answers)} questions")
                # Show first 3 answers as sample
                sample = list(answers.items())[:3]
                for q, ans in sample:
                    print(f"  Q{q}: {ans}")
                if len(answers) > 3:
                    print(f"  ... and {len(answers) - 3} more")
            
            # Display Section 2 summary
            print("\nSECTION 2 (NUMERICAL) SUMMARY:")
            print("-"*60)
            for subject, answers in result['section2'].items():
                print(f"{subject.upper()}: {len(answers)} questions")
                for q, ans in answers.items():
                    print(f"  Q{q}: {ans}")
            
            print("\n" + "="*60)
            print("Complete JSON Response:")
            print("="*60)
            print(json.dumps(result, indent=2))
            
            return result
        else:
            print(f"\n✗ ERROR: Status code {response.status_code}")
            print(f"Details: {response.json().get('detail', 'Unknown error')}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("\n✗ ERROR: Could not connect to API")
        print("Make sure the server is running: python main.py")
        return None
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        return None
    finally:
        files["file"].close()


def main():
    """Main function to run the test."""
    if len(sys.argv) < 2:
        print("Usage: python test_api_client.py <image_path>")
        print("\nExample:")
        print("  python test_api_client.py omr1.jpg")
        print("  python test_api_client.py C:\\path\\to\\sheet.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Optional: custom API URL
    api_url = "http://localhost:8000/process_sheet"
    if len(sys.argv) >= 3:
        api_url = sys.argv[2]
    
    test_api(image_path, api_url)


if __name__ == "__main__":
    main()
