# Sign Language Detector
**Group10**
**Student Name:** B14505039黎進恒, B12502131田成廷, B12901126林俊良

## Project Description
This project uses Computer Vision (OpenCV) and Machine Learning (Random Forest) to detect hand sign language in real-time.

## Files Structure
- `collect_data.py`: Captures images from the webcam.
- `create_dataset.py`: Processes images into landmarks (MediaPipe).
- `train_classifier.py`: Trains the Random Forest model.
- `inference_classifier.py`: Runs the real-time detection.
- `model.p`: The pre-trained model.

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. To test the detector immediately:
   Run `04_inference_classifier.py`

3. To retrain the model from scratch:
   a. Run `01_collect_data.py` (Press 'Q' to capture)
   b. Run `02_create_dataset.py`
   c. Run `03_train_classifier.py`

## Note on Camera Index
This project is set to use Camera Index `1` (Mac Default). If running on Windows, please change `cap = cv2.VideoCapture(1)` to `0` in the scripts.