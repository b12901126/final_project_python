import pickle
import cv2
import mediapipe as mp
import numpy as np

# --- CONFIGURATION ---
# Change these colors to make it unique! (B, G, R)
RECT_COLOR = (255, 0, 0)      # Blue
TEXT_COLOR = (255, 255, 255)  # White
CONFIDENCE_THRESHOLD = 0.7    # 70% sure

def get_hand_features(hand_landmarks):
    """
    Extracts and normalizes the X, Y coordinates from a hand.
    Returns: A list of 42 normalized feature points.
    """
    x_coords = []
    y_coords = []
    normalized_features = []

    # 1. Collect all raw coordinates
    for i in range(len(hand_landmarks.landmark)):
        x = hand_landmarks.landmark[i].x
        y = hand_landmarks.landmark[i].y
        x_coords.append(x)
        y_coords.append(y)

    # 2. Normalize (Subtract the minimum value to center the hand)
    # This makes the sign valid even if you move your hand around the screen
    for i in range(len(hand_landmarks.landmark)):
        x = hand_landmarks.landmark[i].x
        y = hand_landmarks.landmark[i].y
        normalized_features.append(x - min(x_coords))
        normalized_features.append(y - min(y_coords))

    return normalized_features, x_coords, y_coords

def main():
    # 1. Load Model
    try:
        model_dict = pickle.load(open('./model.p', 'rb'))
        model = model_dict['model']
    except FileNotFoundError:
        print("Error: model.p not found. Did you run train_classifier.py?")
        return

    # 2. Setup MediaPipe
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    # max_num_hands=1 ensures we don't get confused by other people
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

    # 3. Setup Labels (Update this if you add more signs!)
    labels_map = {
        0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 
        5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
        10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 
        15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J', 
        20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 
        25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T', 
        30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 
        35: 'Z'
    }

    # 4. Open Camera
    cap = cv2.VideoCapture(1) # Index 1 for Mac

    print("Starting... Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe
        results = hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Draw the skeleton on the hand
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

            # Get the math data using our helper function
            features, x_c, y_c = get_hand_features(hand_landmarks)

            # Calculate Bounding Box (The square around the hand)
            x1 = int(min(x_c) * W) - 10
            y1 = int(min(y_c) * H) - 10
            x2 = int(max(x_c) * W) - 10
            y2 = int(max(y_c) * H) - 10

            # --- PREDICTION ---
            try:
                prediction = model.predict([np.asarray(features)])
                probabilities = model.predict_proba([np.asarray(features)])
                confidence = np.max(probabilities) # e.g., 0.95

                if confidence > CONFIDENCE_THRESHOLD:
                    predicted_char = labels_map[int(prediction[0])]
                    display_text = f"{predicted_char} ({int(confidence*100)}%)"
                else:
                    display_text = "" # Too unsure to display
            except Exception as e:
                display_text = "Error"
            
            # Draw the UI
            if display_text:
                cv2.rectangle(frame, (x1, y1), (x2, y2), RECT_COLOR, 4)
                
                # Add a background strip for the text so it's easier to read
                cv2.rectangle(frame, (x1, y1 - 40), (x2, y1), RECT_COLOR, -1)
                
                cv2.putText(frame, display_text, (x1 + 5, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)

        cv2.imshow('Sign Language Detector', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)

if __name__ == "__main__":
    main()