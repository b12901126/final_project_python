import os
import pickle
import mediapipe as mp
import cv2
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATA_DIR = './data'
OUTPUT_FILE = 'data.pickle'

def get_hand_landmarks(image, hands_model):
    """
    Inputs: An image and the MediaPipe model.
    Process: Detects hand, finds coordinates, and normalizes them.
    Output: A list of 42 normalized coordinates (x, y pairs).
    """
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands_model.process(img_rgb)

    if results.multi_hand_landmarks:
        # We only look at the FIRST hand to ensure data consistency
        hand_landmarks = results.multi_hand_landmarks[0]
        
        data_aux = []
        x_coords = []
        y_coords = []

        # Pass 1: Collect all X and Y values to find the boundaries
        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_coords.append(x)
            y_coords.append(y)

        # Pass 2: Normalize (Subtract the minimum to center the hand at 0,0)
        min_x = min(x_coords)
        min_y = min(y_coords)

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min_x)
            data_aux.append(y - min_y)

        return data_aux
    
    return None # Return Nothing if no hand was found

def main():
    # 1. Initialize MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

    data = []
    labels = []

    # 2. Check if data folder exists
    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory '{DATA_DIR}' not found. Please run collect_data.py first.")
        return

    print(f"Processing images from '{DATA_DIR}'...")

    # 3. Loop through all folders (classes)
    
    # First, get the list of folders
    all_items = os.listdir(DATA_DIR)
    
    # Filter out hidden files (like .DS_Store) before we try to sort
    dir_list = [d for d in all_items if not d.startswith('.')]
    
    # SORT NUMERICALLY: This forces order 0, 1, 2... 10 instead of 0, 1, 10, 2
    try:
        dir_list.sort(key=lambda x: int(x))
    except ValueError:
        print("[Info] Folder names are not numbers (e.g., 'A', 'B'), using alphabetical sort.")
        dir_list.sort()

    for dir_name in dir_list:
        class_path = os.path.join(DATA_DIR, dir_name)
        
        # Ensure it's actually a folder
        if not os.path.isdir(class_path):
            continue

        print(f"  - Processing Class: {dir_name}")
        
        # Loop through all images in the folder
        for img_name in os.listdir(class_path):
            # basic check to ensure we only try to read images
            if not (img_name.endswith('.jpg') or img_name.endswith('.png') or img_name.endswith('.jpeg')):
                continue

            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                print(f"    Warning: Could not read image {img_name}")
                continue

            # Process the image using our helper function
            normalized_features = get_hand_landmarks(img, hands)

            # If a hand was found, save it
            if normalized_features:
                data.append(normalized_features)
                labels.append(dir_name)

    # 4. Save the Data
    if len(data) > 0:
        with open(OUTPUT_FILE, 'wb') as f:
            pickle.dump({'data': data, 'labels': labels}, f)
        print(f"\n[SUCCESS] Dataset created! Processed {len(data)} images.")
        print(f"Saved to: {OUTPUT_FILE}")
    else:
        print("\n[ERROR] No valid hand data found. Check your images.")

if __name__ == "__main__":
    main()