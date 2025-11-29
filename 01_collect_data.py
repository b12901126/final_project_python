import os
import cv2
import sys

# --- CONFIGURATION ---
DATA_DIR = './data'
DATASET_SIZE = 100       # How many images per sign?

# CAMERA SETTINGS:
# Use 0 for Windows or Standard Webcam
# Use 1 for Mac if 0 opens your iPhone camera
CAMERA_INDEX = 1         
CLASSES_TO_COLLECT = [0, 1, 2]  # Change this list to decide what to record! 
                                # e.g., use [3] if you only want to add a 4th sign.

def setup_directory(class_name):
    """
    Creates the folder structure: ./data/0, ./data/1, etc.
    """
    folder_path = os.path.join(DATA_DIR, str(class_name))
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    return folder_path

def collect_images_for_class(cap, class_label):
    """
    Handles the UI and saving logic for a single sign language class.
    """
    save_path = setup_directory(class_label)
    
    print(f"\n[INFO] Prepare to collect data for Class '{class_label}'")
    
    # Phase 1: Wait for User Readiness
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Camera not reading frames.")
            return

        # UI: Draw instructions
        cv2.putText(frame, f'Class "{class_label}": Press "Q" to Start', (50, 50), 
                   cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        
        cv2.imshow('Data Collector', frame)
        
        # specific check for 'q' key
        if cv2.waitKey(25) == ord('q'):
            break

    # Phase 2: Capture the Data
    counter = 0
    print(f"[INFO] capturing {DATASET_SIZE} images...")
    
    while counter < DATASET_SIZE:
        ret, frame = cap.read()
        if not ret: 
            break
            
        # UI: Show progress counter
        cv2.putText(frame, f"Capturing: {counter}/{DATASET_SIZE}", (50, 50), 
                   cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        
        cv2.imshow('Data Collector', frame)
        cv2.waitKey(25)
        
        # Save the actual image
        img_name = f"{counter}.jpg"
        cv2.imwrite(os.path.join(save_path, img_name), frame)
        
        counter += 1
    
    print(f"[SUCCESS] Finished Class '{class_label}'")

def main():
    # 1. Initialize Camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera with Index {CAMERA_INDEX}.")
        print("Try changing CAMERA_INDEX to 0 or 1 in the configuration section.")
        return

    # 2. Check main directory
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    # 3. Loop through the list of classes you want to record
    for class_id in CLASSES_TO_COLLECT:
        collect_images_for_class(cap, class_id)

    # 4. Cleanup
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1) # Mac specific fix
    print("\n[DONE] All requested data collected.")

if __name__ == "__main__":
    main()