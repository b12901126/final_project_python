import pickle
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- CONFIGURATION ---
DATA_PATH = './data.pickle'
MODEL_SAVE_PATH = './model.p'
TEST_SPLIT_SIZE = 0.2  # 20% for testing
RANDOM_SEED = 42       # Ensures the random split is the same every time (Good for science!)

def load_dataset(path):
    """
    Loads the processed hand landmarks from the pickle file.
    """
    try:
        with open(path, 'rb') as f:
            dataset = pickle.load(f)
        
        # Convert list format to Numpy Arrays for Scikit-Learn
        features = np.asarray(dataset['data'])
        targets = np.asarray(dataset['labels'])
        
        print(f"[INFO] Dataset loaded successfully. found {len(features)} samples.")
        return features, targets
        
    except FileNotFoundError:
        print(f"[ERROR] Could not find {path}. Did you run create_dataset.py?")
        sys.exit(1)

def train_model(features, targets):
    """
    Splits data, trains a Random Forest, and evaluates accuracy.
    """
    # 1. Split the data
    # 'stratify' ensures we have an equal mix of signs in the training and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        features, 
        targets, 
        test_size=TEST_SPLIT_SIZE, 
        shuffle=True, 
        stratify=targets,
        random_state=RANDOM_SEED
    )

    print(f"[INFO] Training with {len(x_train)} samples, Testing with {len(x_test)} samples...")

    # 2. Initialize the Model
    # n_estimators=100 is standard, but explicitly stating it looks professional
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)

    # 3. Fit (Train) the Model
    model.fit(x_train, y_train)

    # 4. Evaluate
    y_predict = model.predict(x_test)
    score = accuracy_score(y_predict, y_test)
    
    return model, score

def main():
    print("--- Starting Model Training ---")
    
    # Step 1: Load
    features, targets = load_dataset(DATA_PATH)
    
    # Step 2: Train
    model, accuracy = train_model(features, targets)
    
    print(f"[RESULT] Model Accuracy: {accuracy * 100:.2f}%")

    # Step 3: Save
    if accuracy > 0.5: # Only save if it's somewhat decent
        with open(MODEL_SAVE_PATH, 'wb') as f:
            pickle.dump({'model': model}, f)
        print(f"[INFO] Model saved to '{MODEL_SAVE_PATH}'")
    else:
        print("[WARNING] Accuracy is too low. Check your data.")

if __name__ == "__main__":
    main()