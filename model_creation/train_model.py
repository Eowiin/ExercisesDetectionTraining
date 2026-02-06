import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

# CONFIGURATION
INPUT_CSV = "fitness_poses_raw.csv"
MODEL_FILENAME = "fitness_classifier.tflite"
LABELS_FILENAME = "labels.txt"

# --- 1. DATA AUGMENTATION (NEW) ---
def augment_data(X, y):
    """
    Doubles the dataset by creating a "Mirrored" version of every pose.
    Flips the X coordinate AND swaps Left/Right landmarks.
    """
    print(f"Augmenting data... (Original size: {len(X)})")
    
    # MediaPipe Landmark Mapping (Left <-> Right)
    # Nose (0) stays same. 
    # Left indices <-> Right indices
    SWAP_PAIRS = [
        (1, 4), (2, 5), (3, 6),    # Eyes
        (7, 8),                    # Ears
        (9, 10),                   # Mouth
        (11, 12),                  # Shoulders
        (13, 14),                  # Elbows
        (15, 16),                  # Wrists
        (17, 18), (19, 20), (21, 22), # Hands/Fingers
        (23, 24),                  # Hips
        (25, 26),                  # Knees
        (27, 28),                  # Ankles
        (29, 30), (31, 32)         # Feet
    ]

    X_aug = []
    y_aug = []

    for i in range(len(X)):
        # 1. Keep Original
        original_row = X[i]
        X_aug.append(original_row)
        y_aug.append(y[i])

        # 2. Create Mirrored Version
        # Copy the row so we don't modify the original
        mirrored_row = original_row.copy()
        
        # Reshape to (33, 4) to manipulate landmarks easier: [x, y, z, v]
        landmarks = mirrored_row.reshape(33, 4)
        
        # A. Flip X Coordinate (multiply by -1)
        landmarks[:, 0] = -landmarks[:, 0]
        
        # B. Swap Left/Right Body Parts
        for left_idx, right_idx in SWAP_PAIRS:
            # Store Left temporarily
            temp = landmarks[left_idx].copy()
            # Left becomes Right
            landmarks[left_idx] = landmarks[right_idx]
            # Right becomes Left
            landmarks[right_idx] = temp
            
        # Flatten back to 1D array
        X_aug.append(landmarks.flatten())
        y_aug.append(y[i])

    print(f"Augmentation Complete. (New size: {len(X_aug)})")
    return np.array(X_aug), np.array(y_aug)

# --- 2. NORMALIZATION (SAME AS BEFORE) ---
def normalize_landmarks(raw_data):
    processed_data = []
    for row in raw_data:
        lms = row.reshape(33, 4)
        coords = lms[:, :2] 
        
        left_hip = coords[23]
        right_hip = coords[24]
        hip_center = (left_hip + right_hip) / 2.0
        coords = coords - hip_center 
        
        max_dist = np.max(np.linalg.norm(coords, axis=1))
        if max_dist > 0:
            coords = coords / max_dist 

        processed_data.append(coords.flatten())
    return np.array(processed_data, dtype=np.float32)

# --- 3. MAIN TRAINING FLOW ---
def train():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found.")
        return

    df = pd.read_csv(INPUT_CSV)
    y_raw = df.iloc[:, 0].values
    X_raw = df.iloc[:, 1:].values.astype(np.float32)

    # STEP A: Augment (Mirror) the raw data
    X_augmented, y_augmented = augment_data(X_raw, y_raw)

    # STEP B: Normalize (Scale) the augmented data
    print("Normalizing geometry...")
    X_norm = normalize_landmarks(X_augmented)

    # STEP C: Encode Labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_augmented)
    
    classes = encoder.classes_
    with open(LABELS_FILENAME, "w") as f:
        f.write("\n".join(classes))
    print(f"Classes: {classes}")

    # STEP D: Split & Train
    X_train, X_test, y_train, y_test = train_test_split(X_norm, y_encoded, test_size=0.2, random_state=42)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(66,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(len(classes), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("Training...")
    model.fit(X_train, y_train, epochs=40, batch_size=32, validation_data=(X_test, y_test))

    print("Exporting TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    with open(MODEL_FILENAME, "wb") as f:
        f.write(tflite_model)
    print("Done!")

if __name__ == "__main__":
    train()
