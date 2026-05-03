import os
import cv2
import mediapipe as mp
import pandas as pd

# CONFIGURATION
DATASET_PATH = "dataset_raw"
OUTPUT_CSV = "fitness_poses_raw.csv"
MODEL_PATH = "models/pose_landmarker_heavy.task" 

def process_dataset():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Folder '{DATASET_PATH}' not found.")
        return

    # Setup MediaPipe Task options
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO, # Specifically for video files
        num_poses=1,
        min_pose_detection_confidence=0.7,
        min_pose_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )

    data = []
    classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])

    for class_name in classes:
        class_path = os.path.join(DATASET_PATH, class_name)
        video_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.mp4', '.mov', '.avi'))]
        
        for video_file in video_files:
            video_path = os.path.join(class_path, video_file)
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0: fps = 30 
            
            # Start a fresh landmarker for every video to reset the timestamp logic
            with PoseLandmarker.create_from_options(options) as landmarker:
                frame_idx = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    
                    # MediaPipe requires RGB, OpenCV provides BGR
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    
                    # Calculate timestamp in ms (required for VIDEO mode)
                    timestamp_ms = int(1000 * frame_idx / fps)
                    
                    # Process frame
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)
                    
                    if result.pose_landmarks:
                        # Extract the 33 landmarks for the first detected person
                        landmarks = result.pose_landmarks[0]
                        row = [class_name]
                        for lm in landmarks:
                            row.extend([lm.x, lm.y, lm.z, lm.visibility])
                        data.append(row)
                    
                    frame_idx += 1
                
                cap.release()
                print(f"Processed {video_file} ({frame_idx} frames)")

    # Save results
    if data:
        headers = ['label']
        for i in range(33):
            headers.extend([f'x{i}', f'y{i}', f'z{i}', f'v{i}'])
        
        pd.DataFrame(data, columns=headers).to_csv(OUTPUT_CSV, index=False)
        print(f"\nSUCCESS: Saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    process_dataset()