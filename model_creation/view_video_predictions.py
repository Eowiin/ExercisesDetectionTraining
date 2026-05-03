import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEOS_DIR = BASE_DIR / "testing_videos"
DEFAULT_MODEL_PATH = BASE_DIR / "fitness_classifier.tflite"
DEFAULT_LABELS_PATH = BASE_DIR / "labels.txt"
DEFAULT_POSE_MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_heavy.task"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
POSE_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 29),
    (28, 30),
    (29, 31),
    (30, 32),
    (27, 31),
    (28, 32),
)


def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)

    left_hip = coords[23]
    right_hip = coords[24]
    hip_center = (left_hip + right_hip) / 2.0
    coords = coords - hip_center

    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords = coords / max_dist

    return coords.flatten().astype(np.float32)


def load_labels(labels_path):
    with labels_path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def load_interpreter(model_path):
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def classify_pose(interpreter, input_details, output_details, normalized_landmarks, labels):
    input_index = input_details[0]["index"]
    output_index = output_details[0]["index"]
    input_data = np.expand_dims(normalized_landmarks, axis=0).astype(np.float32)

    interpreter.set_tensor(input_index, input_data)
    interpreter.invoke()

    probabilities = interpreter.get_tensor(output_index)[0]
    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])

    if best_index >= len(labels):
        return f"class_{best_index}", confidence
    return labels[best_index], confidence


def find_videos(videos_dir, selected_videos):
    if selected_videos:
        return [Path(video).expanduser().resolve() for video in selected_videos]

    if not videos_dir.exists():
        return []

    return sorted(
        path for path in videos_dir.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS
    )


def draw_landmarks(frame, landmarks):
    height, width = frame.shape[:2]
    for start_idx, end_idx in POSE_CONNECTIONS:
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        start_point = (int(start.x * width), int(start.y * height))
        end_point = (int(end.x * width), int(end.y * height))
        cv2.line(frame, start_point, end_point, (0, 200, 255), 2)

    for landmark in landmarks:
        point = (int(landmark.x * width), int(landmark.y * height))
        cv2.circle(frame, point, 3, (255, 255, 255), -1)


def draw_label(frame, text, confidence=None):
    if confidence is None:
        line = text
        color = (0, 0, 255)
    else:
        line = f"{text}: {confidence:.2%}"
        color = (0, 220, 0) if confidence >= 0.7 else (0, 190, 255)

    cv2.rectangle(frame, (10, 10), (520, 62), (0, 0, 0), -1)
    cv2.putText(
        frame,
        line,
        (24, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )


def open_writer(save_dir, video_path, fps, frame_width, frame_height):
    if save_dir is None:
        return None

    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / f"{video_path.stem}_predictions.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))


def process_video(video_path, args, landmarker, interpreter, input_details, output_details, labels):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return True

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_writer(args.save_dir, video_path, fps, frame_width, frame_height)

    print(f"Playing {video_path}")
    frame_idx = 0
    paused = False

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(1000 * frame_idx / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                normalized = normalize_landmarks(landmarks)
                label, confidence = classify_pose(
                    interpreter, input_details, output_details, normalized, labels
                )
                draw_landmarks(frame, landmarks)
                draw_label(frame, label, confidence)
            else:
                draw_label(frame, "No pose detected")

            if writer is not None:
                writer.write(frame)

            frame_idx += 1

        cv2.imshow("Fitness pose predictions", frame)
        key = cv2.waitKey(1 if paused else max(1, int(1000 / fps))) & 0xFF
        if key in (ord("q"), 27):
            cap.release()
            if writer is not None:
                writer.release()
            return False
        if key == ord(" "):
            paused = not paused

    cap.release()
    if writer is not None:
        writer.release()
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Display exercise labels and classifier confidence on test videos."
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=DEFAULT_VIDEOS_DIR,
        help="Directory containing test videos. Used when --video is not provided.",
    )
    parser.add_argument(
        "--video",
        action="append",
        help="Path to a specific video. Can be used multiple times.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the TFLite classifier.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="Path to labels.txt.",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=DEFAULT_POSE_MODEL_PATH,
        help="Path to the MediaPipe pose landmarker .task file.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        help="Optional directory where annotated videos are saved.",
    )
    parser.add_argument("--min-pose-detection-confidence", type=float, default=0.7)
    parser.add_argument("--min-pose-presence-confidence", type=float, default=0.7)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.7)
    return parser.parse_args()


def main():
    args = parse_args()
    args.videos_dir = args.videos_dir.expanduser().resolve()
    args.model = args.model.expanduser().resolve()
    args.labels = args.labels.expanduser().resolve()
    args.pose_model = args.pose_model.expanduser().resolve()
    if args.save_dir is not None:
        args.save_dir = args.save_dir.expanduser().resolve()

    for required_path in (args.model, args.labels, args.pose_model):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    labels = load_labels(args.labels)
    interpreter, input_details, output_details = load_interpreter(args.model)
    videos = find_videos(args.videos_dir, args.video)

    if not videos:
        print(f"No videos found in {args.videos_dir}")
        print("Add videos there, or pass one or more --video paths.")
        return

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.pose_model)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=args.min_pose_detection_confidence,
        min_pose_presence_confidence=args.min_pose_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    for video_path in videos:
        # A fresh landmarker lets each video restart timestamps at 0 in VIDEO mode.
        with PoseLandmarker.create_from_options(options) as landmarker:
            should_continue = process_video(
                video_path,
                args,
                landmarker,
                interpreter,
                input_details,
                output_details,
                labels,
            )
        if not should_continue:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
