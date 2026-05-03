# Model creation setup

This folder contains the Python scripts used to extract MediaPipe pose landmarks from videos and train the exercise classifier exported as `fitness_classifier.tflite`.

## Python version

Use Python `3.12.3` for this folder. A `.python-version` file is included so `pyenv` can select the right version automatically, but `pyenv` is optional. The important part is that the virtual environment is created with Python 3.12.

With `pyenv`:

```sh
cd model_creation
pyenv install 3.12.3
pyenv local 3.12.3
python -m venv .venv
```

Without `pyenv`, install Python 3.12 from your OS package manager or from <https://www.python.org/downloads/>, then create the virtual environment with that interpreter:

```sh
cd model_creation
python3.12 -m venv .venv
```

Activate and install the dependencies:

```sh
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activation is:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Pose landmarker model

`extract_data.py` expects the MediaPipe model at:

```text
model_creation/models/pose_landmarker_heavy.task
```

Create the folder and download the heavy model:

```sh
mkdir -p models
curl -L -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

MediaPipe documents the available Pose Landmarker model bundles here:
<https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker>

The Python usage guide is here:
<https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python>

## Dataset layout

Put raw exercise videos under `dataset_raw`, grouped by class name:

```text
dataset_raw/
  squat_down/
    example.mp4
  standing_neutral/
    example.mp4
```

Each folder name becomes the label written to `fitness_poses_raw.csv` and then to `labels.txt`.

## Run the pipeline

From `model_creation` with the virtual environment activated:

```sh
python extract_data.py
python train_model.py
```

Outputs:

- `fitness_poses_raw.csv`: extracted pose landmarks.
- `labels.txt`: label order used by the classifier.
- `fitness_classifier.tflite`: model used by the Flutter app.

After training, copy the generated `fitness_classifier.tflite` and `labels.txt` to the app `assets/` folder if you want the Flutter app to use the new model.
