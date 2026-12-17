# Air-Writing Alphabet Recognition

A computer vision and deep learning project that recognizes uppercase English letters (`A–Z`) written in the air using a webcam and an index fingertip tracked with MediaPipe.

The system captures the fingertip trajectory, converts it into a normalized `28 × 28` grayscale image, and uses a trained CNN to predict the written letter.

## Features

- Webcam-based hand tracking with the MediaPipe Tasks API
- Index fingertip tracking using hand landmark `8`
- Air-writing trajectory visualization
- Conversion of trajectories into `28 × 28` grayscale images
- CNN-based uppercase alphabet classification (`A–Z`)
- Live prediction with confidence scores
- Manual controls for drawing, clearing, and prediction

## Pipeline

```text
Webcam
   ↓
MediaPipe hand landmark detection
   ↓
Index fingertip coordinate extraction
   ↓
Trajectory collection
   ↓
Trajectory normalization and rasterization
   ↓
28 × 28 grayscale image
   ↓
CNN model
   ↓
Predicted letter and confidence
```

## Project Structure

```text
air-writing-recognition/
├── data/
│   ├── A/
│   ├── B/
│   ├── ...
│   └── Z/
├── models/
│   └── air_handwriting_cnn.keras
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── data_split.py
│   ├── prepare_data.py
│   ├── model.py
│   ├── compile_model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualization.py
│   └── trajectory.py
├── app/
│   ├── predict.py
│   ├── test_predict.py
│   ├── camera.py
│   ├── hand_tracking.py
│   ├── air_trace.py
│   ├── trajectory_preview.py
│   ├── predict_trajectory.py
│   └── live_recognizer.py
├── artifacts/
├── hand_landmarker.task
├── requirements.txt
└── README.md
```

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- MediaPipe
- scikit-learn
- Matplotlib

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

The MediaPipe hand landmarker model must be available at:

```text
hand_landmarker.task
```

## Dataset

The model uses an air-written alphabet dataset containing 26 classes, one for each uppercase letter from `A` to `Z`.

The current local dataset contains 1,300 samples with an image shape of `28 × 28`.

Each sample is stored as a NumPy `.npy` file in its corresponding class directory.

## Model Architecture

```text
Input: 28 × 28 × 1

Conv2D(32, 3 × 3, ReLU)
MaxPooling2D(2 × 2)

Conv2D(64, 3 × 3, ReLU)
MaxPooling2D(2 × 2)

Conv2D(128, 3 × 3, ReLU)

Flatten
Dense(128, ReLU)
Dropout(0.5)

Dense(26, Softmax)
```

The model uses the Adam optimizer, sparse categorical crossentropy, accuracy, and early stopping based on validation loss.

## Training

Run from the project root:

```powershell
python -m src.train
```

The training script loads and normalizes the dataset, performs a stratified train/test split, trains the CNN, evaluates it, and saves the model to:

```text
models/air_handwriting_cnn.keras
```

## Evaluation

```powershell
python -m src.evaluate
```

This generates test metrics, a confusion matrix, and sample prediction visualizations.

## Webcam and Tracking Tests

Webcam test:

```powershell
python -m app.camera
```

Hand tracking test:

```powershell
python -m app.hand_tracking
```

Air-writing trace:

```powershell
python -m app.air_trace
```

Trajectory preview:

```powershell
python -m app.trajectory_preview
```

The trajectory preview saves the generated image to:

```text
artifacts/trajectory.npy
```

Predict a saved trajectory:

```powershell
python -m app.predict_trajectory
```

## Live Recognizer

Run the integrated application:

```powershell
python -m app.live_recognizer
```

Controls:

- `p`: Predict the currently drawn letter
- `c`: Clear the trajectory and prediction
- `q`: Quit

Current workflow:

1. Draw one uppercase letter in the air.
2. Press `p` to predict.
3. Press `c` before drawing the next letter.


## Limitations

- The model may be sensitive to differences between dataset images and webcam trajectories.
- The current system recognizes one letter at a time.
- Prediction is triggered manually with the `p` key.
- Lighting, camera position, hand visibility, and tracking quality can affect performance.
- Confidence scores do not guarantee correctness.

## Future Improvements

- Automatic detection of writing completion
- Trajectory smoothing and noise filtering
- Stroke-width normalization
- Webcam-specific training data
- Continuous word writing
- Improved user interface
- Prediction history and reset controls
- Structured evaluation across all 26 letters

## Development Note

Run package modules from the project root using `python -m`:

```powershell
python -m app.live_recognizer
```

This ensures imports from the `src` package resolve correctly.
