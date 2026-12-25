# DigitVision - Handwritten Digit Recognition System

DigitVision is a Streamlit application that recognizes handwritten digits with a trained
Artificial Neural Network (ANN). It was built as an industrial internship project.
The original `ann_model.keras` is reused as it is (no retraining).

## Features

| Page | What it does |
|------|--------------|
| Dashboard | Welcome section, feature cards, session statistics, recent activity, workflow |
| Single Digit Recognition | Upload PNG/JPG/JPEG, see the predicted digit, confidence and probabilities for 0-9 |
| Sequence Recognition | Upload an image of a number (e.g. 202612). OpenCV separates the digits, the ANN reads each one |
| Draw & Recognize | Draw ONE digit on a canvas, press Recognize (or Clear) |
| Prediction History | Session history with CSV download and Clear option |
| About Project | Overview, model details, limitations |

## Project structure

```
DigitVision/
├── main.py                  # Streamlit app: UI and all pages
├── ann_model.keras          # Original trained ANN (784 -> 128 -> 64 -> 10, softmax)
├── requirements.txt
├── README.md
├── .streamlit/config.toml   # Light theme settings
└── utils/
    ├── preprocessing.py     # Grayscale, inversion, threshold, 28x28 resize, normalization
    ├── prediction.py        # Cached model loading and prediction
    └── segmentation.py      # OpenCV contour-based digit separation
```

## Installation (Windows PowerShell, VS Code)

Use Python 3.10, 3.11 or 3.12 (TensorFlow does not support newer versions in this setup).

```powershell
cd path\to\DigitVision
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run main.py
```

If PowerShell blocks activation, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

If Streamlit asks for an email address on the first run, just press Enter.
The app opens at http://localhost:8501.

Important: `streamlit==1.38.0` and `streamlit-drawable-canvas==0.9.3` are pinned on purpose.
Newer Streamlit versions break the drawing canvas.

## How recognition works

1. Image is loaded and converted to grayscale.
2. Otsu thresholding makes the digit white on a black background (this is the inversion step; the
   background colour is detected automatically, so dark-on-light and light-on-dark images both work).
3. For numbers, `cv2.findContours` finds each digit; boxes are sorted from left to right.
4. Each digit is cropped, resized to fit 20x20 pixels, centred in a 28x28 frame (like MNIST).
   Very thin strokes are thickened slightly.
5. Pixel values are normalized to 0-1 and passed to the ANN.
6. The model's softmax output gives the digit and the confidence (the real probability, not a fixed value).

## Limitations

- The ANN was trained on MNIST, so it works best on clear, handwritten-style digits.
- Sequence mode reads one line of digits with small gaps. Touching digits can be merged
  (a warning is shown when a box looks too wide).
- Photos with shadows, ruled paper or busy backgrounds can reduce accuracy.
- Draw & Recognize supports one digit at a time.
- History is kept only for the current browser session (no database).

## Testing notes

Tested with Streamlit 1.38.0, TensorFlow 2.19 (CPU), OpenCV 5 headless and Python 3.12 on Linux,
using a headless browser (page navigation, uploads, invalid files, blank images, mouse drawing).
Not tested on Windows or with MNIST test images (not downloadable in the test environment).
