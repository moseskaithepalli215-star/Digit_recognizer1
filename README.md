# Digit Sketchpad Recognizer

A browser-based handwritten digit recognition demo. Draw a digit (0–9) with a mouse, touchpad, or touchscreen. A TensorFlow model returns the predicted digit and class probabilities.

## Requirements
- Python 3.10 or newer (a TensorFlow-supported Python version)
- VS Code or another editor
- Chrome, Edge, Firefox, or another modern browser
- Internet connection for the first MNIST dataset download

## Setup (Windows PowerShell)
Open a terminal in this project folder:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run:
`venv\Scripts\activate.bat`

## Train the model
Default: MLP classifier

```bash
python train_model.py
```

Optional: train a CNN classifier instead

```bash
python train_model.py --model cnn --epochs 5
```

Training downloads MNIST the first time and saves `digit_model.keras` in this folder. The web app supports either model.

## Start the website

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

Stop the server with Ctrl+C in the terminal.

## Project structure

```text
digit-sketchpad-recognizer/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

`digit_model.keras` is created after training and is intentionally not included in the ZIP because it is generated locally.

## Notes
- The drawing is converted to a 28 × 28 grayscale image before prediction.
- This is a learning/demo implementation. For better accuracy, improve preprocessing by cropping the digit, preserving its aspect ratio, and centering it in the 28 × 28 image, as MNIST digits are centered.
- Prediction confidence is the model's softmax output, not a guarantee that the prediction is correct.
