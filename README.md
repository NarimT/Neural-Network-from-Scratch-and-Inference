# 🧠 Neural Network from Scratch — MNIST Digit Recognition

This project implements a **Feed-Forward Neural Network (FNN)** from scratch using **NumPy and SciPy** for digit recognition on the **MNIST dataset**.

Based on the book *Make Your Own Neural Network: A Gentle Journey Through the Mathematics of Neural Networks, and Making Your Own Using the Python Computer Language* by **Tariq Rashid**.

## ✨ Features

- Full training pipeline with MNIST dataset (`mnist_train.csv`, `mnist_test.csv`)
- Model saving/loading with **Joblib**
- Real-time digit prediction from **webcam**
- Jupyter notebook walkthrough for training and analysis
- Example image-based inference (`IMG_2900.jpg`)

---

## 📁 Folder Structure

```
NEURAL_NETWORK/
├── __pycache__/                         # Auto-generated cache folder
├── 23.py                                # Real-time webcam inference
├── digits_model.joblib                  # Trained neural network model
├── IMG_2900.jpg                         # Sample test image
├── mnist_test.csv                       # Test dataset (not included in repo)
├── mnist_train.csv                      # Training dataset (not included in repo)
├── Neural_Network_from_scratch.ipynb    # Notebook for training, testing, and visualization
├── neural_network.py                    # Core NeuralNetwork class definition
├── Screenshot.png                       # Example output screenshot
└── README.md                            # This documentation file
```

---

## ⚙️ Requirements

**Step 1:** Install the required dependencies before running the project:

```bash
pip install numpy pandas scipy matplotlib opencv-python joblib
```

**Step 2:** Download the MNIST dataset in CSV format if not already available:
- [MNIST Train CSV](https://pjreddie.com/projects/mnist-in-csv/)
- [MNIST Test CSV](https://pjreddie.com/projects/mnist-in-csv/)

---

## 🚀 Usage

### 🧩 1. Train the Neural Network

**Option A: Using Jupyter Notebook (Recommended)**

Open and run the training notebook:

```bash
jupyter notebook Neural_Network_from_scratch.ipynb
```

This will:
- Load the MNIST CSV files
- Train a simple neural network with one hidden layer
- Save the trained model as `digits_model.joblib`

**Option B: Using Python Script**

Alternatively, train the model directly in Python:

```python
python neural_network.py
```

---

### 🎥 2. Real-Time Webcam Prediction

Run live digit prediction using your webcam:

```bash
python 23.py
```

**What it does:**
- Opens your webcam feed
- Draws a small green box (ROI) on screen
- Converts the ROI to grayscale and resizes to 28×28 pixels
- Predicts the digit using the trained model (`digits_model.joblib`)
- Displays the prediction in real-time
- Press `q` to quit

---

### 🧠 3. Test on Static Image

You can also test the model on a saved image (e.g., `IMG_2900.jpg`):

<img src="IMG_2900.jpg" alt="Screenshot" width="200" />

```python
import cv2 as cv
import joblib
from neural_network import NeuralNetwork
import numpy as np

# Load the trained model
model = joblib.load("digits_model.joblib")

# Read and preprocess the image
img = cv.imread("IMG_2900.jpg")
img = img[2000:2500, 1400:1700]   # Crop region of interest
img = cv.resize(img, (28, 28))
img = cv.cvtColor(img, cv.COLOR_RGB2GRAY)

# Reshape for model input
img = np.reshape(img, (1, 784))
output = model.query(img)

# Display prediction
print(f"The network predicts: {np.argmax(output)}")
```

---

## 🧾 Model Overview

| Parameter         | Description                      |
|-------------------|----------------------------------|
| Input nodes       | 784 (28×28 image)                |
| Hidden nodes      | 100                              |
| Output nodes      | 10 (digits 0–9)                  |
| Learning rate     | 0.3                              |
| Activation        | Sigmoid (scipy.special.expit)    |
| Training epochs   | 2                                |
| Training accuracy | ~95–97% on MNIST test set        |

---

## 💡 Common Error Fixes

**Error:**
```
AttributeError: Can't get attribute 'NeuralNetwork' on <module '__main__'>
```

**✅ Solution:**

Ensure the class `NeuralNetwork` is defined in a file (like `neural_network.py`) and imported before loading:

```python
from neural_network import NeuralNetwork
import joblib

model = joblib.load('digits_model.joblib')
```

Also, avoid using `lambda` inside the class (use a defined function instead):

```python
def sigmoid(x):
    return scipy.special.expit(x)

self.activation_function = sigmoid
```

---

## 📷 Example Output

Once running, your webcam window will look like this:

![Screenshot](Screenshot.png)

**Console output:**
```
The network predicts: 7
```

---

## 👨‍💻 Author

**Nariman**  
Master's Student – Data Science & Artificial Intelligence  
📧 125983l@ait.asia  
🗓️ Last updated: November 2025

---

## 🔗 Future Work

- Integrate YOLOv8 for object detection (fine-tuning on Pascal VOC)
- Compare performance with PyTorch-based networks
- Add visualization of weight matrices and activations
