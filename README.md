# 🧠 Neural Network from Scratch — MNIST Digit Recognition
According to the book chapters MMake Your Own Neural Network: A Gentle Journey Through the Mathematics of Neural Networks, and Making Your Own Using the Python Computer Language
Book by Tariq Rashid


This project implements a **Feed-Forward Neural Network (FNN)** from scratch using **NumPy and SciPy** for digit recognition on the **MNIST dataset**.

It also includes:
- A full training pipeline (`mnist_train.csv`, `mnist_test.csv`)
- Model saving/loading with **Joblib**
- Real-time digit prediction from **webcam**
- Notebook walkthrough for analysis
- Example image-based inference (`IMG_2900.jpg`)

---

## 📁 Folder Structure
NEURAL_NETWORK/
├── pycache/ # auto-generated cache folder
├── 23.py # real-time webcam inference
├── digits_model.joblib # trained neural network model
├── IMG_2900.jpg # sample test image
├── mnist_test.csv # test dataset
├── mnist_train.csv # training dataset
├── Neural_Network_from_scratch.ipynb# notebook for training, testing, and visualization
├── neural_network.py # core NeuralNetwork class definition
└── README.md # this documentation file


---

## ⚙️ Requirements
Install dependencies before running:
```bash
pip install numpy pandas scipy matplotlib opencv-python joblib
🧩 1. Train the Neural Network
Open and run the notebook:

bash
Copy code
jupyter notebook Neural_Network_from_scratch.ipynb
This will:

Read MNIST CSV files

Train a simple neural network with one hidden layer

Save the trained model as digits_model.joblib

You can also train directly in Python:

bash
Copy code
python neural_network.py
🎥 2. Real-Time Webcam Prediction
To run live digit prediction using your webcam:

bash
Copy code
python 23.py
What it does:

Opens your webcam

Draws a small green box ROI on screen

Converts that region to grayscale and resizes to 28×28

Predicts the digit using the trained model (digits_model.joblib)

Displays the prediction in real-time

Press q to quit

🧠 3. Test on Static Image
You can also test on a saved image (e.g. IMG_2900.jpg):

python
Copy code
import cv2 as cv
import joblib
from neural_network import NeuralNetwork
import numpy as np

model = joblib.load("digits_model.joblib")

img = cv.imread("IMG_2900.jpg")
img = img[2000:2500, 1400:1700]   # crop region
img = cv.resize(img, (28, 28))
img = cv.cvtColor(img, cv.COLOR_RGB2GRAY)

img = np.reshape(img, (1, 784))
output = model.query(img)

print(f"The network predicts: {np.argmax(output)}")
🧾 Model Overview
Parameter	Description
Input nodes	784 (28×28 image)
Hidden nodes	100
Output nodes	10 (digits 0–9)
Learning rate	0.3
Activation	Sigmoid (scipy.special.expit)
Training epochs	2
Training accuracy	~95–97% on MNIST test set

💡 Common Error Fixes
Error:
AttributeError: Can't get attribute 'NeuralNetwork' on <module '__main__'>

✅ Solution:
Ensure the class NeuralNetwork is defined in a file (like neural_network.py) and imported before loading:

python
Copy code
from neural_network import NeuralNetwork
import joblib
model = joblib.load('digits_model.joblib')
Also, avoid using lambda inside the class (use a defined function instead):

python
Copy code
def sigmoid(x):
    return scipy.special.expit(x)
self.activation_function = sigmoid
📷 Example Output
Once running, your webcam window will look like this:


!/Screenshot.png
bash
Copy code
The network predicts: 5
🧾 Author
Nariman
Master’s Student – Data Science & Artificial Intelligence
📧 125983l@ait.asia
🗓️ Last updated: November 2025

🔗 Future Work
Integrate YOLOv8 for object detection (fine-tuning on Pascal VOC)

Compare performance with PyTorch-based networks

Add visualization of weight matrices and activations

