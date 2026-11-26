# Handwritten Digit Classifier

A machine learning project that recognizes handwritten digits (0–9) using neural networks and the MNIST dataset.

## Project Overview

This project explores handwritten digit recognition using three different approaches:

- Logistic Regression using Scikit-learn
- Neural Network implemented from scratch using NumPy
- Neural Network built using PyTorch

It also includes an interactive web application built with Streamlit, allowing users to draw digits and receive predictions from the trained PyTorch model.


## Technologies Used

- **Python** – Primary programming language
- **NumPy** – Neural network implementation from scratch
- **Pandas** – Data manipulation
- **Matplotlib & Seaborn** – Data visualization
- **Scikit-learn** – Logistic Regression baseline and model evaluation
- **PyTorch** – Neural network implementation and training
- **Torchvision** – Loading the MNIST dataset
- **Streamlit** – Interactive web application


## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Nishad-Kadam/handwritten-digit-classifier.git
cd handwritten-digit-classifier
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**
```cmd
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app/app.py
```

The application will open in your browser.


## Dataset

This project uses the **MNIST handwritten digits dataset**.

- Total images: 70,000
- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Color format: Grayscale
- Classes: 10 (Digits 0–9)

Pixel values are normalized to the range [0, 1] before being passed to the models.


## Model Architecture

Both neural network implementations use the following architecture:

**784 → 128 → 10**

- **Input layer:** 784 neurons (28 × 28 flattened image)
- **Hidden layer:** 128 neurons with ReLU activation
- **Output layer:** 10 neurons (One for each digit, 0–9)

The PyTorch model uses:
- Cross-Entropy Loss
- Adam optimizer
- Learning rate: 0.001
- Batch size: 128
- Training epochs: 5

The NumPy implementation uses forward propagation, backpropagation, and gradient descent.


## Results

The models were evaluated on the MNIST test dataset.

| Model | Test Accuracy |
|---|---:|
| Logistic Regression (Scikit-learn) | 92.68% |
| Neural Network (NumPy) | 90.82% |
| Neural Network (PyTorch) | 97.01% |

The PyTorch implementation achieved the highest test accuracy of **97.01%**.

These results demonstrate how different machine learning approaches perform on handwritten digit classification.


## Interactive Application

This project includes a web application built with Streamlit.

Users can:
- Draw handwritten digits (0–9) on an interactive canvas.
- Submit their drawings for prediction.
- View the predicted digit and model confidence.

The application uses the trained PyTorch model to make predictions on user-drawn images.


## Live Demo

Try the Handwritten Digit Classifier directly in your browser:

https://handwritten-digit-classifier-ai.streamlit.app/

No installation required. Simply open the app, draw a digit, and see the model's prediction.


## Project Structure

```text
hdc/
├── app/
│   └── app.py
├── models/
│   └── digit_classifier.pth
├── notebooks/
│   ├── 01_mnist_exploration.ipynb
│   ├── 02_neural_network_from_scratch.ipynb
│   └── 03_pytorch_neural_network.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```


## Key Learnings

Through this project, I gained practical experience with:

- Exploring and preprocessing image datasets.
- Implementing Logistic Regression using Scikit-learn.
- Building a neural network from scratch using NumPy.
- Understanding forward propagation, backpropagation, and gradient descent.
- Training and evaluating neural networks using PyTorch.
- Using GPU acceleration for model training.
- Building an interactive web application with Streamlit.
- Saving and loading trained models for inference.