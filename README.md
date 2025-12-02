# Neural-network-from-scrach
🧠 NumPy-Based MNIST Neural Network

A fully manual, from-scratch neural network built using only NumPy, trained on a balanced MNIST subset extracted with PyTorch utilities.

📌 Overview

This project implements a 4-layer fully connected neural network (300-200-100-10) using only NumPy.
It trains on 10,000 MNIST images (1,000 per digit) randomly sampled to create a balanced dataset.

The network uses:

ReLU activation for hidden layers

Softmax for the output layer

Cross-entropy loss

Manual backpropagation

Custom weight initialization

Training loop written from scratch

After training, weights and biases are saved into a file:

trained_weights.npz


This allows loading them later into another NumPy model.

📂 Project Structure
├── main.py                 # Main training script
├── trained_weights.npz     # Saved weights & biases (created after training)
└── README.md               # Documentation

🧮 Neural Network Architecture
Layer	Input Size	Output Size	Activation
Hidden 1	784	300	ReLU
Hidden 2	300	200	ReLU
Hidden 3	200	100	ReLU
Output	100	10	Softmax
✨ Key Features

✔ Trained entirely using manual forward + backward propagation
✔ Uses balanced dataset sampling (1,000 samples per digit)
✔ Saves all weights/biases into a single .npz file
✔ Designed to be simple, readable, and educational
✔ No ML frameworks for computation — pure NumPy math

📊 Dataset

The code uses PyTorch ONLY for loading MNIST:

mnist_train = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)


A custom function sed() selects 1,000 samples per digit to ensure balanced training.

▶️ How to Run
1. Install dependencies
pip install torch torchvision numpy

2. Run the script
python main.py


This will:

Load MNIST

Sample 1,000 images per digit

Normalize data

Train the neural network for 10,000 iterations

Print intermediate losses

Save weights into trained_weights.npz

💾 Saved Weights

After training, the following arrays are stored:

Name	Description
w1	Weights for Hidden Layer 1
w2	Weights for Hidden Layer 2
w3	Weights for Hidden Layer 3
wr	Weights for Output Layer
b1	Bias for Hidden Layer 1
b2	Bias for Hidden Layer 2
b3	Bias for Hidden Layer 3
br	Bias for Output Layer

Use them like this:

data = np.load("trained_weights.npz")
w1 = data["w1"]
b1 = data["b1"]

🧪 Inference (Think Function)

You can pass any MNIST-like input to:

neural_net.think(image_1x784)


It returns a 10-class probability distribution.

📘 Learning Purpose

This project is excellent for those who want to understand:

How neural networks work internally

Manual gradient calculation

Weight updates without ML frameworks

Softmax + Cross-entropy math

MNIST preprocessing and balancing

📜 License

This project is free to use and modify for educational purposes.
