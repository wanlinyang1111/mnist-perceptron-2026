# MNIST Perceptron

A simple feedforward neural network that can recognize handwritten digits (0-9) from scratch, built in Java without any ML libraries.

## How It Works

The network has 3 layers:
- Input layer: 784 neurons (one per pixel, 28x28 image)
- Hidden layer: 128 neurons with ReLU activation
- Output layer: 10 neurons with Softmax activation (one per digit)

Training uses backpropagation with cross-entropy loss. Nothing fancy, just the math.

## Results

Trained on 60,000 MNIST images, tested on 10,000.

| Epoch | Test Accuracy |
|-------|--------------|
| 1     | 95.90%       |
| 2     | 96.31%       |
| 3     | 96.68%       |
| 4     | 96.98%       |
| 5     | 97.28%       |

### Confusion Matrix

```
        0     1     2     3     4     5     6     7     8     9
   0:  972     0     1     0     1     2     0     0     3     1
   1:    0  1129     0     1     2     0     1     0     2     0
   2:    3     6  1000     6     4     0     3     3     7     0
   3:    1     0     5   973     0    14     0     3     5     9
   4:    1     0     2     0   973     0     4     0     1     1
   5:    3     1     0     2     2   879     1     0     3     1
   6:    3     4     1     0     6    26   916     0     2     0
   7:    1    12    12     1     6     0     0   972     8    16
   8:    4     2     2     4     7     9     0     3   941     2
   9:    3     3     1     3    18     4     1     2     1   973
```

Rows = actual digit, Columns = predicted digit. Numbers on the diagonal are correct predictions.

## Project Structure

```
mnist-perceptron-2026/
├── data/
│   ├── train-images-idx3-ubyte   # 60,000 training images
│   ├── train-labels-idx1-ubyte   # 60,000 training labels
│   ├── t10k-images-idx3-ubyte    # 10,000 test images
│   └── t10k-labels-idx1-ubyte    # 10,000 test labels
└── src/
    ├── main/java/
    │   ├── Main.java                        # entry point, training loop
    │   ├── data/MnistLoader.java            # reads MNIST binary files
    │   └── network/
    │       ├── NeuralNetwork.java           # forward pass + backpropagation
    │       ├── Layer.java                   # single layer with weights/biases
    │       └── ActivationFunction.java      # ReLU and Softmax
    └── test/java/network/
        └── NeuralNetworkTest.java           # 19 unit tests
```

## How to Run

1. Download MNIST dataset from [Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) and put the 4 unzipped files into the `data/` folder
2. Open project in IntelliJ IDEA
3. Add JUnit 4.13.2 and Hamcrest 1.3 as dependencies
4. Run `Main.java` to train and evaluate
5. Run `NeuralNetworkTest.java` to run unit tests (17/17 should pass)

## Unit Tests

19 unit tests covering:
- ReLU and Softmax correctness
- Layer output size and value range
- Network forward pass, prediction range, and training convergence
- Weight updates after backpropagation
- Edge cases: all-zero and all-one inputs


All 19 tests pass ✅
<img width="1496" height="967" alt="Screenshot 2026-04-08 at 14 14 53" src="https://github.com/user-attachments/assets/3f17dc5a-418e-440e-8c14-25c103aa0d94" />

## Data

MNIST dataset: 70,000 grayscale images of handwritten digits (28x28 pixels), split into 60,000 training and 10,000 test samples.
