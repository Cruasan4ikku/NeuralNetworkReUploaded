# NeuralNetwork

A simple PyTorch project for recognizing handwritten digits from the MNIST dataset using a convolutional neural network (CNN).

The project supports two modes of operation:

- training the model on the MNIST dataset and saving the weights;
- recognizing a digit in an arbitrary image using a pre-trained or custom-trained model.

## Features

- loading the MNIST dataset via `torchvision`;
- training on either CPU or GPU (`CUDA`);
- a CNN architecture featuring two convolutional layers;
- model accuracy evaluation on the test set after each epoch;
- saving and loading model weights;
- preprocessing for PNG, JPG, and other image formats;
- prediction of digits from `0` to `9`.

## Project Structure

```text
NeuralNetwork/
├── neural.py          # network architecture, training, evaluation, and recognition
├── recognize.py       # standalone CLI interface for image recognition
└── data/MNIST/raw/    # MNIST dataset files
```

## Model Architecture

The `SimpleCNN` class takes an input image of size `1 x 28 x 28`:

1. `Conv2d(1, 32, kernel_size=3)` followed by ReLU;
2. `MaxPool2d(2)` — downsampling the feature map;
3. `Conv2d(32, 64, kernel_size=3)` followed by ReLU;
4. `MaxPool2d(2)` — downsampling the feature map;
5. a fully connected layer mapping `64 x 5 x 5` to `128`;
6. an output layer mapping `128` to `10` (representing the ten digit classes). The training process uses the Adam optimizer with a learning rate of `1e-3` and the `CrossEntropyLoss` function.

## Requirements

- Python 3.9 or newer;
- `pip` package manager.

Core libraries:

- `torch`;
- `torchvision`;
- `Pillow`;
- `numpy`;
- `matplotlib`.

## Installation

```powershell
cd C:\Projects\NeuralNetwork
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install torch torchvision pillow numpy matplotlib
```

If your local PowerShell policy prevents the activation of the virtual environment, you can run Python directly via `.venv\Scripts\python.exe` without activating it.

## Training the Model

Upon the first run, `torchvision` will automatically download the MNIST dataset into the `data/MNIST/raw` directory.

```powershell
python neural.py --epochs 5 --save mnist_cnn.pth
```

Arguments:

| Argument | Purpose | Default Value |
|---|---|---:|
| `--epochs` | Number of training epochs | `5` |
| `--save` | Path to save the model weights | `mnist_cnn.pth` |
| `--load` | Load an existing model instead of training | Not set |
| `--recognize` | Perform image recognition after training or loading | Not set |

Example of training output:

```text
Epoch 1: Train Loss=<value>, Train Acc=<value>%, Test Acc=<value>%
Epoch 2: Train Loss=<value>, Train Acc=<value>%, Test Acc=<value>%
```

Actual loss and accuracy values ​​may vary depending on library versions, hardware, and random initialization. ## Image Recognition

A separate script takes a model file and an image file as input:

```powershell
python recognize.py mnist_cnn.pth digit.png
```

The predicted digit is output to the console, for example:

```text
<a digit from 0 to 9>
```

You can also perform recognition on one of the provided example files:

```powershell
python recognize.py mnist_cnn.pth digit1.png
python recognize.py mnist_cnn.pth digit2.png
python recognize.py mnist_cnn.pth digit3.png
python recognize.py mnist_cnn.pth digit4.png
```

To load a pre-trained model and perform recognition in a single command, use `neural.py`:

```powershell
python neural.py --load mnist_cnn.pth --recognize digit.png
```

This mode also displays a plot of the normalized image as it is seen by the neural network.

## Image Preprocessing

Before being fed into the network, the image undergoes the following transformations:

1. it is converted to grayscale;
2. it is scaled to `28 x 28` pixels;
3. it is converted into a PyTorch tensor;
4. if light pixels predominate, the image is inverted so that the background becomes dark;
5. it is normalized using the MNIST dataset parameters: a mean of `0.1307` and a standard deviation of `0.3081`.

For the best results, the image should contain a single, clearly drawn digit against a contrasting background.
