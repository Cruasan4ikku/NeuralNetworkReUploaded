import argparse
import torch
from PIL import Image
import numpy as np
from torchvision import transforms
from neural import SimpleCNN


def preprocess_image(path):
    img = Image.open(path).convert('L')

    img = img.resize((28, 28), Image.Resampling.LANCZOS)

    tensor = transforms.ToTensor()(img)

    if tensor.mean() > 0.5:
        tensor = 1.0 - tensor

    tensor = transforms.Normalize((0.1307,), (0.3081,))(tensor)

    return tensor


def load_model(path, device):
    """Instantiate model and load weights from `path`."""
    model = SimpleCNN().to(device)
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model, tensor, device):
    """Run model on single tensor and return predicted digit."""
    tensor = tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        pred = int(out.argmax(dim=1).item())
    return pred


def main():
    parser = argparse.ArgumentParser(description='Recognize MNIST digit from image')
    parser.add_argument('model', help='path to model .pth/.pt file')
    parser.add_argument('image', help='path to image file (jpg/png/img)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model, device)
    tensor = preprocess_image(args.image)
    pred = predict(model, tensor, device)
    print(pred)


if __name__ == '__main__':
    main()
    