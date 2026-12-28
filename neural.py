import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from PIL import Image
import numpy as np
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


class SimpleCNN(nn.Module):
    """CNN: Conv(1->32) -> ReLU -> Pool -> Conv(32->64) -> ReLU -> Pool -> FCs"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_dataloaders(batch_size=64):
    """Prepare MNIST train and test loaders."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)
    return train_loader, test_loader


def train(model, device, train_loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc


def evaluate(model, device, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def preprocess_image(path):
    img = Image.open(path).convert('L')

    img = img.resize((28, 28), Image.Resampling.LANCZOS)

    tensor = transforms.ToTensor()(img)

    if tensor.mean() > 0.5:
        tensor = 1.0 - tensor

    tensor = transforms.Normalize((0.1307,), (0.3081,))(tensor)

    return tensor



def load_model_weights(model, path, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--save', type=str, default='mnist_cnn.pth', help='where to save trained model')
    parser.add_argument('--load', type=str, help='path to model weights to load')
    parser.add_argument('--recognize', type=str, help='image file to recognize after training/loading')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    if args.load:
        load_model_weights(model, args.load, device)
    else:
        train_loader, test_loader = get_dataloaders(batch_size=64)
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train(model, device, train_loader, optimizer, criterion)
            test_acc = evaluate(model, device, test_loader)
            print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")
        torch.save(model.state_dict(), args.save)

    if args.recognize:
        tensor = preprocess_image(args.recognize)
        tensor = tensor.unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            img = tensor.squeeze().cpu().numpy()
            plt.imshow(img, cmap='gray')
            plt.colorbar()
            plt.title("What the network sees")
            plt.show()
            out = model(tensor)
            pred = int(out.argmax(dim=1).item())
        print(pred)


if __name__ == '__main__':
    main()
    