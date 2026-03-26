import torch
import torch.nn as nn
import torch.nn.functional as F

class CatDogCNN(nn.Module):
    def __init__(self):
        super(CatDogCNN, self).__init__()
        # Input: [batch_size, 3, 64, 64]
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        # After 2x pooling of 64x64, height/width is 16x16
        # 32 channels * 16 * 16 = 8192 parameters
        self.fc1 = nn.Linear(32 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 1)
        
    def forward(self, x):
        # Convolutional layers with ReLU & Pooling
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten for fully connected layers
        x = x.view(-1, 32 * 16 * 16)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        # Sigmoid to output probability (0 = Cat, 1 = Dog)
        x = torch.sigmoid(self.fc2(x))
        return x

def train_model(model, criterion, optimizer, dataloader, epochs=5):
    """Trains the CNN model over the given dataloader."""
    model.train()
    loss_val = 0.0
    for epoch in range(epochs):
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            loss_val = loss.item()
    return loss_val

def predict(model, inputs):
    """Runs inference on a batch of images and returns probabilities."""
    model.eval()
    with torch.no_grad():
        return model(inputs)
