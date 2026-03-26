import torch
import pytest
from src.model import CatDogCNN, train_model, predict

@pytest.fixture
def cnn_data():
    # Create a perfectly random dummy batch of 4 RGB images, size 64x64
    inputs = torch.randn(4, 3, 64, 64)
    # Targets: 2 Cats (0.0) and 2 Dogs (1.0)
    targets = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    return [(inputs, targets)] # Mock dataloader structure

def test_model_initialization():
    """Test if the CNN initializes properly."""
    model = CatDogCNN()
    assert isinstance(model, torch.nn.Module)
    assert model.conv1.in_channels == 3
    assert model.conv1.out_channels == 16
    assert model.fc2.out_features == 1

def test_prediction_shape():
    """Test if the CNN outputs the correct shape for a batch of images."""
    model = CatDogCNN()
    dummy_input = torch.randn(5, 3, 64, 64) # Batch of 5 images
    output = predict(model, dummy_input)
    assert output.shape == (5, 1)
    
def test_forward_output_range():
    """Tests if output is constrained between 0 and 1 by Sigmoid."""
    model = CatDogCNN()
    dummy_input = torch.randn(10, 3, 64, 64)
    output = predict(model, dummy_input)
    assert torch.all(output >= 0.0) and torch.all(output <= 1.0)

def test_training_reduces_loss(cnn_data):
    """Test if the CNN training loop backpropagates and reduces loss."""
    dataloader = cnn_data
    model = CatDogCNN()
    criterion = torch.nn.BCELoss() # Binary Cross Entropy for Cat/Dog
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    inputs, targets = dataloader[0]
    
    # Calculate initial loss before training
    initial_loss = criterion(predict(model, inputs), targets).item()
    
    # Train for 5 epochs
    final_loss = train_model(model, criterion, optimizer, dataloader, epochs=5)
    
    # Assert that training reduced the error
    assert final_loss < initial_loss
