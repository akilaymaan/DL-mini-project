# Simple Cat vs Dog CNN (TDD Approach) 🐱🐶

A minimalistic deep learning project implementing a Convolutional Neural Network (CNN) in PyTorch to classify images of Cats vs Dogs. The project adheres to a strict Test-Driven Development (TDD) approach.

## Structure
- `src/model.py`: The `CatDogCNN` architecture, optimized for 64x64 RGB images. Includes training and prediction functions.
- `tests/test_model.py`: The Pytest test suite asserting model dimensions, value constrainments (using Sigmoid), and verifying the training loop successfully backpropagates and reduces error on image batches.
- `main.py`: Automatically parses an offline `archive/` database of cats and dogs, managing them dynamically via `DataLoader` batches.

## The TDD Method
The architecture is verified dynamically through the test suite:
1. Ensure the CNN accepts `3` channels (RGB) correctly.
2. Confirm the exact output shape matches the batch numbers correctly.
3. Assert that loss physically reduces under an Adam Optimizer loop over binary cross-entropy calculations.

## Setup and Testing

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Test Suite**
   Ensure the CNN is architecturally valid and mathematically sound:
   ```bash
   python -m pytest -v
   ```

3. **Train the Program**
   Watch the network build its dataset and learn to separate Cats from Dogs in real-time:
   ```bash
   python main.py
   ```

4. **Run the Web Interface**
   Start the Flask server to access the beautiful drag-and-drop web frontend for inference:
   ```bash
   python app.py
   ```
   Then open `http://localhost:5000` in your web browser.
