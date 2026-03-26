import sys
import torch
from torchvision import transforms
from PIL import Image
from src.model import CatDogCNN

def predict_image(image_path):
    print(f"Loading image '{image_path}'...")
    
    # Build model and load trained state
    model = CatDogCNN()
    try:
        model.load_state_dict(torch.load("catdog_model.pth", weights_only=True))
    except FileNotFoundError:
        print("Error: 'catdog_model.pth' not found. Please run 'python main.py' to train and save the model first!")
        return
        
    # Place model in evaluation mode
    model.eval()
    
    # Must perfectly match the training transforms
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Failed to load image '{image_path}': {e}")
        return
        
    # Apply transform and add dummy batch dimension
    input_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        prob = output.item()
        
    predicted_class = "Dog" if prob > 0.5 else "Cat"
    confidence = prob if prob > 0.5 else 1.0 - prob
    
    print("\n" + "="*30)
    print(f"PREDICTION: {predicted_class} 🐶🐱" if "Dog" in predicted_class else f"PREDICTION: {predicted_class} 🐱🐶")
    print(f"Confidence: {confidence * 100:.1f}%")
    print("="*30)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        print("Example: python predict.py my_cat.jpg")
    else:
        predict_image(sys.argv[1])
